import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const root = path.dirname(fileURLToPath(import.meta.url));
const input = process.argv[2] ?? path.join(root, 'energydata_complete.csv');
const out = path.join(root, 'resultados');
fs.mkdirSync(out, {recursive: true});
const save = (name, data) => fs.writeFileSync(path.join(out, name), data);
const csv = (name, header, rows) => save(name, [header, ...rows].map(row => row.join(',')).join('\n') + '\n');
const sensors = ['lights','T1','RH_1','T2','RH_2','T3','RH_3','T_out','RH_out','Windspeed'];
const raw = fs.readFileSync(input);
const [header, ...lines] = raw.toString('utf8').trim().split(/\r?\n/).map(line => line.replaceAll('"','').split(','));
const indices = ['date','Appliances',...sensors].map(key => header.indexOf(key));
if (indices.includes(-1)) throw new Error('Se requieren las columnas originales de UCI.');

const records = new Map();
const quality = {original: lines.length, columns: header.length, invalidDate: 0, missing: 0, duplicates: 0,
  sha256: createHash('sha256').update(raw).digest('hex')};
for (const line of lines) {
  const [date, ...values] = indices.map(i => line[i]);
  const time = Date.parse(date?.replace(' ','T') + 'Z');
  if (!Number.isFinite(time)) { quality.invalidDate++; continue; }
  if (values.some(v => !v?.trim() || !Number.isFinite(Number(v)))) { quality.missing++; continue; }
  if (records.has(time)) quality.duplicates++;
  const [y, ...x] = values.map(Number);
  records.set(time, {date, time, y, x});
}
const data = [...records.values()].sort((a,b) => a.time-b.time);
if (data.length < 1000) throw new Error('Se necesitan al menos 1000 registros válidos.');
const n = data.length;
for (const row of data) {
  const dt = new Date(row.time);
  row.hour = dt.getUTCHours() + dt.getUTCMinutes()/60 + dt.getUTCSeconds()/3600;
  row.week = ((dt.getUTCDay()+6)%7 + row.hour/24)/7;
  row.x.unshift((row.time-data[0].time)/86400000);
}
const a = Math.floor(n*.70), b = Math.floor(n*.85);
const gap = Math.min(144, Math.floor((b-a)/5));
const train = data.slice(0,a-gap), valid = data.slice(a,b-gap);
const mean = xs => xs.reduce((s,x) => s+x,0)/xs.length;
const quantile = (sorted, p) => {
  const i = (sorted.length-1)*p, j = Math.floor(i);
  return sorted[j] + (i-j)*(sorted[Math.ceil(i)]-sorted[j]);
};
const harmonics = (row, daily, weekly) => [[row.hour/24,daily],[row.week,weekly]].flatMap(([f,k]) =>
  Array.from({length:k}, (_,i) => {
    const angle = 2*Math.PI*f*(i+1);
    return [Math.sin(angle), Math.cos(angle)];
  }).flat());
const scaleFor = (rows, f) => {
  const encoded = rows.map(f);
  const columns = encoded[0].map((_,i) => encoded.map(row => row[i]));
  const centers = columns.map(mean);
  const scales = columns.map((col,i) => Math.sqrt(mean(col.map(x => (x-centers[i])**2))) || 1);
  return row => f(row).map((x,i) => (x-centers[i])/scales[i]);
};

// Base cúbica truncada. Fija la base en el extremo de TRAIN fuera de su rango.
function splineBasis(rows, count) {
  const knots = rows[0].x.map((_, j) => {
    const sorted = rows.map(row => row.x[j]).sort((x,y) => x-y);
    return [...new Set(Array.from({length:count}, (_,k) => quantile(sorted,k/(count-1))))];
  });
  return row => row.x.flatMap((x,j) => {
    const [lo] = knots[j], hi = knots[j].at(-1), span = hi-lo || 1;
    const z = (Math.min(hi,Math.max(lo,x))-lo)/span;
    return [z,z*z,z*z*z,...knots[j].slice(1,-1).map(k => Math.max(0,z-(k-lo)/span)**3)];
  });
}

function encoder(config) {
  if (config.model === 'Fourier') return row => [...row.x,...harmonics(row,config.daily,config.weekly)];
  if (config.model === 'Splines') {
    const basis = splineBasis(train,config.knots);
    return row => [...basis(row),...harmonics(row,1,1)];
  }
  const base = row => [...row.x,...harmonics(row,1,1)];
  if (config.model === 'Lineal') return base;
  const standardized = scaleFor(train,base);
  return row => {
    const x = standardized(row);
    return [...x,...x.flatMap((u,i) => x.slice(i).map(v => u*v))];
  };
}

// Resuelve el sistema simétrico positivo definido de Ridge por Cholesky.
function solve(matrix, rhs) {
  const n = rhs.length;
  const lower = Array.from({length:n}, () => new Float64Array(n));
  const intermediate = new Float64Array(n), result = new Float64Array(n);
  for (let i=0;i<n;i++) {
    for (let j=0;j<=i;j++) {
      let value = matrix[i][j];
      for (let k=0;k<j;k++) value -= lower[i][k]*lower[j][k];
      lower[i][j] = i===j ? Math.sqrt(value) : value/lower[j][j];
    }
    let value = rhs[i];
    for (let j=0;j<i;j++) value -= lower[i][j]*intermediate[j];
    intermediate[i] = value/lower[i][i];
  }
  for (let i=n-1;i>=0;i--) {
    let value = intermediate[i];
    for (let j=i+1;j<n;j++) value -= lower[j][i]*result[j];
    result[i] = value/lower[i][i];
  }
  return result;
}

const center = mean(train.map(row => row.y));
function fit(config) {
  if (config.model === 'Media') return () => center;
  const encode = scaleFor(train, encoder(config));
  const size = encode(train[0]).length;
  const gram = Array.from({length:size}, () => new Float64Array(size));
  const rhs = new Float64Array(size);
  for (const row of train) {
    const xs = encode(row);
    for (let i=0;i<size;i++) {
      rhs[i] += xs[i]*(row.y-center);
      for (let j=0;j<=i;j++) gram[i][j] += xs[i]*xs[j];
    }
  }
  for (let i=0;i<size;i++) gram[i][i] += config.alpha;
  const weights = solve(gram,rhs);
  return row => encode(row).reduce((sum,x,i) => sum+x*weights[i],center);
}
function metrics(rows, predictions) {
  const avg = mean(rows.map(row => row.y));
  const errors = rows.map((row,i) => predictions[i]-row.y);
  const mse = mean(errors.map(e => e*e));
  const result = {MAE:mean(errors.map(Math.abs)), RMSE:Math.sqrt(mse),
    R2:1-mse/mean(rows.map(row => (row.y-avg)**2)), sesgo:mean(errors)};
  if (!Number.isFinite(result.RMSE)) throw new Error('Predicciones no finitas.');
  return result;
}
const alphas = [1,100,1000];
const configs = [
  {model:'Media'},
  ...alphas.map(alpha => ({model:'Lineal',alpha})),
  ...alphas.map(alpha => ({model:'Polinomial',alpha,degree:2})),
  ...[3,5,7].flatMap(knots => alphas.map(alpha => ({model:'Splines',alpha,knots}))),
  ...[[1,2],[3,2],[5,3]].flatMap(([daily,weekly]) => alphas.map(alpha => ({model:'Fourier',alpha,daily,weekly}))),
];
const trials = configs.map(config => {
  const predict = fit(config);
  return {config,predict,valid:metrics(valid,valid.map(predict))};
});
const selected = [...new Set(configs.map(c => c.model))].map(name =>
  trials.filter(t => t.config.model===name).sort((l,r) => l.valid.RMSE-r.valid.RMSE)[0]);
const best = [...selected].sort((l,r) => l.valid.RMSE-r.valid.RMSE)[0];
const configCells = c => [c.model,c.alpha,c.degree,c.knots,c.daily,c.weekly];
const metricCells = m => [m.MAE,m.RMSE,m.R2,m.sesgo];
csv('busqueda_validacion.csv',['modelo','alpha','grado','nudos','armonicos_diarios','armonicos_semanales','MAE','RMSE','R2','sesgo'],
  trials.map(t => [...configCells(t.config),...metricCells(t.valid)]));
save('seleccion_validacion.json',JSON.stringify({ganador:best.config,seleccion:selected.map(({config,valid}) => ({config,valid}))},null,2));

// Solo después de congelar la selección se predice el bloque de prueba.
const test = data.slice(b);
for (const t of selected) {
  t.train = metrics(train,train.map(t.predict));
  t.predictions = test.map(t.predict);
  t.test = metrics(test,t.predictions);
}
const split = rows => [rows.length,rows[0].date,rows.at(-1).date];
const ys = train.map(row => row.y).sort((x,y) => x-y);
const q1 = quantile(ys,.25), q3 = quantile(ys,.75);
const high = q3+1.5*(q3-q1);
const indexGroups = [
  ['Consumo habitual', test.map((r,i) => r.y<=high ? i : -1).filter(i => i>=0)],
  ['Consumo alto', test.map((r,i) => r.y>high ? i : -1).filter(i => i>=0)],
  ['Iluminación cero', test.map((r,i) => r.x[1]===0 ? i : -1).filter(i => i>=0)],
  ['Iluminación positiva', test.map((r,i) => r.x[1]>0 ? i : -1).filter(i => i>=0)],
];
const groups = indexGroups.filter(([,ids]) => ids.length>1).map(([group,ids]) =>
  ({group,n:ids.length,...metrics(ids.map(i => test[i]),ids.map(i => best.predictions[i]))}));
const correlations = ['days_since_start',...sensors].map((sensor,j) => {
  const xs = train.map(row => row.x[j]);
  const mx = mean(xs);
  return {sensor,r:mean(train.map((r,i) => (r.y-center)*(xs[i]-mx)))/
    Math.sqrt(mean(xs.map(x => (x-mx)**2))*mean(train.map(r => (r.y-center)**2)))};
}).sort((a,b) => Math.abs(b.r)-Math.abs(a.r));
const eda = {min:ys[0],q1,median:quantile(ys,.5),q3,max:ys.at(-1),mean:center,high,above:ys.filter(y => y>high).length,
  hourly:Array.from({length:24},(_,h) => mean(train.filter(r => Math.floor(r.hour)===h).map(r => r.y))),
  correlations};
csv('metricas_prueba.csv',['modelo','MAE','RMSE','R2','sesgo'],
  selected.map(t => [t.config.model,...metricCells(t.test)]));
csv('predicciones_prueba.csv',['fecha','real_Wh',...selected.map(t => t.config.model)],
  test.map((row,i) => [row.date,row.y,...selected.map(t => t.predictions[i])]));
csv('errores_subgrupos.csv',['grupo','n','MAE','RMSE','R2','sesgo'],
  groups.map(g => [g.group,g.n,...metricCells(g)]));
save('resumen.json',JSON.stringify({version:process.version,quality,gap,train:split(train),valid:split(valid),
  test:split(test),eda,groups,best:best.config.model,
  metrics:selected.map(({config,train,valid,test}) => ({config,train,valid,test}))},null,2));
console.table(selected.map(t => ({modelo:t.config.model,RMSE_valid:t.valid.RMSE,...t.test})));
