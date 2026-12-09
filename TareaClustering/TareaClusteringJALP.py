"""Comparación no supervisada de tres algoritmos en datasets de scikit-learn."""
import csv
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
COVARIANCES = ("spherical", "diag", "tied", "full")
SIZES = (5, 10, 15, 25, 40)
SAMPLES = (3, 5, 10, 15)
DISTANCES = ("euclidean", "manhattan")
DATASETS = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}
OUT = Path(__file__).resolve().parent / "resultados"


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def internal_metrics(x, labels):
    mask = labels != -1
    cluster_count = len(np.unique(labels[mask]))
    coverage = mask.mean()
    valid = 2 <= cluster_count < mask.sum()
    return {
        "clusters": cluster_count,
        "noise_pct": 100 * (1 - coverage),
        "silhouette": silhouette_score(x[mask], labels[mask]) if valid else None,
        "davies_bouldin": davies_bouldin_score(x[mask], labels[mask]) if valid else None,
    }


def density_model(size, samples, distance):
    return HDBSCAN(
        min_cluster_size=size,
        min_samples=samples,
        metric=distance,
        algorithm="brute",
        cluster_selection_method="eom",
        n_jobs=1,
    )


def run():
    km_rows, gmm_rows, hdb_rows = [], [], []
    overview, points, boundary, dimensions, metadata, assignments = [], [], [], [], [], []
    for name, load in DATASETS.items():
        data = load()
        x = StandardScaler().fit_transform(data.data)
        pca = PCA(n_components=2, svd_solver="full").fit(x)
        coords = pca.transform(x)
        metadata.append({
            "dataset": name, "observations": len(x), "features": x.shape[1],
            "reference_classes": len(data.target_names),
            "pca1": float(pca.explained_variance_ratio_[0]),
            "pca2": float(pca.explained_variance_ratio_[1]),
        })

        km = []
        for k in range(2, 8):
            model = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(x)
            labels = model.labels_
            row = {"dataset": name, "k": k, "inertia": model.inertia_,
                   **internal_metrics(x, labels)}
            km.append((row, labels))
            km_rows.append(row)
        k_row, k_labels = min(km, key=lambda pair: (
            -pair[0]["silhouette"], pair[0]["davies_bouldin"], pair[0]["k"]))

        mixtures = []
        for count in range(1, 8):
            for covariance in COVARIANCES:
                model = GaussianMixture(
                    n_components=count, covariance_type=covariance, reg_covar=1e-6,
                    n_init=8, max_iter=500, random_state=SEED,
                ).fit(x)
                labels = model.predict(x)
                row = {"dataset": name, "components": count, "covariance": covariance,
                       "bic": model.bic(x), "aic": model.aic(x),
                       "converged": model.converged_, **internal_metrics(x, labels)}
                mixtures.append((row, labels, model))
                gmm_rows.append(row)
        g_row, g_labels, g_model = min(
            (item for item in mixtures if item[0]["converged"]),
            key=lambda item: (item[0]["bic"], item[0]["aic"]))
        probabilities = g_model.predict_proba(x)
        order = np.argsort(-probabilities, axis=1)
        for index in np.argsort(probabilities.max(axis=1), kind="stable")[:3]:
            ranking = order[index, :2]
            boundary.append({
                "dataset": name, "row_index_0": int(index),
                "component_1": int(ranking[0]), "p1": probabilities[index, ranking[0]],
                "component_2": int(ranking[1]) if len(ranking) > 1 else None,
                "p2": probabilities[index, ranking[1]] if len(ranking) > 1 else None,
                "reference": str(data.target_names[data.target[index]]),
            })

        densities = []
        for size in SIZES:
            for samples in SAMPLES:
                for distance in DISTANCES:
                    labels = density_model(size, samples, distance).fit_predict(x)
                    row = {"dataset": name, "min_cluster_size": size, "min_samples": samples,
                           "metric": distance, **internal_metrics(x, labels)}
                    score = row["silhouette"]
                    row["coverage_score"] = score * (1 - row["noise_pct"] / 100) if score is not None else None
                    densities.append((row, labels))
                    hdb_rows.append(row)
        candidates = [item for item in densities if item[0]["coverage_score"] is not None]
        h_row, h_labels = min(candidates, key=lambda item: (
            -item[0]["coverage_score"], item[0]["noise_pct"], item[0]["davies_bouldin"]))

        for algorithm, selected, labels, params in (
            ("K-Means", k_row, k_labels, f"k={k_row['k']}"),
            ("GMM", g_row, g_labels, f"n={g_row['components']}, {g_row['covariance']}"),
            ("HDBSCAN", h_row, h_labels,
             f"mcs={h_row['min_cluster_size']}, ms={h_row['min_samples']}, {h_row['metric']}"),
        ):
            row = {"dataset": name, "algorithm": algorithm, "params": params,
                   **{key: selected[key] for key in ("clusters", "noise_pct", "silhouette", "davies_bouldin")},
                   "ari": adjusted_rand_score(data.target, labels)}
            overview.append(row)
            points.append({"dataset": name, "algorithm": algorithm,
                           "coords": coords.tolist(), "labels": labels.tolist()})
            for i, (xy, label) in enumerate(zip(coords, labels)):
                assignments.append({
                    "dataset": name, "algorithm": algorithm, "row_index_0": i,
                    "pc1": xy[0], "pc2": xy[1], "cluster": int(label),
                    "reference": str(data.target_names[data.target[i]]),
                })

        # Misma configuración para toda comparación entre datasets.
        labels = density_model(15, 5, "euclidean").fit_predict(x)
        dimensions.append({"scenario": name, "features": x.shape[1], **internal_metrics(x, labels)})

    # Control: observa qué cambia al añadir columnas irrelevantes a las mismas flores.
    iris = load_iris().data
    independent = np.random.default_rng(SEED).normal(size=(len(iris), 26))
    for extra in (0, 9, 26):
        x = StandardScaler().fit_transform(np.column_stack((iris, independent[:, :extra])))
        labels = density_model(15, 5, "euclidean").fit_predict(x)
        dimensions.append({"scenario": "Iris + ruido sintético", "features": x.shape[1],
                           **internal_metrics(x, labels)})

    for filename, rows in (
        ("resumen.csv", overview), ("barrido_kmeans.csv", km_rows),
        ("barrido_gmm.csv", gmm_rows), ("barrido_hdbscan.csv", hdb_rows),
        ("fronterizas_gmm.csv", boundary), ("dimensionalidad.csv", dimensions),
        ("asignaciones_pca.csv", assignments),
    ):
        save_csv(filename, rows)
    payload = {
        "datasets": metadata, "overview": overview, "kmeans": km_rows, "gmm": gmm_rows,
        "hdbscan": hdb_rows, "boundary": boundary, "points": points, "dimensions": dimensions,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    }
    (OUT / "experimento.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        run()
    print(f"Resultados guardados en {OUT}")
