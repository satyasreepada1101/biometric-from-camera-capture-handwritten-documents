
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import linkage, dendrogram


FEATURES = [
    "R_mean", "R_var",
    "G_mean", "G_var",
    "B_mean", "B_var"
]


def main():

    parser = argparse.ArgumentParser()

    # Project root directory
    PROJECT_ROOT = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    DEFAULT_CSV = os.path.join(
        PROJECT_ROOT,
        "01_Statistical_features",
        "features_2.csv"
    )

    parser.add_argument(
        "csv_path",
        nargs="?",
        default=DEFAULT_CSV
    )

    parser.add_argument(
        "--outdir",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "agglomerative_output"
        )
    )

    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=10)

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(args.csv_path)

    required = ["person_id", "image_name"] + FEATURES

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Average patches within each image
    image_level = (
        df.groupby(["person_id", "image_name"], as_index=False)[FEATURES]
        .mean()
    )

    # Average images for each person
    person_level = (
        image_level.groupby("person_id")[FEATURES]
        .mean()
        .sort_index()
    )

    if len(person_level) < 3:
        raise ValueError("At least 3 people are required.")

    print("Total people:", len(person_level))

    # Standardization
    scaler = StandardScaler()

    X = scaler.fit_transform(person_level[FEATURES])

    # ----------------------------------
    # FIND BEST NUMBER OF CLUSTERS
    # ----------------------------------

    max_k = min(args.max_k, len(person_level) - 1)

    scores = {}

    for k in range(max(args.min_k, 2), max_k + 1):

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        labels = model.fit_predict(X)

        scores[k] = silhouette_score(X, labels)

    best_k = max(scores, key=scores.get)

    print("\nSilhouette Scores:")

    for k, score in scores.items():
        print(f"K = {k}: {score:.4f}")

    print("\nSelected clusters:", best_k)

    # ----------------------------------
    # FINAL AGGLOMERATIVE CLUSTERING
    # ----------------------------------

    final_model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage="ward"
    )

    labels = final_model.fit_predict(X)

    result = person_level.copy()

    result.insert(0, "person_id", result.index)

    result["cluster"] = labels

    # ----------------------------------
    # CLUSTER MEMBERSHIP TABLE
    # ----------------------------------

    cluster_columns = [
        f"Cluster_{i}" for i in range(best_k)
    ]

    membership = pd.DataFrame(
        0,
        index=result["person_id"],
        columns=cluster_columns
    )

    for _, row in result.iterrows():

        membership.loc[
            row["person_id"],
            f"Cluster_{int(row['cluster'])}"
        ] = 1

    membership.index.name = "Person"

    # ----------------------------------
    # DENDROGRAM
    # ----------------------------------

    Z = linkage(
        X,
        method="ward",
        metric="euclidean"
    )

    plt.figure(figsize=(18, 9))

    dendrogram(
        Z,
        labels=person_level.index.astype(str).tolist(),
        leaf_rotation=90,
        leaf_font_size=8
    )

    plt.title("Agglomerative Hierarchical Clustering")
    plt.xlabel("People")
    plt.ylabel("Ward Linkage Distance")

    plt.tight_layout()

    dendrogram_path = os.path.join(
        args.outdir,
        "agglomerative_dendrogram.png"
    )

    plt.savefig(
        dendrogram_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------
    # 2D CLUSTER SCATTER PLOT
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(12, 8))

    scatter = ax.scatter(
        person_level["R_mean"],
        person_level["R_var"],
        c=labels,
        cmap="tab10",
        s=85,
        edgecolors="black"
    )

    for person, x, y in zip(
        person_level.index,
        person_level["R_mean"],
        person_level["R_var"]
    ):

        ax.annotate(
            str(person),
            (x, y),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xlabel("R_mean")
    ax.set_ylabel("R_var")

    ax.set_title(
        f"Agglomerative Clusters (K={best_k})"
    )

    ax.grid(alpha=0.25)

    handles, _ = scatter.legend_elements()

    ax.legend(
        handles,
        [f"Cluster {i}" for i in range(best_k)],
        title="Clusters"
    )

    plt.tight_layout()

    scatter_path = os.path.join(
        args.outdir,
        "agglomerative_clusters.png"
    )

    plt.savefig(
        scatter_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------
    # SILHOUETTE SCORE TABLE
    # ----------------------------------

    score_table = pd.DataFrame([
        {
            "Number of Clusters": k,
            "Silhouette Score": score
        }
        for k, score in scores.items()
    ])

    # ----------------------------------
    # EXPORT EXCEL
    # ----------------------------------

    excel_path = os.path.join(
        args.outdir,
        "agglomerative_cluster_membership.xlsx"
    )

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        membership.to_excel(
            writer,
            sheet_name="Cluster Membership"
        )

        result.to_excel(
            writer,
            sheet_name="Person Features",
            index=False
        )

        score_table.to_excel(
            writer,
            sheet_name="Silhouette Scores",
            index=False
        )

    print("\nClustering completed!")

    print("People clustered:", len(person_level))

    print("Selected K:", best_k)

    print("\nCluster distribution:")

    print(result["cluster"].value_counts().sort_index())

    print("\nSaved outputs:")

    print(dendrogram_path)
    print(scatter_path)
    print(excel_path)


if __name__ == "__main__":
    main()
