"""
Exploratory clustering of people using features_2.csv.

The CSV contains patch-level RGB means and variances. This script:
1. Averages patch features within each image.
2. Averages the image-level features for each person (equal image weighting).
3. Standardizes the six RGB features.
4. Selects k from 2..10 using silhouette score and runs K-Means.
5. Saves a 2D scatter plot using original features R_mean and R_var.
6. Saves an Excel workbook with a person x cluster one-hot membership table.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

FEATURES = ["R_mean", "R_var", "G_mean", "G_var", "B_mean", "B_var"]

def main():
    parser = argparse.ArgumentParser()

    # Get the project root directory
    PROJECT_ROOT = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    # CSV file location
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

    parser.add_argument("--outdir", default="clustering_output")
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=10)

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv_path)

    required = ["person_id", "image_name"] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Ignore metadata such as patch_number, patch dimensions, image_name and person_id.
    # First average patches within each image, then average images within each person.
    image_level = (
        df.groupby(["person_id", "image_name"], as_index=False)[FEATURES]
          .mean()
    )
    person_level = (
        image_level.groupby("person_id")[FEATURES]
                   .mean()
                   .sort_index()
    )

    if len(person_level) < 3:
        raise ValueError("At least 3 people are needed for this clustering analysis.")

    scaler = StandardScaler()
    X = scaler.fit_transform(person_level[FEATURES])

    max_k = min(args.max_k, len(person_level) - 1)
    scores = {}
    for k in range(max(args.min_k, 2), max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        scores[k] = silhouette_score(X, labels)

    if not scores:
        raise ValueError("No valid k values. Check --min-k and --max-k.")

    best_k = max(scores, key=scores.get)
    final_model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels = final_model.fit_predict(X)

    result = person_level.copy()
    result.insert(0, "person_id", result.index)
    result["cluster"] = labels

    cluster_columns = [f"Cluster_{i}" for i in range(best_k)]
    membership = pd.DataFrame(0, index=result["person_id"], columns=cluster_columns)
    for _, row in result.iterrows():
        membership.loc[row["person_id"], f"Cluster_{int(row['cluster'])}"] = 1
    membership.index.name = "Person"

    # Scatter uses two original features only for display; clustering uses all six.
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        person_level["R_mean"], person_level["R_var"],
        c=labels, cmap="tab10", s=85, edgecolors="black", linewidths=0.5
    )
    for person, x, y in zip(person_level.index, person_level["R_mean"], person_level["R_var"]):
        ax.annotate(str(person), (x, y), xytext=(5, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("R_mean (average red-channel intensity)")
    ax.set_ylabel("R_var (red-channel intensity variance)")
    ax.set_title(f"Person-wise K-Means Clusters (k={best_k})")
    ax.grid(alpha=0.25)
    handles, _ = scatter.legend_elements()
    ax.legend(handles, [f"Cluster {i}" for i in range(best_k)],
              title="Assigned cluster", loc="best")
    fig.tight_layout()
    plot_path = os.path.join(args.outdir, "person_clusters.png")
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    score_table = pd.DataFrame(
        [{"k": k, "silhouette_score": score} for k, score in scores.items()]
    ).sort_values("k")

    excel_path = os.path.join(args.outdir, "person_cluster_membership.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        membership.to_excel(writer, sheet_name="Cluster Membership")
        result.to_excel(writer, sheet_name="Person Features", index=False)
        score_table.to_excel(writer, sheet_name="Silhouette Scores", index=False)

    print(f"People clustered: {len(person_level)}")
    print(f"Selected k: {best_k}")
    print(f"Silhouette scores: {scores}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved Excel: {excel_path}")

if __name__ == "__main__":
    main()
