# ============================================================
# Task 14 - Data Cluster Parameter Prep
# AI/ML Developer Phase 1
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances


RANDOM_STATE = 42

try:
    print("="*60)
    print("TASK 14 - DATA CLUSTER PARAMETER PREP")
    print("="*60)

    # --------------------------------------------------------
    # 1. Load Real Dataset
    # --------------------------------------------------------

    wine = load_wine()

    df = pd.DataFrame(
        wine.data,
        columns=wine.feature_names
    )

    os.makedirs("dataset", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df.to_csv(
        "dataset/wine_dataset.csv",
        index=False
    )

    print("\nDataset Loaded Successfully")
    print("Dataset Shape:", df.shape)


    # --------------------------------------------------------
    # 2. Feature Selection
    # --------------------------------------------------------

    selected_features = [
        "alcohol",
        "malic_acid",
        "color_intensity",
        "proline"
    ]

    X = df[selected_features]

    print("\nSelected Features:")
    print(selected_features)


    # --------------------------------------------------------
    # 3. Missing Value Handling
    # --------------------------------------------------------

    if X.isnull().sum().sum() > 0:
        X = X.fillna(X.mean())

    print("\nMissing Value Check Completed")


    # --------------------------------------------------------
    # 4. Feature Scaling
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    scaled_df = pd.DataFrame(
        X_scaled,
        columns=selected_features
    )

    scaled_df.to_csv(
        "outputs/scaled_dataset.csv",
        index=False
    )

    joblib.dump(
        scaler,
        "models/scaler.pkl"
    )

    print("\nScaling Completed")


    # --------------------------------------------------------
    # 5. PCA Dimensionality Reduction
    # --------------------------------------------------------

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(
        X_scaled
    )

    joblib.dump(
        pca,
        "models/pca.pkl"
    )

    print("\nPCA Completed")


    # --------------------------------------------------------
    # 6. Choose Best K using Elbow + Silhouette
    # --------------------------------------------------------

    inertia = []
    silhouette_scores = {}

    K_range = range(2, 11)

    for k in K_range:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE
        )

        labels = model.fit_predict(
            X_scaled
        )

        inertia.append(
            model.inertia_
        )

        silhouette_scores[k] = silhouette_score(
            X_scaled,
            labels
        )


    best_k = max(
        silhouette_scores,
        key=silhouette_scores.get
    )

    print("\nBest K Selected:", best_k)

    print(
        "Silhouette Score:",
        silhouette_scores[best_k]
    )


    # Elbow Graph

    plt.plot(
        list(K_range),
        inertia,
        marker="o"
    )

    plt.xlabel("Number of Clusters K")
    plt.ylabel("Inertia")

    plt.title(
        "Elbow Method"
    )

    plt.savefig(
        "outputs/elbow_method.png"
    )

    plt.close()



    # Silhouette Graph

    plt.plot(
        list(silhouette_scores.keys()),
        list(silhouette_scores.values()),
        marker="o"
    )

    plt.xlabel("K")
    plt.ylabel("Silhouette Score")

    plt.title(
        "Silhouette Analysis"
    )

    plt.savefig(
        "outputs/silhouette_score.png"
    )

    plt.close()


    # --------------------------------------------------------
    # 7. Final Clustering
    # --------------------------------------------------------

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE
    )


    clusters = final_model.fit_predict(
        X_scaled
    )


    joblib.dump(
        final_model,
        "models/kmeans.pkl"
    )


    df["Cluster"] = clusters


    df.to_csv(
        "outputs/clustered_dataset.csv",
        index=False
    )


    # PCA Cluster Plot

    plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=clusters
    )

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")

    plt.title(
        "Cluster Visualization"
    )


    plt.savefig(
        "outputs/pca_clusters.png"
    )

    plt.close()


    # --------------------------------------------------------
    # 8. Distance sanity check
    # --------------------------------------------------------

    distance = pairwise_distances(
        X_scaled
    )

    print(
        "\nAverage Distance:",
        np.mean(distance)
    )


    # --------------------------------------------------------
    # Save Parameters Evidence
    # --------------------------------------------------------

    with open(
        "outputs/chosen_parameters.txt",
        "w"
    ) as f:

        f.write(
            f"""
Selected Features:
{selected_features}

Scaling:
StandardScaler

PCA Components:
2

Best K:
{best_k}

Silhouette Score:
{silhouette_scores[best_k]}

Random Seed:
{RANDOM_STATE}
"""
        )


    print("\nClusters Generated Successfully")

    print("\nAll outputs saved successfully")


except FileNotFoundError:

    print(
        "Dataset file missing"
    )


except Exception as e:

    print(
        "Error Occurred:",
        e
    )