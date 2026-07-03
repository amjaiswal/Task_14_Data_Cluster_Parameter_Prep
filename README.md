# Task 14 - Data Cluster Parameter Prep

## AI / ML Developer - Phase 1 Industry Immersion

## Objective

The objective of this task is to prepare data and parameters for clustering by applying:

- Feature Selection
- Feature Scaling
- Dimensionality Reduction
- Cluster Parameter Selection

The final output is a scaled, feature-selected dataset with a justified value of K for clustering.

---

## Dataset

A real-world Wine dataset from Scikit-Learn is used.

Dataset Details:

- Total Records: 178
- Total Features: 13

Selected features:

- Alcohol
- Malic Acid
- Color Intensity
- Proline

These features were selected because they provide meaningful separation between data groups.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Joblib

---

## Implementation Pipeline

### 1. Data Loading

Loaded real dataset and saved it locally.

Output:

dataset/wine_dataset.csv


---

### 2. Feature Selection

Relevant numerical features were selected.

Reason:

Irrelevant features can blur clusters and reduce clustering quality.

---

### 3. Feature Scaling

StandardScaler was applied.

Reason:

Clustering algorithms depend on distance calculations.  
Unscaled features can dominate distance metrics.

Output:

outputs/scaled_dataset.csv


---

### 4. PCA Dimensionality Reduction

PCA was applied to reduce dimensions.

Benefits:

- Reduces noise
- Improves visualization
- Handles high dimensional data

---

### 5. Choosing Optimal K

Two techniques were used:

## Elbow Method

Used inertia values to understand cluster compactness.

Evidence:

outputs/elbow_method.png


## Silhouette Analysis

Silhouette score was calculated for different K values.

Evidence:

outputs/silhouette_score.png


Final K was selected based on the best silhouette score.

---

## Final Clustering

KMeans clustering was applied using the selected K value.

Generated:

outputs/clustered_dataset.csv


---

## Visualization

Cluster visualization after PCA:

outputs/pca_clusters.png


---

## Saved Models

Models are serialized for reuse.

models/scaler.pkl

models/pca.pkl

models/kmeans.pkl


---

## Error Handling

Implemented:

- Missing dataset handling
- General exception handling
- Missing value handling
- Fixed random seed for reproducibility


---

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt