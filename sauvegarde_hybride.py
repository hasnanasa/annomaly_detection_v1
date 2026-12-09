import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")

print("1. Entraînement et sauvegarde du Modèle Hybride complet...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])
X_encoded = pd.get_dummies(X, columns=['protocol_type', 'service', 'flag'])

# 1. Feature Selection (Top 10)
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_encoded, y)
top_10_cols = X_encoded.columns[np.argsort(rf.feature_importances_)[-10:]]
X_top = X_encoded[top_10_cols]

# 2. Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_top)

# 3. EXPERT 1 : K-Means (Sauvegarde)
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_scaled)
normal_cluster_idx = np.argmax(np.bincount(kmeans.labels_))
normal_centroid = kmeans.cluster_centers_[normal_cluster_idx]

distances_train = np.linalg.norm(X_scaled - normal_centroid, axis=1)
distances_train_normal = distances_train[kmeans.labels_ == normal_cluster_idx]
threshold = np.percentile(distances_train_normal, 90) # Seuil à 90%

# 4. EXPERT 2 : DBSCAN (Sauvegarde)
# Échantillon pour DBSCAN
sample_idx = np.random.choice(X_scaled.shape[0], 20000, replace=False)
X_sample = X_scaled[sample_idx]

neighbors = NearestNeighbors(n_neighbors=5).fit(X_sample)
distances, _ = neighbors.kneighbors(X_sample)
eps_optimal = np.percentile(np.sort(distances[:, 4], axis=0), 90)

dbscan = DBSCAN(eps=eps_optimal, min_samples=5).fit(X_sample)
labels_dbscan = dbscan.labels_
normal_cluster_dbscan = np.argmax(np.bincount(labels_dbscan[labels_dbscan != -1]))

core_mask = np.zeros_like(labels_dbscan, dtype=bool)
core_mask[dbscan.core_sample_indices_] = True
normal_core_mask = core_mask & (labels_dbscan == normal_cluster_dbscan)
normal_core_points = X_sample[normal_core_mask]

# --- SAUVEGARDE ---
print("2. Sauvegarde des fichiers .pkl sur le disque...")
joblib.dump(top_10_cols, 'hybride_top10.pkl')
joblib.dump(scaler, 'hybride_scaler.pkl')
joblib.dump(normal_centroid, 'hybride_kmeans_centroid.pkl')
joblib.dump(threshold, 'hybride_kmeans_threshold.pkl')
joblib.dump(eps_optimal, 'hybride_dbscan_eps.pkl')
joblib.dump(normal_core_points, 'hybride_dbscan_corepoints.pkl')

print("✅ Modèle Hybride sauvegardé avec succès !")