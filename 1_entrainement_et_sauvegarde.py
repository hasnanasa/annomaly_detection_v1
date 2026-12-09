import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
import joblib
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement et Préparation du dataset d'entraînement...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y_train = df_train['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])

print("2. Sélection des 10 meilleures features...")
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_encoded, y_train)
top_10_cols = X_train_encoded.columns[np.argsort(rf.feature_importances_)[-10:]]
print(f"Colonnes gardées : {list(top_10_cols)}")

print("3. Normalisation et Entraînement de K-Means...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_encoded[top_10_cols])

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_train_scaled)

print("4. Calcul du Seuil de Distance (95ème centile)...")
cluster_counts = np.bincount(kmeans.labels_)
normal_cluster_idx = np.argmax(cluster_counts)
normal_centroid = kmeans.cluster_centers_[normal_cluster_idx]

distances_train = np.linalg.norm(X_train_scaled - normal_centroid, axis=1)
normal_distances = distances_train[kmeans.labels_ == normal_cluster_idx]
threshold = np.percentile(normal_distances, 95)
print(f"Seuil calculé : {threshold:.4f}")

print("\n5. Sauvegarde des objets sur le disque...")
joblib.dump(top_10_cols, 'top_10_cols.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(kmeans, 'kmeans_model.pkl')
joblib.dump(normal_centroid, 'normal_centroid.pkl')
joblib.dump(threshold, 'threshold.pkl')

print("✅ Modèle et pipeline sauvegardés avec succès !")