import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des objets sauvegardés (Train)...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')

print("2. Entraînement de DBSCAN sur un échantillon (pour éviter le MemoryError)...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])
X_train_encoded = X_train_encoded.reindex(columns=top_10_cols, fill_value=0)
X_train_scaled = scaler.transform(X_train_encoded)

# 🔥 LA CORRECTION EST ICI : On prend un échantillon de 20 000 lignes
np.random.seed(42)
sample_idx = np.random.choice(X_train_scaled.shape[0], 20000, replace=False)
X_train_sample = X_train_scaled[sample_idx]

# 🔥 ON FORCE EPS À 0.05 (validé par le K-distance graph)
eps_optimal = 0.05
print(f"Rayon (eps) utilisé : {eps_optimal}")

# Entraînement DBSCAN sur l'échantillon
dbscan_train = DBSCAN(eps=eps_optimal, min_samples=5)
dbscan_train.fit(X_train_sample)
labels_train = dbscan_train.labels_

# On trouve le cluster "Normal"
cluster_counts = np.bincount(labels_train[labels_train != -1])
normal_cluster_idx = np.argmax(cluster_counts)

# Extraction des Core Points du cluster normal
core_sample_mask = np.zeros_like(labels_train, dtype=bool)
core_sample_mask[dbscan_train.core_sample_indices_] = True
normal_core_mask = core_sample_mask & (labels_train == normal_cluster_idx)
normal_core_points = X_train_sample[normal_core_mask]

print(f"Nombre de Core Points normaux extraits : {len(normal_core_points)}")

# 🔥 SAUVEGARDE POUR LE MODÈLE HYBRIDE
joblib.dump(eps_optimal, 'hybride_dbscan_eps.pkl')
joblib.dump(normal_core_points, 'hybride_dbscan_corepoints.pkl')
print("✅ Modèle DBSCAN sauvegardé ! (eps et core points)")