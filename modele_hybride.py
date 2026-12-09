import pandas as pd
import numpy as np
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des modèles et des données...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans_model.pkl')
normal_centroid = joblib.load('normal_centroid.pkl')
threshold_kmeans = joblib.load('threshold.pkl')

# Chargement du Train
print("2. Préparation du Train (avec échantillonnage pour DBSCAN)...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])
X_train_encoded = X_train_encoded.reindex(columns=top_10_cols, fill_value=0)
X_train_scaled = scaler.transform(X_train_encoded)

# 🔥 LA CORRECTION EST ICI : On prend un échantillon de 20 000 lignes pour DBSCAN
# (pour éviter de saturer la RAM)
np.random.seed(42)
sample_indices = np.random.choice(X_train_scaled.shape[0], 20000, replace=False)
X_train_sample = X_train_scaled[sample_indices]
print(f"Échantillon pour DBSCAN : {X_train_sample.shape[0]} lignes (au lieu de {X_train_scaled.shape[0]})")

# ==========================================
# EXPERT 1 : DBSCAN (Sur l'échantillon)
# ==========================================
print("3. Évaluation de l'Expert 1 (DBSCAN)...")
neighbors = NearestNeighbors(n_neighbors=5).fit(X_train_sample)
distances, _ = neighbors.kneighbors(X_train_sample)
eps_optimal = np.percentile(np.sort(distances[:, 4], axis=0), 95)

# Entraînement DBSCAN sur l'échantillon !
dbscan = DBSCAN(eps=eps_optimal, min_samples=5).fit(X_train_sample)
labels_train = dbscan.labels_

# On garde le cluster normal (le plus grand)
normal_cluster_idx = np.argmax(np.bincount(labels_train[labels_train != -1]))

core_mask = np.zeros_like(labels_train, dtype=bool)
core_mask[dbscan.core_sample_indices_] = True
normal_core_mask = core_mask & (labels_train == normal_cluster_idx)
normal_core_points = X_train_sample[normal_core_mask]

# Chargement du Test (corrected)
print("4. Chargement et préparation du Test (corrected)...")
columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label' 
]
df_test = pd.read_csv('corrected', names=columns)
y_test = df_test['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_test = df_test.drop(columns=['label'])

X_test_encoded = pd.get_dummies(X_test, columns=['protocol_type', 'service', 'flag'])
X_test_encoded = X_test_encoded.reindex(columns=top_10_cols, fill_value=0)
X_test_scaled = scaler.transform(X_test_encoded)

# Prédiction DBSCAN sur le Test
nn_dbscan = NearestNeighbors(n_neighbors=1).fit(normal_core_points)
dist_dbscan, _ = nn_dbscan.kneighbors(X_test_scaled)
pred_dbscan = (dist_dbscan.flatten() > eps_optimal).astype(int)

# ==========================================
# EXPERT 2 : K-MEANS (Sur tout le dataset)
# ==========================================
print("5. Évaluation de l'Expert 2 (K-Means + Seuil)...")
dist_kmeans = np.linalg.norm(X_test_scaled - normal_centroid, axis=1)
pred_kmeans = (dist_kmeans > threshold_kmeans).astype(int)

# ==========================================
# LE MODELE HYBRIDE
# ==========================================
print("6. Fusion des deux experts (Modèle Hybride)...")
pred_hybride = np.where((pred_dbscan == 1) | (pred_kmeans == 1), 1, 0)

# ==========================================
# RÉSULTATS FINAUX
# ==========================================
print("\n--- RÉSULTATS DU MODÈLE HYBRIDE ---")
print("Matrice de confusion :")
print(confusion_matrix(y_test, pred_hybride))
print("\nRapport de classification :")
print(classification_report(y_test, pred_hybride))