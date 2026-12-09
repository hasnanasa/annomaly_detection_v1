import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des objets sauvegardés (Train)...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')

# ==========================================
# 2. ENTRAÎNEMENT DE DBSCAN SUR LE TRAIN
# ==========================================
print("2. Entraînement de DBSCAN sur le dataset d'entraînement (KDD_Clean)...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])
X_train_encoded = X_train_encoded.reindex(columns=top_10_cols, fill_value=0)
X_train_scaled = scaler.transform(X_train_encoded)

# On calcule un eps optimal basé sur le Train
neighbors = NearestNeighbors(n_neighbors=5).fit(X_train_scaled)
distances, _ = neighbors.kneighbors(X_train_scaled)
eps_optimal = np.percentile(np.sort(distances[:, 4], axis=0), 95)
print(f"Rayon (eps) optimal calculé : {eps_optimal:.4f}")

# Entraînement DBSCAN
dbscan_train = DBSCAN(eps=eps_optimal, min_samples=5)
dbscan_train.fit(X_train_scaled)
labels_train = dbscan_train.labels_

# On trouve le cluster "Normal" (le plus grand, en ignorant le bruit -1)
cluster_counts = np.bincount(labels_train[labels_train != -1])
normal_cluster_idx = np.argmax(cluster_counts)
print(f"Le cluster normal contient {cluster_counts[normal_cluster_idx]} points.")

# 🔥 L'ASTUCE : On garde uniquement les "Core Points" du cluster normal
# Ce sont les points qui définissent la densité du trafic normal
core_sample_mask = np.zeros_like(labels_train, dtype=bool)
core_sample_mask[dbscan_train.core_sample_indices_] = True

# On ne garde que les core points qui appartiennent au cluster normal
normal_core_mask = core_sample_mask & (labels_train == normal_cluster_idx)
normal_core_points = X_train_scaled[normal_core_mask]

# On crée un modèle de distance pour calculer la distance au core point le plus proche
nn_model = NearestNeighbors(n_neighbors=1).fit(normal_core_points)

# ==========================================
# 3. TEST SUR LES NOUVELLES DONNÉES (corrected)
# ==========================================
print("\n3. Test sur les données inconnues (corrected)...")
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

# 4. PRÉDICTION : Si la distance au core point le plus proche est > eps, c'est une anomalie !
distances_to_core, _ = nn_model.kneighbors(X_test_scaled)
predictions = (distances_to_core.flatten() > eps_optimal).astype(int)

# ==========================================
# 5. RÉSULTATS
# ==========================================
print("\n--- RÉSULTATS DBSCAN STRICT SUR LE FICHIER CORRECTED ---")
print(f"Nombre d'anomalies détectées : {sum(predictions)}")
print("\nMatrice de confusion :")
print(confusion_matrix(y_test, predictions))
print("\nRapport de classification :")
print(classification_report(y_test, predictions))