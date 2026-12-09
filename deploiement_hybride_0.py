import pandas as pd
import numpy as np
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement du Modèle Hybride...")
top_10_cols = joblib.load('hybride_top10.pkl')
scaler = joblib.load('hybride_scaler.pkl')
normal_centroid = joblib.load('hybride_kmeans_centroid.pkl')
threshold = joblib.load('hybride_kmeans_threshold.pkl')
eps_optimal = joblib.load('hybride_dbscan_eps.pkl')
normal_core_points = joblib.load('hybride_dbscan_corepoints.pkl')

# ==========================================
# FICHIER À TESTER (Change juste le nom ici)
# ==========================================
NOM_FICHIER_TEST = "corrected" 
print(f"2. Chargement des nouvelles données : {NOM_FICHIER_TEST}...")

# (Code de lecture pour le fichier corrected - à adapter si tu utilises un autre fichier)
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
df_test = pd.read_csv(NOM_FICHIER_TEST, names=columns)
y_test = df_test['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_test = df_test.drop(columns=['label'])

# Préparation
X_test_encoded = pd.get_dummies(X_test, columns=['protocol_type', 'service', 'flag'])
X_test_encoded = X_test_encoded.reindex(columns=top_10_cols, fill_value=0)
X_test_scaled = scaler.transform(X_test_encoded)

# ==========================================
# PRÉDICTIONS (Sans ré-entraîner !)
# ==========================================
print("3. Prédictions...")

# Expert 1 : K-Means
dist_kmeans = np.linalg.norm(X_test_scaled - normal_centroid, axis=1)
pred_kmeans = (dist_kmeans > threshold).astype(int)

# Expert 2 : DBSCAN (via les Core Points sauvegardés)
nn_dbscan = NearestNeighbors(n_neighbors=1).fit(normal_core_points)
dist_dbscan, _ = nn_dbscan.kneighbors(X_test_scaled)
pred_dbscan = (dist_dbscan.flatten() > eps_optimal).astype(int)

# Fusion Hybride
pred_hybride = np.where((pred_kmeans == 1) | (pred_dbscan == 1), 1, 0)

print("\n--- RÉSULTATS FINAUX DU MODÈLE HYBRIDE ---")
print(classification_report(y_test, pred_hybride))