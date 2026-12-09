import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement du modèle DBSCAN et des données...")
# On charge les objets DBSCAN sauvegardés
top_10_cols = joblib.load('hybride_top10.pkl')
scaler = joblib.load('hybride_scaler.pkl')
eps_optimal = joblib.load('hybride_dbscan_eps.pkl')
normal_core_points = joblib.load('hybride_dbscan_corepoints.pkl')

# Chargement du fichier de test (corrected)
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

# On prend un échantillon de 5000 lignes du test pour que le graphique soit lisible
df_test_sample = df_test.sample(n=5000, random_state=42)

y_test = df_test_sample['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_test = df_test_sample.drop(columns=['label'])

# Préparation (Encodage + Normalisation)
X_test_encoded = pd.get_dummies(X_test, columns=['protocol_type', 'service', 'flag'])
X_test_encoded = X_test_encoded.reindex(columns=top_10_cols, fill_value=0)
X_test_scaled = scaler.transform(X_test_encoded)

# ==========================================
# 2. PRÉDICTION DBSCAN (Distance aux Core Points)
# ==========================================
print("2. Calcul des distances...")
# On cherche le Core Point le plus proche pour chaque point de test
nn_dbscan = NearestNeighbors(n_neighbors=1).fit(normal_core_points)
dist_dbscan, _ = nn_dbscan.kneighbors(X_test_scaled)

# Si la distance est > eps, c'est une anomalie (1), sinon c'est normal (0)
predictions = (dist_dbscan.flatten() > eps_optimal).astype(int)

# ==========================================
# 3. RÉDUCTION PCA POUR LA VISUALISATION
# ==========================================
print("3. Génération de la visualisation 2D...")
# On combine les Core Points et les données de test pour les projeter ensemble
# On échantillonne les core points pour ne pas surcharger le graphique (on en prend 2000)
core_sample_idx = np.random.choice(normal_core_points.shape[0], 2000, replace=False)
core_points_sample = normal_core_points[core_sample_idx]

# On concatène pour que la PCA soit calculée sur la même échelle
X_combined = np.vstack((core_points_sample, X_test_scaled))
pca = PCA(n_components=2)
X_combined_pca = pca.fit_transform(X_combined)

# On sépare à nouveau après la PCA
core_points_pca = X_combined_pca[:2000]
test_points_pca = X_combined_pca[2000:]

# ==========================================
# 4. AFFICHAGE DU GRAPHIQUE
# ==========================================
plt.figure(figsize=(10, 7))

# 1. On dessine les Core Points (La zone de densité apprise sur le Train)
plt.scatter(core_points_pca[:, 0], core_points_pca[:, 1], 
            c='lightblue', s=10, alpha=0.5, label="Core Points (Zone Normale apprise)")

# 2. On dessine les points de test classés "Normaux" par DBSCAN
normal_test_mask = predictions == 0
plt.scatter(test_points_pca[normal_test_mask, 0], test_points_pca[normal_test_mask, 1], 
            c='green', s=15, marker='o', label="Test : Classé Normal")

# 3. On dessine les points de test classés "Anomalies" par DBSCAN
anomaly_test_mask = predictions == 1
plt.scatter(test_points_pca[anomaly_test_mask, 0], test_points_pca[anomaly_test_mask, 1], 
            c='red', s=20, marker='X', label="Test : Détecté comme Anomalie")

plt.title("Visualisation du processus de décision de DBSCAN")
plt.xlabel("Composante Principale 1")
plt.ylabel("Composante Principale 2")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('dbscan_visualisation.png')
print("-> Graphique sauvegardé sous 'dbscan_visualisation.png'")