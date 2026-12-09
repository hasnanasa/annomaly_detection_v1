import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# 1. Chargement du fichier d'ENTRAÎNEMENT
print("1. Chargement des données d'entraînement...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y_train = df_train['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])

# 2. Entraînement du modèle sur le Train
print("2. Entraînement du modèle (Random Forest + Scaler + K-Means)...")
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_encoded, y_train)
top_10_cols = X_train_encoded.columns[np.argsort(rf.feature_importances_)[-10:]]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_encoded[top_10_cols])

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_train_scaled)

# =========================================================
# 3. CHARGEMENT DES NOUVELLES DONNÉES (Fichier 'corrected')
# =========================================================
print("3. Chargement du fichier de test externe (corrected)...")

# La liste des 42 colonnes (sans 'difficulty')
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

# On lit le fichier 'corrected'
df_test = pd.read_csv('corrected', names=columns)

# On prépare les labels de test
y_test = df_test['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X_test = df_test.drop(columns=['label'])

# =========================================================
# 4. PRÉPARATION ET PRÉDICTION
# =========================================================
X_test_encoded = pd.get_dummies(X_test, columns=['protocol_type', 'service', 'flag'])
# On aligne les colonnes du test avec celles du train
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

X_test_scaled = scaler.transform(X_test_encoded[top_10_cols])
predictions = kmeans.predict(X_test_scaled)

# Alignement (au cas où K-Means inverse 0 et 1)
if np.mean(predictions) > 0.5:
    predictions = np.where(predictions == 1, 0, 1)

# =========================================================
# 5. RÉSULTATS
# =========================================================
print("\n--- RÉSULTATS SUR LES DONNÉES INCONNUES (corrected) ---")
print("Matrice de confusion :")
print(confusion_matrix(y_test, predictions))
print("\nRapport de classification :")
print(classification_report(y_test, predictions))