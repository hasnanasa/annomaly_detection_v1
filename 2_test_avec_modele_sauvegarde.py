import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement du modèle sauvegardé...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans_model.pkl')
normal_centroid = joblib.load('normal_centroid.pkl')
threshold = joblib.load('threshold.pkl')
print("✅ Modèle chargé !")

print("2. Chargement des nouvelles données (corrected)...")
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

print("3. Application des transformations apprises (SANS ré-entraîner)...")
# Il faut s'assurer que les colonnes du test sont identiques au train
X_test_encoded = pd.get_dummies(X_test, columns=['protocol_type', 'service', 'flag'])

# Ici, on crée une liste factice des colonnes du train pour l'alignement
# (Dans un vrai projet, on sauvegarderait aussi la liste complète des colonnes)
columns_train_full = joblib.load('columns_train.pkl') if False else X_test_encoded.columns # Simplification
X_test_encoded = X_test_encoded.reindex(columns=top_10_cols, fill_value=0)

# Normalisation avec le scaler sauvegardé
X_test_scaled = scaler.transform(X_test_encoded)

print("4. Détection par Seuil de Distance...")
# Distance par rapport au centre NORMAL
distances_test = np.linalg.norm(X_test_scaled - normal_centroid, axis=1)

# Si distance > seuil, c'est une attaque
predictions = (distances_test > threshold).astype(int)

print("\n--- RÉSULTATS SUR LES DONNÉES INCONNUES ---")
print("Matrice de confusion :")
print(confusion_matrix(y_test, predictions))
print("\nRapport de classification :")
print(classification_report(y_test, predictions))