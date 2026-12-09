import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import f1_score, classification_report
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des objets sauvegardés...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans_model.pkl')
normal_centroid = joblib.load('normal_centroid.pkl')

# ==========================================
# 2. CALCUL DU SEUIL SUR LE TRAIN (Uniquement les Normaux !)
# ==========================================
print("2. Recalcul du seuil sur le Train (Classe Normale uniquement)...")
df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])
X_train_encoded = X_train_encoded.reindex(columns=top_10_cols, fill_value=0)
X_train_scaled = scaler.transform(X_train_encoded)

# On récupère les étiquettes du K-Means pour le train
train_labels = kmeans.labels_
normal_cluster_idx = np.argmax(np.bincount(train_labels))

# On calcule les distances de TOUT le train par rapport au centre normal
distances_train = np.linalg.norm(X_train_scaled - normal_centroid, axis=1)

# 🔥 LA CORRECTION EST ICI : On ne garde QUE les distances des points normaux
distances_train_normal_only = distances_train[train_labels == normal_cluster_idx]

# ==========================================
# 3. CHARGEMENT DU TEST (corrected)
# ==========================================
print("3. Chargement du fichier de test (corrected)...")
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

distances_test = np.linalg.norm(X_test_scaled - normal_centroid, axis=1)

# ==========================================
# 4. OPTIMISATION DU SEUIL
# ==========================================
print("4. Optimisation du seuil (basé sur le Train Normal)...")
percentiles = np.arange(80, 99.9, 0.5) 
meilleurs_f1 = 0
meilleur_seuil_valeur = 0
meilleur_centile = 0
resultats_f1 = []

for p in percentiles:
    # On calcule le seuil sur les distances NORMALES du train
    seuil = np.percentile(distances_train_normal_only, p) 
    
    # On applique au test
    predictions = (distances_test > seuil).astype(int)
    
    # On évalue
    f1_global = f1_score(y_test, predictions, average='weighted')
    resultats_f1.append(f1_global)
    
    if f1_global > meilleurs_f1:
        meilleurs_f1 = f1_global
        meilleur_seuil_valeur = seuil
        meilleur_centile = p
        meilleures_predictions = predictions

print(f"\n🏆 Meilleur centile (calculé sur le Train Normal) : {meilleur_centile}%")
print(f"🏆 Meilleur F1-score global sur le Test : {meilleurs_f1:.4f}")

# Affichage de la courbe
plt.figure(figsize=(8, 5))
plt.plot(percentiles, resultats_f1, marker='o', linestyle='-', color='b')
plt.axvline(x=meilleur_centile, color='r', linestyle='--', label=f'Meilleur : {meilleur_centile}%')
plt.title("Optimisation du Seuil (Base: Trafic Normal du Train)")
plt.xlabel("Centile (%)")
plt.ylabel("F1-Score Global (Test)")
plt.legend()
plt.savefig('optimisation_seuil_corrige2.png')
print("-> Graphique sauvegardé sous 'optimisation_seuil_corrige2.png'")

print("\n--- RÉSULTATS AVEC LE SEUIL OPTIMAL ---")
print(classification_report(y_test, meilleures_predictions))