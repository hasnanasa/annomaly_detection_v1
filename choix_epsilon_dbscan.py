import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des données d'entraînement...")
top_10_cols = joblib.load('hybride_top10.pkl')
scaler = joblib.load('hybride_scaler.pkl')

df_train = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
X_train = df_train.drop(columns=['label'])
X_train_encoded = pd.get_dummies(X_train, columns=['protocol_type', 'service', 'flag'])
X_train_encoded = X_train_encoded.reindex(columns=top_10_cols, fill_value=0)
X_train_scaled = scaler.transform(X_train_encoded)

# On prend un échantillon pour que le calcul soit rapide (comme pour l'entraînement)
sample_idx = np.random.choice(X_train_scaled.shape[0], 20000, replace=False)
X_sample = X_train_scaled[sample_idx]

print("2. Calcul des distances au 5ème voisin le plus proche (K-distance graph)...")
# min_samples = 5 dans notre projet
neighbors = NearestNeighbors(n_neighbors=5)
neighbors_fit = neighbors.fit(X_sample)
distances, indices = neighbors_fit.kneighbors(X_sample)

# On récupère la distance au 5ème voisin (index 4) et on la trie
distances_5th_neighbor = np.sort(distances[:, 4], axis=0)

print("3. Génération du graphique...")
plt.figure(figsize=(10, 6))

# On trace la courbe
plt.plot(distances_5th_neighbor, color='blue', linewidth=2)

# On ajoute une ligne horizontale pour montrer la valeur choisie (0.03 ou autre)
# Si ton eps calculé est 0.03, la ligne sera à 0.03. 
# Sinon, le script va calculer le 90ème centile pour l'afficher dynamiquement.
seuil_eps = np.percentile(distances_5th_neighbor, 90)
plt.axhline(y=seuil_eps, color='red', linestyle='--', label=f"Epsilon choisi (90ème centile) = {seuil_eps:.4f}")

plt.title("Choix du paramètre Epsilon via le K-distance Graph")
plt.xlabel("Points de données triés par distance")
plt.ylabel("Distance au 5ème voisin le plus proche")
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig('choix_epsilon_dbscan.png')
print(f"-> Graphique sauvegardé sous 'choix_epsilon_dbscan.png'")
print(f"-> La valeur de Epsilon calculée est : {seuil_eps:.4f}")