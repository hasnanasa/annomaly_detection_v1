import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des modèles et des données...")
top_10_cols = joblib.load('top_10_cols.pkl')
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans_model.pkl')

# On prend un échantillon de 10 000 lignes pour que le graphique soit lisible
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
df_sample = df.sample(n=10000, random_state=42)

X = df_sample.drop(columns=['label'])
X_encoded = pd.get_dummies(X, columns=['protocol_type', 'service', 'flag'])
X_top = X_encoded[top_10_cols]
X_scaled = scaler.transform(X_top)

print("2. Réduction PCA pour la visualisation 2D...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# On projette aussi les centroïdes dans le même espace 2D
centroids_pca = pca.transform(kmeans.cluster_centers_)

print("3. Génération du graphique...")
plt.figure(figsize=(10, 7))

# 🔥 LA CORRECTION EST ICI : On utilise kmeans.predict() sur nos 10 000 lignes
labels_sample = kmeans.predict(X_scaled)

scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                      c=labels_sample, cmap='viridis', 
                      alpha=0.3, s=15, label="Connexions")

# On dessine les CENTROÏDES par-dessus avec une grosse croix rouge
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
            c='red', marker='X', s=300, edgecolors='black', 
            linewidths=2, label="Centroïdes (Centres)")

plt.title("Comment K-Means regroupe les données (Projection 2D)")
plt.xlabel("Composante Principale 1")
plt.ylabel("Composante Principale 2")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('visualisation_kmeans.png')
plt.show() # Ajouté pour que la fenêtre s'ouvre directement
print("-> Graphique sauvegardé sous 'visualisation_kmeans.png'")