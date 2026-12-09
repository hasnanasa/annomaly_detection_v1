#c projet est juste pour le pca 


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

print("1. Chargement et Préparation...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])
X_encoded = pd.get_dummies(X, columns=['protocol_type', 'service', 'flag'])

# 2. On utilise le Random Forest JUSTE pour trouver les Top 10 colonnes
print("2. Calcul de l'importance des colonnes...")
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_encoded, y)

# On récupère les 10 noms de colonnes les plus importantes
importances = rf.feature_importances_
top_10_indices = np.argsort(importances)[-10:] # Les 10 derniers du tri (les plus grands)
top_10_cols = X_encoded.columns[top_10_indices]
print(f"Les 10 colonnes sélectionnées : {list(top_10_cols)}")

# 3. On filtre nos données pour ne garder QUE ces 10 colonnes !
X_top = X_encoded[top_10_cols]

# 4. Normalisation (StandardScaler est obligatoire)
X_scaled = StandardScaler().fit_transform(X_top)

# 5. Visualisation PCA (sur les 10 colonnes)
X_pca = PCA(n_components=2).fit_transform(X_scaled)

# 6. Clustering K-Means
print("\n3. Entraînement de K-Means sur les 10 colonnes...")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 7. Affichage du graphique
plt.figure(figsize=(10, 6))
plt.scatter(X_pca[clusters == 0, 0], X_pca[clusters == 0, 1], c='blue', label='Cluster 0', alpha=0.3, s=5)
plt.scatter(X_pca[clusters == 1, 0], X_pca[clusters == 1, 1], c='orange', label='Cluster 1', alpha=0.8, s=10)
plt.title("K-Means (Top 10 Features) - Projection PCA")
plt.legend()
plt.savefig('kmeans_top10_result.png')
print("-> Graphique sauvegardé sous 'kmeans_top10_result.png'")

# 8. Évaluation
print("\n4. Matrice de confusion :")
print(confusion_matrix(y, clusters))

print("\n5. Rapport de classification :")
print(classification_report(y, clusters))