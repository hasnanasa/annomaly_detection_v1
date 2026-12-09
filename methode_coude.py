import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement et Préparation...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])
X_encoded = pd.get_dummies(X, columns=['protocol_type', 'service', 'flag'])

# ==========================================
# ON SÉPARE D'ABORD (Train 80% / Test 20%)
# ==========================================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.20, random_state=42, stratify=y
)

# ==========================================
# SÉLECTION DES FEATURES (Sur le Train Uniquement)
# ==========================================
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_raw, y_train)
top_10_cols = X_train_raw.columns[np.argsort(rf.feature_importances_)[-10:]]

X_train_top = X_train_raw[top_10_cols]

# Normalisation sur le Train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_top)

# ==========================================
# MÉTHODE DU COUDE (Sur le Train Uniquement)
# ==========================================
print("2. Calcul de l'inertie pour k=1 à 10 (sur le Train Set)...")
inerties = []
ks = range(1, 11)

for k in ks:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_train_scaled)
    inerties.append(kmeans.inertia_)

# Affichage du graphique
plt.figure(figsize=(8, 5))
plt.plot(ks, inerties, marker='o', linestyle='-', color='b')
plt.title("Méthode du Coude (calculée sur le Train Set uniquement)")
plt.xlabel("Nombre de clusters (k)")
plt.ylabel("Inertie (Somme des distances au carré)")
plt.xticks(ks)

# On trace la ligne rouge pour montrer notre choix
plt.axvline(x=2, color='r', linestyle='--', label="Choix : k=2")
plt.legend()

plt.savefig('methode_coude_stricte.png')
print("\n-> Graphique sauvegardé sous 'methode_coude_stricte.png'")