import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

print("1. Chargement des données...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv')
df = df.drop_duplicates()

# Préparation basique (Séparation X et y)
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])

# Encodage pour pouvoir analyser
X_encoded = pd.get_dummies(X, columns=['protocol_type', 'service', 'flag'])

# ---------------------------------------------------------
# MÉTHODE 1 : Colonnes à variance nulle (inutiles)
# ---------------------------------------------------------
print("\n--- Méthode 1 : Colonnes constantes ---")
constant_cols = [col for col in X_encoded.columns if X_encoded[col].nunique() == 1]
print(f"Colonnes qui ne changent jamais (à supprimer) : {len(constant_cols)}")
if constant_cols:
    print(f"Exemples : {constant_cols[:5]}")
    
X_clean = X_encoded.drop(columns=constant_cols)

# ---------------------------------------------------------
# MÉTHODE 3 : Feature Importance avec Random Forest
# (On l'utilise juste pour VOIR, pas pour le clustering final)
# ---------------------------------------------------------
print("\n--- Méthode 3 : Analyse de l'importance des colonnes ---")
# On entraîne un mini Random Forest
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_clean, y)

# On récupère les scores d'importance
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

print("Top 15 des colonnes les plus importantes pour détecter une attaque :")
for i in range(15):
    col_name = X_clean.columns[indices[i]]
    score = importances[indices[i]]
    print(f"  {i+1}. {col_name} : {score:.4f}")

# Graphique des 20 colonnes les plus importantes
plt.figure(figsize=(10, 6))
plt.title("Top 20 des caractéristiques les plus importantes pour détecter une anomalie")
plt.bar(range(20), importances[indices[:20]], align="center")
plt.xticks(range(20), X_clean.columns[indices[:20]], rotation=90)
plt.tight_layout()
plt.savefig('feature_importance.png')
print("\n-> Graphique sauvegardé sous 'feature_importance.png'")

# ---------------------------------------------------------
# MÉTHODE 2 : La matrice de corrélation
# ---------------------------------------------------------
print("\n--- Méthode 2 : Matrice de corrélation ---")
# On sélectionne uniquement les colonnes numériques (pas les 'service_http' etc.)
numeric_cols = X.select_dtypes(include=[np.number]).columns
corr_matrix = X[numeric_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, cmap='coolwarm', annot=False, fmt=".1f")
plt.title("Matrice de corrélation des variables numériques")
plt.savefig('correlation_matrix.png')
print("-> Graphique sauvegardé sous 'correlation_matrix.png'")