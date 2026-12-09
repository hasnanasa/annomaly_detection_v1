import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("=== PIPELINE STRICT SANS FUITE DE DONNÉES ===")

# 1. CHARGEMENT
print("\n1. Chargement des données...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])

# 2. SÉPARATION (LA RACINE DU CHANGEMENT)
# On sépare AVANT de faire le moindre calcul statistique.
print("2. Séparation stricte Train (80%) / Test (20%)...")
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. ENCODAGE (One-Hot)
print("3. Encodage des variables catégorielles...")
categorical_cols = ['protocol_type', 'service', 'flag']

# On encode le Train
X_train_encoded = pd.get_dummies(X_train_raw, columns=categorical_cols)
# On encode le Test et on s'assure d'avoir les mêmes colonnes que le Train
X_test_encoded = pd.get_dummies(X_test_raw, columns=categorical_cols)
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

# 4. SÉLECTION DES FEATURES (Sur le Train UNIQUEMENT)
print("4. Sélection des 10 meilleures colonnes (sur le Train uniquement)...")
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_encoded, y_train) # Le Random Forest ne voit que le Train !
top_10_cols = X_train_encoded.columns[np.argsort(rf.feature_importances_)[-10:]]

# On filtre le Train et le Test avec ces 10 colonnes
X_train_top = X_train_encoded[top_10_cols]
X_test_top = X_test_encoded[top_10_cols]

# 5. NORMALISATION (Sur le Train UNIQUEMENT)
print("5. Normalisation (StandardScaler sur le Train uniquement)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_top) # On apprend les règles sur le Train
X_test_scaled = scaler.transform(X_test_top)       # On applique les règles au Test

# 6. K-MEANS (Sur le Train UNIQUEMENT)
print("6. Entraînement de K-Means...")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_train_scaled)

# 7. PRÉDICTION ET ÉVALUATION FINALE
print("\n7. Évaluation sur le Test Set (Données inconnues) :")
predictions_test = kmeans.predict(X_test_scaled)

# Alignement des clusters (au cas où K-Means inverse 0 et 1)
if np.mean(predictions_test) > 0.5:
    predictions_test = np.where(predictions_test == 1, 0, 1)

print("\n--- MATRICE DE CONFUSION ---")
print(confusion_matrix(y_test, predictions_test))
print("\n--- RAPPORT DE CLASSIFICATION ---")
print(classification_report(y_test, predictions_test))