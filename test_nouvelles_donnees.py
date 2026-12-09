import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

print("1. Chargement des données...")
df = pd.read_csv('KDD_Clean_Avec_Noms.csv').drop_duplicates()
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])

# ==========================================
# ÉTAPE 1 : SIMULATION DE NOUVELLES DONNÉES
# ==========================================
# On va mettre 5 lignes de côté pour simuler l'arrivée de "nouvelles connexions"
print("2. Création d'un fichier de 'nouvelles données' (5 lignes inconnues)...")
X_new_data = X.sample(n=5, random_state=99) # On prend 5 lignes au hasard
y_new_real = y.loc[X_new_data.index] # On garde la vraie réponse pour vérifier

# On retire ces 5 lignes du dataset d'entraînement pour ne pas tricher
X = X.drop(X_new_data.index)
y = y.drop(X_new_data.index)

# ==========================================
# ÉTAPE 2 : ENTRAÎNEMENT DU PIPELINE SUR LE RESTE
# ==========================================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Sélection des 10 colonnes
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_raw, y_train)
top_10_cols = X_train_raw.columns[np.argsort(rf.feature_importances_)[-10:]]

# Normalisation
scaler = StandardScaler()
X_train_top = pd.get_dummies(X_train_raw, columns=['protocol_type', 'service', 'flag'])[top_10_cols]
X_train_scaled = scaler.fit_transform(X_train_top)

# Entraînement K-Means
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_train_scaled)

# ==========================================
# ÉTAPE 3 : PRÉDICTION SUR LES NOUVELLES DONNÉES
# ==========================================
print("\n3. Application du modèle sur les 5 nouvelles connexions...")

# 1. Encodage (on aligne les colonnes avec celles du train)
X_new_encoded = pd.get_dummies(X_new_data, columns=['protocol_type', 'service', 'flag'])
X_new_encoded = X_new_encoded.reindex(columns=pd.get_dummies(X_train_raw, columns=['protocol_type', 'service', 'flag']).columns, fill_value=0)

# 2. Sélection des 10 colonnes
X_new_top = X_new_encoded[top_10_cols]

# 3. Normalisation (avec le scaler du Train !)
X_new_scaled = scaler.transform(X_new_top)

# 4. Prédiction
predictions = kmeans.predict(X_new_scaled)

# ==========================================
# ÉTAPE 4 : AFFICHAGE DES RÉSULTATS
# ==========================================
print("\n--- RÉSULTATS DU MODÈLE SUR LES NOUVELLES DONNÉES ---")
for i in range(5):
    vrai_label = "Attaque" if y_new_real.iloc[i] == 1 else "Normal"
    
    # Si le cluster 1 correspond à l'attaque (vérification basique)
    if np.mean(predictions) > 0.5:
        cluster_pred = 1 - predictions[i]
    else:
        cluster_pred = predictions[i]
        
    pred_label = "🚨 ATTAQUE" if cluster_pred == 1 else "✅ NORMAL"
    
    print(f"Connexion {i+1} | Vraie classe : {vrai_label:7} | Prédiction IA : {pred_label}")