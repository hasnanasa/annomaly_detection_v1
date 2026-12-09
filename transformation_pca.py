import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load your new clean CSV
df = pd.read_csv('KDD_Clean_Avec_Noms.csv')

# 2. Remove duplicates (KDD dataset has a TON of identical rows)
df = df.drop_duplicates()

# 3. Separate the labels (y) from the features (X)
# Convert 'normal.' to 0, and everything else (attacks) to 1
y = df['label'].apply(lambda x: 0 if x == 'normal.' else 1)
X = df.drop(columns=['label'])

# 4. One-Hot Encoding for text columns
# This turns 'tcp', 'http' into math (0s and 1s)
categorical_cols = ['protocol_type', 'service', 'flag']
X_encoded = pd.get_dummies(X, columns=categorical_cols)

print(f"Number of columns after One-Hot Encoding: {X_encoded.shape[1]}")

# 5. Standard Scaling (Crucial!)
# Makes sure big numbers like src_bytes (100,000) don't overpower small numbers like serror_rate (0.01)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# 6. PCA - Reduce 120+ dimensions down to 2 for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 7. Plot the data (Colored by the TRUE labels to see if anomalies are visible)
plt.figure(figsize=(10, 6))
# Normal traffic in blue
plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c='blue', label='Normal', alpha=0.3, s=5)
# Attacks (Anomalies) in red
plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c='red', label='Attack (Anomaly)', alpha=0.8, s=10)

plt.title("PCA Projection of KDD Cup 1999 (True Labels)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.show()