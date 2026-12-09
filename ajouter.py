import pandas as pd

# 1. On ouvre le fichier "kddcup.names" que tu viens de trouver
with open('kddcup.names', 'r') as f:
    lines = f.readlines()

# 2. On extrait automatiquement les noms des colonnes
columns = []
for line in lines[1:]: # On saute la première ligne (la liste des attaques)
    if ':' in line:
        # On prend le nom avant les deux points (ex: "duration: continuous" -> "duration")
        col_name = line.split(':')[0].strip() 
        columns.append(col_name)

# 3. On ajoute le nom de la dernière colonne (les labels)
columns.append('label')

# 4. On lit le fichier de données BRUT et on applique les noms
df = pd.read_csv('kddcup.data_10_percent_corrected', names=columns)

# 5. On sauvegarde le résultat dans un NOUVEAU fichier propre !
df.to_csv('KDD_Clean_Avec_Noms.csv', index=False)

print("✅ Bingo ! Le fichier 'KDD_Clean_Avec_Noms.csv' a été créé.")
print(f"Il contient {df.shape[0]} lignes et {df.shape[1]} colonnes.")