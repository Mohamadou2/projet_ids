from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("/home/mamadou/anaconda3/envs/ids_ml/projet_ids/data/raw")

files = sorted(RAW_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError("Aucun fichier CSV trouvé dans data/raw/")

frames = []
for f in files:
    df_part = pd.read_csv(f, low_memory=False)
    # Nettoie les espaces parasites autour des noms de colonnes
    df_part.columns = df_part.columns.str.strip()
    df_part["source_file"] = f.name
    print(f"\n=== {f.name} ===")
    print(f"Lignes : {len(df_part)} | Colonnes : {df_part.shape[1]}")
    if "Label" in df_part.columns:
        print("Répartition des labels :")
        print(df_part["Label"].value_counts(dropna=False))
    frames.append(df_part)

df = pd.concat(frames, ignore_index=True)

print("\n=== VUE GLOBALE COMBINÉE ===")
print(f"Total lignes : {len(df)} | Total colonnes : {df.shape[1]}")

# Doublons exacts (en ignorant la colonne source_file ajoutée)
feature_cols = [c for c in df.columns if c != "source_file"]
nb_dupes = df.duplicated(subset=feature_cols).sum()
print(f"Doublons exacts : {nb_dupes}")

# Valeurs manquantes (NaN) et infinies (inf / -inf)
nan_total = df.isna().sum().sum()
num_df = df.select_dtypes(include=[np.number])
inf_total = np.isinf(num_df.to_numpy()).sum()
print(f"Cellules NaN : {nan_total} | Valeurs infinies (inf/-inf) : {inf_total}")

print("\nAperçu des 15 premières colonnes :")
print(list(df.columns[:15]))