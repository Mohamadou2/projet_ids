from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {RAW_DIR}")

frames = []
for f in files:
    part = pd.read_csv(f, low_memory=False)
    part.columns = part.columns.str.strip()
    part["source_file"] = f.name
    frames.append(part)

df = pd.concat(frames, ignore_index=True)
print(f"Lignes initiales : {len(df)}")

# 1. Supprimer les doublons exacts sur les colonnes descriptives (hors source_file)
feature_cols = [c for c in df.columns if c != "source_file"]
df = df.drop_duplicates(subset=feature_cols).reset_index(drop=True)
print(f"Après suppression des doublons exacts : {len(df)}")

# 2. Remplacer inf/-inf par NaN, puis supprimer les lignes avec NaN
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

nb_lignes_avant_nan = len(df)
df = df.dropna().reset_index(drop=True)
print(
    f"Lignes supprimées pour NaN / inf : {nb_lignes_avant_nan - len(df)} | Restantes : {len(df)}"
)

# 3. Séparation stratifiée 80% train / 20% test (garde les mêmes proportions de classes)
train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["Label"]
)

train_df.to_csv(OUT_DIR / "train.csv", index=False)
test_df.to_csv(OUT_DIR / "test.csv", index=False)

print("\nRépartition dans TRAIN (80%) :")
print(train_df["Label"].value_counts())

print("\nRépartition dans TEST (20%) :")
print(test_df["Label"].value_counts())