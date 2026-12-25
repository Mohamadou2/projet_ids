from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import label_binarize

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(PROC_DIR / "train.csv", low_memory=False)
test_df = pd.read_csv(PROC_DIR / "test.csv", low_memory=False)

drop_cols = [c for c in ["Label", "source_file"] if c in train_df.columns]
num_cols = [
    c
    for c in train_df.select_dtypes(include=[np.number]).columns
    if c not in drop_cols
]

# Retire la colonne dupliquée connue si présente
num_cols = [c for c in num_cols if not c.endswith(".1")]

X_train_full, y_train = train_df[num_cols], train_df["Label"]
X_test_full, y_test = test_df[num_cols], test_df["Label"]

rng = np.random.RandomState(42)
idx = rng.choice(len(X_train_full), size=min(60000, len(X_train_full)), replace=False)

selector = SelectKBest(score_func=mutual_info_classif, k=20)
selector.fit(X_train_full.iloc[idx], y_train.iloc[idx])
cols = list(X_train_full.columns[selector.get_support()])

rf = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train_full[cols], y_train)

# 1. PR-AUC multi-classes (macro & par classe)
classes = list(rf.classes_)
y_test_bin = label_binarize(y_test, classes=classes)
y_proba = rf.predict_proba(X_test_full[cols])

print("=== PR-AUC (RandomForest) ===")
for i, c in enumerate(classes):
  ap = average_precision_score(y_test_bin[:, i], y_proba[:, i])
  print(f"  {c:8s} : {ap:.4f}")
print(
    f"  Macro    : {average_precision_score(y_test_bin, y_proba, average='macro'):.4f}"
)

# 2. Top 10 variables les plus importantes selon le modèle
imp = pd.Series(rf.feature_importances_, index=cols).sort_values(
    ascending=False
)
print("\n=== Top 10 importances (RandomForest) ===")
print(imp.head(10).round(4))

# 3. Audit anti-triche : retirer la variable n°1 et observer l'impact
cols_no_top1 = [c for c in cols if c != imp.index[0]]
rf_abl = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
)
rf_abl.fit(X_train_full[cols_no_top1], y_train)
pred_abl = rf_abl.predict(X_test_full[cols_no_top1])
bot_recall_abl = (
    (y_test == "Bot") & (pred_abl == "Bot")
).sum() / (y_test == "Bot").sum()
print(f"\nAblation sans '{imp.index[0]}' -> Rappel Bot : {bot_recall_abl:.4f}")