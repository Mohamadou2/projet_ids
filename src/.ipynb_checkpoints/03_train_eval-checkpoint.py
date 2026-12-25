from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

X_train_full = train_df[num_cols]
y_train = train_df["Label"]

X_test_full = test_df[num_cols]
y_test = test_df["Label"]

# 1. Sélection des 20 variables les plus informatives uniquement sur TRAIN
# (on utilise un sous-échantillon rapide pour mutual_info_classif afin de ne pas attendre longtemps)
sample_size = min(60000, len(X_train_full))
rng = np.random.RandomState(42)
idx_sample = rng.choice(len(X_train_full), size=sample_size, replace=False)

selector = SelectKBest(score_func=mutual_info_classif, k=20)
selector.fit(X_train_full.iloc[idx_sample], y_train.iloc[idx_sample])

selected_cols = list(X_train_full.columns[selector.get_support()])
print("Variables sélectionnées (top 20) :")
print(selected_cols)

X_train = X_train_full[selected_cols]
X_test = X_test_full[selected_cols]

# 2. Définition des 3 algorithmes (avec gestion du déséquilibre)
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                max_iter=500, class_weight="balanced", random_state=42
            ),
        ),
    ]),
    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=20, random_state=42
            ),
        ),
    ]),
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n==================== {name} ====================")
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    print(
        f"Validation croisée (F1-macro moyen) : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    inf_time = time.perf_counter() - t1

    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # Taux de faux positifs global : parmi les vrais BENIGN, combien ont été prédits comme attaque ?
    is_benign_true = y_test == "BENIGN"
    fp_benign = ((is_benign_true) & (y_pred != "BENIGN")).sum()
    fpr_benign = fp_benign / max(1, is_benign_true.sum())

    print(f"Temps entraînement : {train_time:.2f}s | Temps inférence TEST : {inf_time:.4f}s")
    print(
        f"TEST -> Précision (macro) : {prec_macro:.4f} | Rappel (macro) : {rec_macro:.4f} | F1 (macro) : {f1_macro:.4f}"
    )
    print(
        f"Taux de faux positifs sur BENIGN (FPR) : {fpr_benign:.4f} ({fp_benign}/{is_benign_true.sum()})"
    )
    print("\nRapport détaillé par classe :")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(pd.crosstab(y_test, y_pred, rownames=["Vrai"], colnames=["Prédit"]))