from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

train_df = pd.read_csv(PROC_DIR / "train.csv", low_memory=False)
test_df = pd.read_csv(PROC_DIR / "test.csv", low_memory=False)

# 1. Répartition des classes (Train)
plt.figure(figsize=(7, 4.5))
counts = train_df["Label"].value_counts()
ax = sns.barplot(x=counts.index, y=counts.values, palette="viridis")
plt.yscale("log")
plt.title("Répartition des classes (jeu d'entraînement, échelle log)")
plt.ylabel("Nombre de flux (log)")
plt.xlabel("Classe")
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(RES_DIR / "01_class_distribution.png", dpi=150)
plt.close()

# Préparation des variables (même pipeline que 04_audit_pr_auc.py)
drop_cols = [c for c in ["Label", "source_file"] if c in train_df.columns]
num_cols = [
    c for c in train_df.select_dtypes(include=[np.number]).columns
    if c not in drop_cols and not c.endswith(".1")
]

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
y_pred = rf.predict(X_test_full[cols])
y_proba = rf.predict_proba(X_test_full[cols])
classes = list(rf.classes_)

# 2. Matrice de confusion RandomForest
cm = confusion_matrix(y_test, y_pred, labels=classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap="Blues", ax=ax, values_format="d")
plt.title("Matrice de confusion — RandomForest (TEST)")
plt.tight_layout()
plt.savefig(RES_DIR / "02_confusion_matrix_rf.png", dpi=150)
plt.close()

# 3. Courbes Precision-Recall par classe
y_test_bin = label_binarize(y_test, classes=classes)
plt.figure(figsize=(7, 5))
for i, c in enumerate(classes):
    precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
    ap = average_precision_score(y_test_bin[:, i], y_proba[:, i])
    plt.plot(recall, precision, lw=2, label=f"{c} (PR-AUC = {ap:.4f})")
plt.xlabel("Rappel")
plt.ylabel("Précision")
plt.title("Courbes Precision-Recall — RandomForest (TEST)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(RES_DIR / "03_pr_curves_rf.png", dpi=150)
plt.close()

# 4. Top 10 des variables les plus importantes
imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=True).tail(10)
plt.figure(figsize=(8, 5))
imp.plot(kind="barh", color="#2b6cb0")
plt.title("Top 10 des variables les plus importantes — RandomForest")
plt.xlabel("Importance relative")
plt.tight_layout()
plt.savefig(RES_DIR / "04_feature_importances_rf.png", dpi=150)
plt.close()

# 5. Comparaison synthétique des 3 modèles (résultats issus de 03_train_eval.py)
summary = pd.DataFrame({
    "Modèle": ["RandomForest", "MLP", "LogisticRegression"],
    "F1-macro": [0.9834, 0.9107, 0.6239],
    "FPR (BENIGN)": [0.0007, 0.0023, 0.2628],
})
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
sns.barplot(data=summary, x="Modèle", y="F1-macro", ax=axes[0], palette="Blues_d")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("F1-macro sur TEST (plus haut = mieux)")
sns.barplot(data=summary, x="Modèle", y="FPR (BENIGN)", ax=axes[1], palette="Reds_d")
axes[1].set_title("Taux de faux positifs (plus bas = mieux)")
plt.tight_layout()
plt.savefig(RES_DIR / "05_model_comparison.png", dpi=150)
plt.close()

print(f"5 graphiques enregistrés dans : {RES_DIR}")