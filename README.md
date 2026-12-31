# Système de Détection d'Intrusions (IDS) Multi-classes — CIC-IDS2017

Ce dépôt contient l'ensemble du code et de la documentation réalisés dans le cadre du projet de TP **Machine Learning pour la sécurité des réseaux** (**Sujet 1 : IDS multi-classes**).

L'objectif est de concevoir, entraîner, évaluer et auditer un modèle capable de distinguer le trafic légitime (`BENIGN`) de deux familles d'attaques (`DDoS` et `Bot`) à partir d'un sous-ensemble du jeu de données **CIC-IDS2017**.

---

## 📁 Structure du dépôt

```text
projet_ids/
├── data/
│   ├── raw/                  # Fichiers CSV bruts CIC-IDS2017 (non versionnés)
│   └── processed/            # Fichiers train.csv et test.csv générés (non versionnés)
├── src/
│   ├── 01_inspect.py         # Exploration initiale, doublons, NaN et valeurs infinies
│   ├── 02_clean_split.py     # Nettoyage strict et séparation stratifiée 80/20
│   ├── 03_train_eval.py      # Sélection Top 20, CV 3-fold et évaluation des 3 modèles
│   └── 04_audit_pr_auc.py    # PR-AUC multi-classes, importances et test d'ablation
├── results/                  # Sorties et graphiques générés
├── rapport/                  # Rapport final du projet
├── .gitignore                # Exclut les gros fichiers CSV et fichiers temporaires
└── README.md
```

---

## ⚙️ Prérequis et installation

1. **Environnement Anaconda / Python 3.11** :
   ```bash
   conda create -n ids_ml python=3.11 -y
   conda activate ids_ml
   conda install pandas numpy scikit-learn matplotlib seaborn jupyter imbalanced-learn -y
   ```

2. **Données** :
   Téléchargez les deux fichiers CSV de **CIC-IDS2017** (University of New Brunswick) :
   - `Friday-WorkingHours-Morning.pcap_ISCX.csv.zip`
   - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.zip`

   Décompressez-les et placez les deux fichiers `.csv` dans le dossier `data/raw/`.

---

## ▶️ Reproduire les expériences (ordre d'exécution)

Exécutez les scripts depuis la racine du dossier `projet_ids/` :

```bash
# 1. Inspecter les données brutes (classes, doublons, NaN, inf)
python3 src/01_inspect.py

# 2. Nettoyer et créer data/processed/train.csv (80%) et test.csv (20%)
python3 src/02_clean_split.py

# 3. Sélectionner les 20 meilleures variables et comparer RandomForest, LogisticRegression et MLP
python3 src/03_train_eval.py

# 4. Calculer la PR-AUC, les importances et lancer l'audit d'ablation (sans Destination Port)
python3 src/04_audit_pr_auc.py
```

---

## 📊 Résumé des résultats (jeu de TEST : 81 081 flux)

Après suppression de **11 249 doublons exacts** et **128 lignes avec valeurs NaN/inf**, le jeu final contient **405 401 flux** (`BENIGN` : 275 439, `DDoS` : 128 014, `Bot` : 1 948).

| Modèle | F1-macro (CV) | F1-macro (TEST) | Rappel `Bot` | FPR (`BENIGN`) | Temps d'inférence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | **0.9769** | **0.9834** | 0.9897 | **0.0007** (38) | 0.2571 s |
| **MLP** | 0.9008 | 0.9107 | 0.6436 | 0.0023 (125) | 0.2604 s |
| **LogisticRegression** | 0.6236 | 0.6239 | 1.0000 | 0.2628 (14 478) | 0.0188 s |

- **PR-AUC macro (`RandomForest`)** : `0.9845` (`BENIGN` : `0.9999`, `Bot` : `0.9535`, `DDoS` : `1.0000`).
- **Audit anti-raccourci** : le retrait de `Destination Port` (variable n°1 en importance) maintient un rappel `Bot` de `0.9923`.

---

## 📚 Références

- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization* (CIC-IDS2017, UNB).
- Documentation officielle : `scikit-learn`, `pandas`, `numpy`.