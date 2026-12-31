# Rapport de Projet : Système de Détection d'Intrusions Réseau Multi-classes (IDS)

**Module** : Machine Learning pour la sécurité des réseaux  
**Sujet** : Sujet 1 — Système de détection d'intrusions (IDS) multi-classes  
**Jeu de données** : CIC-IDS2017 (`Friday-WorkingHours-Morning` et `Friday-WorkingHours-Afternoon-DDos`)

---

## 1. Introduction et cadrage du projet

La détection d'intrusions réseau vise à identifier automatiquement des comportements malveillants au milieu d'un trafic légitime massif. Dans un contexte opérationnel, un système de détection d'intrusions (IDS) basé sur l'apprentissage automatique doit répondre à deux exigences parfois contradictoires : **ne pas laisser passer de véritables attaques** (rappel élevé) et **ne pas submerger les analystes de fausses alertes** (faible taux de faux positifs).

Ce travail porte sur la conception, l'entraînement, l'évaluation et l'audit critique d'un IDS multi-classes à partir d'un extrait de **CIC-IDS2017** couvrant trois catégories de flux :
- **`BENIGN`** : trafic réseau légitime et quotidien ;
- **`DDoS`** : attaques par déni de service distribué visant à saturer un service ;
- **`Bot`** : trafic généré par des machines compromises communiquant avec un serveur de commande et de contrôle (C2).

---

## 2. Exploration des données (EDA) et nettoyage

### 2.1 État initial des fichiers bruts

L'inspection réalisée via `src/01_inspect.py` a permis de caractériser les deux fichiers sélectionnés avant tout traitement :

| Fichier CSV | Lignes | Colonnes | `BENIGN` | `DDoS` | `Bot` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Friday-WorkingHours-Afternoon-DDos.csv` | 225 745 | 80 | 97 718 | 128 027 | 0 |
| `Friday-WorkingHours-Morning.csv` | 191 033 | 80 | 189 067 | 0 | 1 966 |
| **Total combiné** | **416 778** | **80** | **286 785** | **128 027** | **1 966** |

Les principaux constats issus de l'exploration sont les suivants :
1. **Fort déséquilibre des classes** : la classe `Bot` ne représente que 1 966 lignes sur 416 778 (moins de 0,5 % du total), ce qui expose un modèle naïf à l'ignorer.
2. **Présence de doublons exacts** : **11 249 lignes** sont strictement dupliquées sur les colonnes descriptives. Les conserver avant la séparation entraînement/test créerait une fuite de données.
3. **Valeurs invalides** : **32 cellules `NaN`** et **280 valeurs infinies (`inf` / `-inf`)** sont présentes, principalement liées à des divisions par zéro dans le calcul de certains débits (`Flow Bytes/s`).
4. **Espaces parasites et colonne dupliquée** : certains noms de colonnes comportent des espaces en début ou fin de chaîne, et une colonne dupliquée (`Fwd Header Length.1`) existe dans le jeu CIC-IDS2017.

### 2.2 Nettoyage et séparation stratifiée

Le script `src/02_clean_split.py` applique le protocole suivant :
1. Suppression des espaces parasites autour des noms de colonnes.
2. Suppression des **11 249 doublons exacts** (sur les colonnes descriptives hors `source_file`) : **405 529 lignes** restantes.
3. Remplacement des valeurs `inf` / `-inf` par `NaN`, puis suppression des lignes incomplètes (**128 lignes** supprimées) : **405 401 lignes propres** conservées.
4. Séparation **stratifiée** 80 % entraînement / 20 % test (`random_state=42`) afin de préserver les proportions exactes de chaque classe :

| Ensemble | `BENIGN` | `DDoS` | `Bot` | Total |
| :--- | :---: | :---: | :---: | :---: |
| **TRAIN (80 %)** | 220 351 | 102 411 | 1 558 | 324 320 |
| **TEST (20 %)** | 55 088 | 25 603 | 390 | 81 081 |

---
<img width="1050" height="675" alt="01_class_distribution" src="https://github.com/user-attachments/assets/b34e7bc5-029f-42b7-8d16-a86964456e91" />

## 3. Gestion du déséquilibre et sélection de variables

### 3.1 Sélection de variables sans fuite de données

Afin d'éviter toute fuite d'information, la sélection des variables a été réalisée **exclusivement sur le jeu d'entraînement** (`train.csv`) à l'aide de `SelectKBest` basé sur l'information mutuelle (`mutual_info_classif`) sur un sous-échantillon aléatoire de 60 000 flux.

Les 20 variables retenues lors de la première passe (`src/03_train_eval.py`) étaient :
`Destination Port`, `Total Length of Fwd Packets`, `Total Length of Bwd Packets`, `Fwd Packet Length Max`, `Fwd Packet Length Mean`, `Bwd Packet Length Max`, `Bwd Packet Length Mean`, `Fwd IAT Total`, `Fwd IAT Max`, `Fwd Header Length`, `Bwd Header Length`, `Packet Length Mean`, `Packet Length Variance`, `Average Packet Size`, `Avg Fwd Segment Size`, `Avg Bwd Segment Size`, `Fwd Header Length.1`, `Subflow Fwd Bytes`, `Subflow Bwd Bytes`, `Init_Win_bytes_forward`.

Dans la phase d'audit (`src/04_audit_pr_auc.py`), les colonnes se terminant par `.1` (`Fwd Header Length.1`) ont été exclues afin d'éviter la redondance exacte.

### 3.2 Gestion du déséquilibre

Pour compenser la rareté de la classe `Bot`, les algorithmes le permettant (`RandomForest` et `LogisticRegression`) ont été entraînés avec `class_weight="balanced"`, ce qui pénalise davantage les erreurs commises sur les classes minoritaires pendant l'apprentissage.

---

## 4. Comparaison des algorithmes et validation croisée

Trois familles d'algorithmes ont été comparées avec une validation croisée stratifiée à 3 plis (`StratifiedKFold`, métrique `f1_macro`) puis évaluées sur le jeu de test jamais vu :
- **Random Forest** (`n_estimators=100`, `class_weight="balanced"`)
- **Régression Logistique** (`StandardScaler` + `LogisticRegression` dans un `Pipeline`)
- **MLPClassifier** (`StandardScaler` + réseau de neurones `(64, 32)` avec `max_iter=20`)

### 4.1 Synthèse comparative sur le jeu de test (81 081 flux)

| Modèle | CV F1-macro | TEST F1-macro | Précision (macro) | Rappel (macro) | FPR (`BENIGN` -> alerte) | Entraînement | Inférence TEST |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | **0.9769 ± 0.0010** | **0.9834** | **0.9715** | **0.9962** | **0.0007** (38/55 088) | 25.20 s | 0.2571 s |
| **MLP** | 0.9008 ± 0.0052 | 0.9107 | 0.9520 | 0.8800 | 0.0023 (125/55 088) | 42.10 s | 0.2604 s |
| **LogisticRegression** | 0.6236 ± 0.0003 | 0.6239 | 0.6543 | 0.9122 | 0.2628 (14 478/55 088) | 17.23 s | **0.0188 s** |

---
<img width="1350" height="600" alt="05_model_comparison" src="https://github.com/user-attachments/assets/533ad71b-6c7d-4efc-9b57-edd8894489fd" />

## 5. Évaluation orientée sécurité

En sécurité réseau, une précision globale (*accuracy*) élevée peut masquer un échec critique sur une classe rare. L'analyse par classe met en lumière des comportements très différents :

### 5.1 Random Forest (meilleur compromis opérationnel)
- **`BENIGN`** : précision 0.9998, rappel 0.9993, F1 0.9995 (38 faux positifs sur 55 088 flux normaux, soit **0,07 %**).
- **`Bot`** : précision 0.9147, rappel 0.9897, F1 0.9507 (**386 détectés sur 390**, 4 faux négatifs et 36 `BENIGN` classés `Bot`).
- **`DDoS`** : précision 0.9999, rappel 0.9997, F1 0.9998 (**25 595 détectés sur 25 603**, 8 faux négatifs).

<img width="900" height="750" alt="02_confusion_matrix_rf" src="https://github.com/user-attachments/assets/0021c029-07b7-484c-a5f1-f5992685e71e" />

### 5.2 Régression Logistique (inexploitable en SOC)
Bien que son rappel sur `Bot` atteigne **1.0000** (390/390) et son inférence soit la plus rapide (0.0188 s), sa précision sur `Bot` chute à **0.0299** à cause de **12 643 flux normaux** classés `Bot` et **1 835** classés `DDoS`. Ce taux de faux positifs de **26,28 %** provoquerait une saturation immédiate des analystes.

### 5.3 MLPClassifier (convergence incomplète)
Avec `max_iter=20`, l'optimiseur n'a pas convergé (`ConvergenceWarning`). Il reste propre sur `BENIGN` et `DDoS` mais rate **139 `Bot` sur 390** (rappel de 0.6436), ce qui est insuffisant face à des machines déjà compromises.

### 5.4 PR-AUC (Random Forest)

La courbe Précision-Rappel (PR-AUC) est particulièrement adaptée aux classes déséquilibrées :
- **`BENIGN`** : `0.9999`
- **`Bot`** : `0.9535`
- **`DDoS`** : `1.0000`
- **Macro** : **`0.9845`**
<img width="1050" height="750" alt="03_pr_curves_rf" src="https://github.com/user-attachments/assets/827e6e3c-874b-42a5-a61b-9af89223f6d3" />

---

## 6. Analyse critique et audit des scores élevés

Un score proche de 100 % sur un jeu de données réseau doit toujours être audité avant d'être présenté comme acquis.

### 6.1 Importance des variables et test d'ablation

L'analyse des importances du `RandomForest` montre la hiérarchie suivante (top 10) :

| Rang | Variable | Importance |
| :---: | :--- | :---: |
| 1 | `Destination Port` | 0.1853 |
| 2 | `Init_Win_bytes_forward` | 0.1164 |
| 3 | `Avg Bwd Segment Size` | 0.1086 |
| 4 | `Bwd Packet Length Mean` | 0.0951 |
| 5 | `Bwd Packet Length Max` | 0.0710 |
| 6 | `Total Length of Bwd Packets` | 0.0497 |
| 7 | `Average Packet Size` | 0.0433 |
| 8 | `Subflow Bwd Bytes` | 0.0353 |
| 9 | `Fwd Packet Length Max` | 0.0346 |
| 10 | `Total Length of Fwd Packets` | 0.0344 |

Pour vérifier que le modèle ne repose pas uniquement sur le port de destination (un raccourci potentiellement fragile en production), un test d'ablation a été effectué en retirant `Destination Port` : le rappel sur **`Bot`** est resté à **0.9923** (contre 0.9897 avec le port). Le modèle s'appuie donc bien sur des caractéristiques comportementales (tailles de paquets, segments et fenêtres TCP).

### 6.2 Limites, biais du dataset et généralisation
- **Trafic simulé en laboratoire** : les deux fichiers du vendredi de CIC-IDS2017 reflètent des scénarios spécifiques générés sur une même journée.
- **Découpage aléatoire** : même après suppression des doublons exacts, les ensembles d'entraînement et de test partagent le même contexte réseau et temporel. Les performances réelles sur un autre jour, une autre entreprise ou des attaques inédites (*zero-day*) seront probablement inférieures.
- **Impact opérationnel** : dans un réseau de grande taille traitant des millions de flux par heure, même un FPR de 0,07 % génère un volume d'alertes non négligeable nécessitant une corrélation ou un filtrage supplémentaire.

---
<img width="1200" height="750" alt="04_feature_importances_rf" src="https://github.com/user-attachments/assets/44e61ef7-1a56-4eba-9a62-9852af84a8ed" />

## 7. Proposition de déploiement dans un réseau réel

Pour déployer ce modèle sans risquer de perturber la production, l'architecture suivante est recommandée :

1. **Collecte passive (port miroir / SPAN)** : le capteur reçoit une copie du trafic sur un point d'agrégation central. Aucune coupure réseau n'est possible en phase initiale.
2. **Extraction des flux et prétraitement** : conversion des paquets en métriques de flux équivalentes à celles du dataset (en micro-batch) avec les mêmes règles de nettoyage (`NaN`/`inf`).
3. **Inférence et gestion des alertes** : exécution du `RandomForest` avec un **seuil de confiance** configurable ; les flux suspects sont envoyés vers le SIEM ou corrélés avec un IDS à signatures (ex. : Suricata) pour réduire la fatigue des analystes.
4. **Maintenance et suivi de la dérive** : surveillance continue de la distribution des variables et du taux d'alertes, avec ré-entraînement périodique sur de nouveaux flux étiquetés et validation sur une période temporelle distincte.

---

## 8. Conclusion

Ce projet démontre qu'il est possible de construire un IDS multi-classes performant sur **CIC-IDS2017** en appliquant une méthodologie rigoureuse : suppression des doublons, nettoyage des valeurs invalides, séparation stratifiée et audit des variables dominantes. Parmi les trois modèles évalués, **Random Forest** offre le meilleur compromis sécurité/opérationnel (**F1-macro : 0.9834**, **PR-AUC macro : 0.9845**, **FPR : 0.07 %**), tout en conservant une excellente détection de la classe minoritaire `Bot` même sans `Destination Port`.

---

## Références

- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization* (CIC-IDS2017). Canadian Institute for Cybersecurity, University of New Brunswick.
- Documentation `scikit-learn` (RandomForestClassifier, LogisticRegression, MLPClassifier, SelectKBest, StratifiedKFold, metrics).
