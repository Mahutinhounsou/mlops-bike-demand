
# 🚲 Bike Sharing Demand – MLOps Project

## 📌 Description
Ce projet met en œuvre un **pipeline MLOps reproductible** pour prédire la demande horaire de vélos en libre-service à partir de données temporelles et météorologiques.

L’objectif est de couvrir l’ensemble des **étapes clés d’un projet de Machine Learning** :
- préparation des données,
- feature engineering,
- modélisation,
- évaluation des performances,
- reproductibilité via scripts et notebooks.

---

## 📂 Structure du projet

```

mlops-bike-demand/
│
├── data/
│   ├── raw/              # Données brutes
│   ├── processed/        # Données nettoyées
│   └── features/         # Données finales avec features
│
├── src/
│   ├── data/
│   │   └── prepare.py    # Préparation des données
│   ├── features/
│   │   └── build.py      # Feature engineering
│   └── models/
│       ├── train.py      # Entraînement du modèle
│       └── evaluate.py   # Évaluation
│
├── jobs/
│   ├── job_prepare.sh
│   ├── job_features.sh
│   ├── job_train.sh
│   └── job_evaluate.sh
│
├── notebooks/
│   ├── 01_exploration.ipynb   # Analyse exploratoire (EDA)
│   └── 02_results.ipynb       # Résultats et évaluation
│
├── reports/
│   ├── figures/          # Graphiques générés
│   └── results/          # Métriques (JSON)
│
├── models/               # Modèles entraînés (non versionnés)
├── requirements.txt
├── .gitignore
└── README.md

````

---

## ⚙️ Installation de l’environnement

Créer un environnement virtuel et installer les dépendances :

```bash
python -m venv .venv
source .venv/bin/activate  # ou .venv\Scripts\activate sous Windows
pip install -r requirements.txt
````

---

## ▶️ Exécution du pipeline MLOps

Les différentes étapes sont automatisées via des scripts shell.

### 1️⃣ Préparation des données

```bash
bash jobs/job_prepare.sh
```

### 2️⃣ Feature engineering

```bash
bash jobs/job_features.sh
```

### 3️⃣ Entraînement du modèle

```bash
bash jobs/job_train.sh
```

### 4️⃣ Évaluation

```bash
bash jobs/job_evaluate.sh
```

Les métriques sont sauvegardées dans :

```
reports/results/metrics.json
```

---

## 📊 Analyse exploratoire et résultats

* **01_exploration.ipynb**
  Analyse des tendances temporelles et de l’influence des variables météorologiques sur la demande.

* **02_results.ipynb**
  Analyse des performances du modèle, comparaison avec une baseline et visualisation des prédictions.

---

## 📈 Évaluation des performances

Les performances sont évaluées à l’aide de :

* **MAE (Mean Absolute Error)**
* **RMSE (Root Mean Squared Error)**

Une **baseline naïve** est utilisée afin de vérifier que le modèle apporte un gain réel.

Les résultats montrent une **amélioration significative** par rapport à la baseline, validant la pertinence du pipeline.

---

## 🔍 Bonnes pratiques MLOps

* séparation claire des étapes (data / features / model),
* absence de fuite de données (suppression de `casual` et `registered`),
* split temporel respecté,
* métriques sauvegardées,
* pipeline entièrement reproductible.

---

## 🚀 Améliorations possibles

* validation temporelle glissante,
* modèles plus performants (Gradient Boosting, XGBoost),
* ajout de variables externes (vacances, événements),
* suivi des expériences (MLflow).


