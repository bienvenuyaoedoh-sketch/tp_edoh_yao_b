   # structure du projet
fraud_detection_project/
│
├── data/
│   └── fraud_dataset.csv
│
├── src/
│   └── main.py
│
├── README.md
│
└── requirements.txt

# code source (src/main.py) executable

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# 1. Chargement des données
# =========================
file = "../data/fraud_dataset.csv"
df = pd.read_csv(file)

print("Aperçu :")
print(df.head())

print("\nInfos :")
print(df.info())

print("\nStatistiques :")
print(df.describe())

# =========================
# 2. Visualisation
# =========================
sns.countplot(x="Fraudulent", data=df)
plt.title("Distribution fraude vs non fraude")
plt.show()

# Corrélation
numeric_df = df.select_dtypes(include=["int64", "float64"])
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), cmap="coolwarm")
plt.title("Matrice de corrélation")
plt.show()

# =========================
# 3. Prétraitement
# =========================

# Encodage
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Séparation
X = df.drop("Fraudulent", axis=1)
y = df["Fraudulent"]

# Normalisation
scaler = StandardScaler()
X = scaler.fit_transform(X)

# =========================
# 4. Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 5. Modèle + GridSearch
# =========================
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train, y_train)

print("\nMeilleurs paramètres :", grid_search.best_params_)

# =========================
# 6. Évaluation
# =========================
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

#  