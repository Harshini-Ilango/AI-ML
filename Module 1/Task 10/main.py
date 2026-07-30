# Assignment 10 - End-to-End AI Project
# Titanic Survival Prediction

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
titanic = pd.read_csv("train.csv")
print("Dataset Loaded Successfully")
print(titanic.head())

# Data Cleaning
titanic["Age"] = titanic["Age"].fillna(titanic["Age"].median())
titanic["Embarked"] = titanic["Embarked"].fillna(titanic["Embarked"].mode()[0])
titanic["Fare"] = titanic["Fare"].fillna(titanic["Fare"].median())
titanic = titanic.drop(columns=["Cabin"])

# Feature Engineering
titanic["FamilySize"] = titanic["SibSp"] + titanic["Parch"] + 1
titanic["Sex"] = titanic["Sex"].map({
    "male": 0,
    "female": 1
})
titanic["Embarked"] = titanic["Embarked"].map({
    "S": 0,
    "C": 1,
    "Q": 2
})

# Visualization
plt.figure(figsize=(6,4))
titanic["Survived"].value_counts().plot(kind="bar")
plt.title("Passenger Survival")
plt.savefig("plots/survival.png")
plt.show()

# Select Features
X = titanic[[
    "Pclass",
    "Sex",
    "Age",
    "Fare",
    "FamilySize",
    "Embarked"
]]
y = titanic["Survived"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_prediction = log_model.predict(X_test)
log_accuracy = accuracy_score(y_test, log_prediction)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_prediction = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_prediction)

print()
print("Logistic Regression Accuracy :", log_accuracy)
print("Random Forest Accuracy :", rf_accuracy)

# Save Results
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        log_accuracy,
        rf_accuracy
    ]
})
results.to_csv("output/model_results.csv", index=False)

with open("output/business_insights.txt", "w") as file:
    file.write("Business Insights\n")
    file.write("-----------------\n")
    file.write("Female passengers had higher survival chances.\n")
    file.write("First-class passengers survived more often.\n")
    file.write("Random Forest produced higher prediction accuracy.\n")

print()
print("Project Completed Successfully")
