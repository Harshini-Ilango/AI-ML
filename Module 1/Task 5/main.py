import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# Load Dataset
data = pd.read_csv("train.csv")
print("Dataset Loaded Successfully\n")
print(data.head())

# Dataset Information
print("\nDataset Information")
print(data.info())

print("\nMissing Values Before Cleaning")
print(data.isnull().sum())

# Exploratory Data Analysis
plt.figure(figsize=(6,4))
data["Survived"].value_counts().plot(kind="bar")
plt.title("Passenger Survival Count")
plt.xlabel("Survived")
plt.ylabel("Number of Passengers")
plt.savefig("plots/survival_count.png")
plt.show()

# Handle Missing Values
data["Age"] = data["Age"].fillna(data["Age"].median())
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])
data["Fare"] = data["Fare"].fillna(data["Fare"].median())
data = data.drop(columns=["Cabin"])

# Convert Text into Numbers
data["Sex"] = data["Sex"].map({
    "male": 0,
    "female": 1
})
data["Embarked"] = data["Embarked"].map({
    "S": 0,
    "C": 1,
    "Q": 2
})

# Remove any remaining missing values
data = data.dropna()

print("\nMissing Values After Cleaning")
print(data.isnull().sum())

# Select Features
X = data[[
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"
]]
y = data["Survived"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_prediction = log_model.predict(X_test)
log_accuracy = accuracy_score(y_test, log_prediction)

print("\nLogistic Regression Accuracy")
print(log_accuracy)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
rf_model.fit(X_train, y_train)
rf_prediction = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_prediction)

print("\nRandom Forest Accuracy")
print(rf_accuracy)

# Compare Models
result = pd.DataFrame()
result["Model"] = [
    "Logistic Regression", "Random Forest"
]
result["Accuracy"] = [log_accuracy, rf_accuracy]

print("\nModel Comparison")
print(result)

# Accuracy Plot
plt.figure(figsize=(6,4))
plt.bar(result["Model"], result["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.savefig("plots/model_comparison.png")
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, rf_prediction)
display = ConfusionMatrixDisplay(
    confusion_matrix=cm, 
    display_labels=["Not Survived", "Survived"]
)
display.plot(cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.savefig("plots/confusion_matrix.png")
plt.show()

# Save Results
result.to_csv("output/model_comparison.csv", index=False)

with open("output/results.txt", "w") as file:
    file.write("Titanic Survival Prediction\n")
    file.write("-----------------------------\n")
    file.write(f"Logistic Regression Accuracy : {log_accuracy:.4f}\n")
    file.write(f"Random Forest Accuracy : {rf_accuracy:.4f}\n")

print("\nResults Saved Successfully")

# Recommendation
print("\nDeployment Recommendation")
if rf_accuracy > log_accuracy:
    print("Random Forest is the better model because it has higher accuracy.")
elif log_accuracy > rf_accuracy:
    print("Logistic Regression is the better model because it has higher accuracy.")
else:
    print("Both models have almost the same accuracy.")

print("\nAssignment 5 Completed Successfully")
