# Import required libraries

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load dataset

iris = load_iris()

# Features (Input)
X = iris.data

# Target (Output)
y = iris.target

# Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Create the Decision Tree Model

model = DecisionTreeClassifier(random_state=42)

# Train the model

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Predict on Testing Data

predictions = model.predict(X_test)

print("\nPredicted Labels")

print(predictions)

print("\nActual Labels")

print(y_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy")

print(accuracy)

# Create Confusion Matrix

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix")

print(cm)

# Display Confusion Matrix

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("plots/confusion_matrix.png")

plt.show()

results = open("output/results.txt", "w")

results.write("Iris Classification Results\n")
results.write("-----------------------------\n")
results.write(f"Accuracy : {accuracy:.2f}\n")

results.close()