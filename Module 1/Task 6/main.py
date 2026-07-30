import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load Dataset
data = pd.read_csv("spam.csv", encoding="latin-1")
print("Dataset Loaded Successfully\n")
print(data.head())

# Keep Required Columns
data = data[["v1", "v2"]]
data.columns = ["Label", "Message"]

print("\nDataset Information")
print(data.info())

print("\nMissing Values")
print(data.isnull().sum())

# Convert Labels
data["Label"] = data["Label"].map({
    "ham": 0,
    "spam": 1
})

# Input and Output
X = data["Message"]
y = data["Label"]

# Convert Text into Numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

print("\nTF-IDF Conversion Completed")
print("Shape :", X.shape)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)
print("\nModel Training Completed")

# Prediction
prediction = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, prediction)
precision = precision_score(y_test, prediction)
recall = recall_score(y_test, prediction)
f1 = f1_score(y_test, prediction)

print("\nAccuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)
print("F1 Score :", f1)

# Confusion Matrix
cm = confusion_matrix(y_test, prediction)
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)
display.plot(cmap="Blues")
plt.title("Spam Detection Confusion Matrix")
plt.savefig("plots/confusion_matrix.png")
plt.show()

# Save Results
with open("output/results.txt", "w") as file:
    file.write("Spam Email Classification\n")
    file.write("-----------------------------\n")
    file.write(f"Accuracy : {accuracy:.4f}\n")
    file.write(f"Precision : {precision:.4f}\n")
    file.write(f"Recall : {recall:.4f}\n")
    file.write(f"F1 Score : {f1:.4f}\n")

print("\nResults Saved Successfully")

# Sample Prediction
sample = [
    "Congratulations! You have won a free iPhone. Click here now."
]
sample_vector = vectorizer.transform(sample)
result = model.predict(sample_vector)

print("\nSample Email Prediction")
if result == 1:
    print("Spam Email")
else:
    print("Not Spam")

print("\nAssignment 6 Completed Successfully")
