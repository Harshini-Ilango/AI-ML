import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#Load MNIST Dataset


print("Loading MNIST Dataset...")

mnist = fetch_openml("mnist_784", version=1, as_frame=False)

X = mnist.data
y = mnist.target.astype(int)

print("Dataset Loaded Successfully!")

print("Total Images :", len(X))
print("Image Shape :", X[0].shape)


#Display First Five Images


plt.figure(figsize=(10,3))

for i in range(5):

    plt.subplot(1,5,i+1)

    plt.imshow(X[i].reshape(28,28), cmap="gray")

    plt.title(y[i])

    plt.axis("off")

plt.tight_layout()

plt.savefig("plots/sample_digits.png")

plt.show()

#Split Dataset

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)

print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))

#Train Logistic Regression Model

print("\nTraining Model...")

model = LogisticRegression(
    max_iter=100,
    solver="lbfgs"
)

model.fit(X_train, y_train)

print("Training Completed!")


# Training Accuracy

train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(y_train, train_predictions)

print("\nTraining Accuracy :", train_accuracy)


# Testing Accuracy

test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

print("Testing Accuracy :", test_accuracy)

# Correct and Incorrect Predictions


correct_indices = []
incorrect_indices = []

for i in range(len(y_test)):

    if test_predictions[i] == y_test[i]:
        correct_indices.append(i)

    else:
        incorrect_indices.append(i)

print("\nCorrect Predictions :", len(correct_indices))
print("Incorrect Predictions :", len(incorrect_indices))

# Display Five Correct Predictions


plt.figure(figsize=(12,3))

for i in range(5):

    index = correct_indices[i]

    plt.subplot(1,5,i+1)

    plt.imshow(X_test[index].reshape(28,28), cmap="gray")

    plt.title(f"P:{test_predictions[index]}\nA:{y_test[index]}")

    plt.axis("off")

plt.suptitle("Correct Predictions")

plt.tight_layout()

plt.savefig("plots/correct_predictions.png")

plt.show()


#  Display Five Incorrect Predictions


plt.figure(figsize=(12,3))

for i in range(5):

    index = incorrect_indices[i]

    plt.subplot(1,5,i+1)

    plt.imshow(X_test[index].reshape(28,28), cmap="gray")

    plt.title(f"P:{test_predictions[index]}\nA:{y_test[index]}")

    plt.axis("off")

plt.suptitle("Incorrect Predictions")

plt.tight_layout()

plt.savefig("plots/incorrect_predictions.png")

plt.show()


#  Save Results


with open("output/results.txt","w") as file:

    file.write("MNIST Digit Recognition Results\n")
    file.write("---------------------------------\n")
    file.write(f"Training Accuracy : {train_accuracy:.4f}\n")
    file.write(f"Testing Accuracy : {test_accuracy:.4f}\n")

print("\nResults saved successfully!")

print("\nObservations")

print(f"Training Accuracy : {train_accuracy:.4f}")

print(f"Testing Accuracy : {test_accuracy:.4f}")

if train_accuracy > test_accuracy:
    print("The model performs slightly better on training data than testing data.")

else:
    print("The model performs similarly on training and testing data.")