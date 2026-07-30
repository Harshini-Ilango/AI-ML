import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

# Dataset Path
dataset_path = "dataset"
image_size = (128, 128)
batch_size = 32

# Load Dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    image_size=image_size,
    batch_size=batch_size,
    validation_split=0.2,
    subset="training",
    seed=42
)

validation = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    image_size=image_size,
    batch_size=batch_size,
    validation_split=0.2,
    subset="validation",
    seed=42
)

print("\nDataset Loaded Successfully")
print("Classes :", dataset.class_names)

# Normalize Images
normalization = tf.keras.layers.Rescaling(1.0 / 255)
dataset = dataset.map(lambda x, y: (normalization(x), y))
validation = validation.map(lambda x, y: (normalization(x), y))
print("Normalization Completed")

# Data Augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])
print("Data Augmentation Ready")

# CNN Model
model = Sequential()
model.add(augmentation)
model.add(Conv2D(32, (3,3), activation="relu"))
model.add(MaxPooling2D())
model.add(Conv2D(64, (3,3), activation="relu"))
model.add(MaxPooling2D())
model.add(Flatten())
model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(1, activation="sigmoid"))

# Compile Model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
print("\nModel Created Successfully")

# Train Model
history = model.fit(
    dataset,
    validation_data=validation,
    epochs=5
)

# Save Model
model.save("output/defect_model.keras")
print("\nModel Saved")

# Evaluate Model
loss, accuracy = model.evaluate(validation)
print("\nValidation Accuracy :", accuracy)

# Accuracy Graph
plt.figure(figsize=(6,4))
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])
plt.savefig("plots/accuracy.png")
plt.show()

print("\nAssignment 8 Completed Successfully")
