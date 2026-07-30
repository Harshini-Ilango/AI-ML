import time
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score

# Dataset Path
dataset_path = "dataset"
image_size = (224, 224)
batch_size = 32

# Load Dataset
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.20,
    subset="training",
    seed=42,
    image_size=image_size,
    batch_size=batch_size
)

validation_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    validation_split=0.20,
    subset="validation",
    seed=42,
    image_size=image_size,
    batch_size=batch_size
)

print("\nDataset Loaded Successfully")
print("Classes :", train_dataset.class_names)

# Preprocess Images
train_dataset = train_dataset.map(
    lambda x, y: (preprocess_input(x), y)
)
validation_dataset = validation_dataset.map(
    lambda x, y: (preprocess_input(x), y)
)
print("Image Preprocessing Completed")

# Load MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)
base_model.trainable = False
print("Pretrained MobileNet Loaded")

# Build Model
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
output = Dense(1, activation="sigmoid")(x)
model = Model(inputs=base_model.input, outputs=output)

# Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
print("Model Compiled")

# Training
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=5
)

# Save Model
model.save("output/face_mask_model.keras")
print("Model Saved")

# Evaluation
loss, accuracy = model.evaluate(validation_dataset)
print("\nValidation Accuracy :", accuracy)

# Precision and Recall
true_labels = []
predicted_labels = []

for images, labels in validation_dataset:
    predictions = model.predict(images)
    predictions = (predictions > 0.5).astype(int)
    true_labels.extend(labels.numpy())
    predicted_labels.extend(predictions.flatten())

precision = precision_score(true_labels, predicted_labels)
recall = recall_score(true_labels, predicted_labels)

print("\nPrecision :", precision)
print("Recall :", recall)

# Inference Speed
sample_images, sample_labels = next(iter(validation_dataset))
start = time.time()
model.predict(sample_images)
end = time.time()
print("\nInference Time :", end-start, "seconds")

# Accuracy Plot
plt.figure(figsize=(6,4))
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])
plt.savefig("plots/accuracy.png")
plt.show()

print("\nAssignment 9 Completed Successfully")
