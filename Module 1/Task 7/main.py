import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

# Dataset Path
dataset_path = "dataset"
image_size = (128, 128)
images = []
labels = []
file_names = []

# Read Images
classes = {
    "cats": 0,
    "dogs": 1
}

for folder in classes:
    folder_path = os.path.join(dataset_path, folder)
    for file in os.listdir(folder_path):
        image_path = os.path.join(folder_path, file)
        try:
            image = Image.open(image_path)
            image = image.resize(image_size)
            image = np.array(image)
            image = image / 255.0
            images.append(image)
            labels.append(classes[folder])
            file_names.append(file)
        except:
            print("Cannot read :", file)

print("\nImages Loaded Successfully")
print("Total Images :", len(images))

# Convert to NumPy Array
X = np.array(images)
y = np.array(labels)

print("Image Shape :", X.shape)

# Train Validation Split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
print("\nTraining Images :", len(X_train))
print("Validation Images :", len(X_val))

# Metadata CSV
metadata = pd.DataFrame()
metadata["File Name"] = file_names
metadata["Label"] = labels
metadata.to_csv("output/metadata.csv", index=False)
print("\nMetadata Saved")

# Save Arrays
np.save("output/X_train.npy", X_train)
np.save("output/X_validation.npy", X_val)
np.save("output/y_train.npy", y_train)
np.save("output/y_validation.npy", y_val)
print("Processed Arrays Saved")

# Show Sample Image
plt.imshow(X_train[0])
plt.title("Sample Image")
plt.axis("off")
plt.savefig("plots/sample_image.png")
plt.show()

# Display Information
print("\nPipeline Completed Successfully")
print("Image Size :", image_size)
print("Pixel Values Normalized (0 to 1)")
print("Dataset Split : 80% Train | 20% Validation")
