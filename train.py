import tensorflow as tf
import matplotlib.pyplot as plt
import os
import json

# 1. Set project folders
DATASET_PATH = "datasets/PlantVillage"
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 2. Set image settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# 3. Load and split the dataset
print("Loading plant images...")

train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

validation_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# 4. Save plant disease names
class_names = train_data.class_names

with open("models/class_names.json", "w") as file:
    json.dump(class_names, file)

print("Plant categories:", class_names)

# 5. Improve data loading speed
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(buffer_size=AUTOTUNE)
validation_data = validation_data.prefetch(buffer_size=AUTOTUNE)

# 6. Build the CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# 7. Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Train the model
print("Starting model training...")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)

# 9. Save the trained model
model.save("models/plant_disease_model.keras")

# 10. Plot training accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Plant Disease Detection Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("reports/training_accuracy.png")
plt.close()

print("Training completed successfully!")
print("Model saved in the models folder.")