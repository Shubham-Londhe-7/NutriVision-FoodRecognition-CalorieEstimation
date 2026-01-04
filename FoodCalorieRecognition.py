#############################################################################################################
# Required Python Packages
#############################################################################################################
import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings("ignore")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


#############################################################################################################
# File Paths
#############################################################################################################
DATASET_PATH = "food-101"
MODEL_PATH = "food_calorie_mobilenet.keras"
IMAGE_DIR = "generated_images"


#############################################################################################################
# Constants
#############################################################################################################
IMG_SIZE = 224   # REQUIRED for MobileNetV2

# Approximate calories per serving (extendable)
CALORIE_ESTIMATES = {
    "apple_pie": 296,
    "baby_back_ribs": 500,
    "baklava": 430,
    "beef_carpaccio": 250,
    "beef_tartare": 237,
    "lobster_bisque": 300,
    "falafel": 333
}


#############################################################################################################
# Create image directory
#############################################################################################################
def create_image_directory():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"\nImage directory created : {IMAGE_DIR}")
    else:
        print(f"\nImage directory already exists : {IMAGE_DIR}")


#############################################################################################################
# Save plot
#############################################################################################################
def save_plot(filename):
    plt.savefig(os.path.join(IMAGE_DIR, filename), dpi=300, bbox_inches="tight")
    print(f"Plot saved : {filename}")


#############################################################################################################
# Load Food-101 dataset
#############################################################################################################
def load_dataset(dataset_path):
    images, labels = [], []
    print("\nLoading dataset...")

    image_folder = os.path.join(dataset_path, "images")
    if not os.path.exists(image_folder):
        raise FileNotFoundError("food-101/images folder not found")

    for class_name in os.listdir(image_folder):
        class_path = os.path.join(image_folder, class_name)
        if not os.path.isdir(class_path):
            continue

        files = os.listdir(class_path)[:100]  # limit per class for speed

        for file in files:
            img_path = os.path.join(class_path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(class_name)

    if len(images) == 0:
        raise ValueError("No images loaded. Check dataset path.")

    images = np.array(images, dtype="float32")
    images = preprocess_input(images)   # MobileNet preprocessing
    labels = np.array(labels)

    print(f"Total images loaded: {len(images)}")
    return images, labels


#############################################################################################################
# Encode labels
#############################################################################################################
def encode_labels(labels):
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    onehot = to_categorical(encoded)
    return onehot, encoder


#############################################################################################################
# Build MobileNetV2 model
#############################################################################################################
def build_model(num_classes):
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False  # freeze pretrained layers

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


#############################################################################################################
# Plot training accuracy
#############################################################################################################
def plot_accuracy(history):
    plt.figure(figsize=(8,6))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    save_plot("training_accuracy.png")
    plt.show()


#############################################################################################################
# Safe prediction + calorie estimation
#############################################################################################################
def predict_and_calories(model, encoder, image_path):
    if image_path.strip() == "":
        print("No image path provided.")
        return

    if not os.path.exists(image_path):
        print("Invalid image path.")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("Unable to read image.")
        return

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    pred = model.predict(img, verbose=0)
    class_id = np.argmax(pred)
    class_name = encoder.inverse_transform([class_id])[0]

    calories = CALORIE_ESTIMATES.get(class_name, "Unknown")

    print("\nPrediction Result")
    print("-----------------")
    print(f"Food Item         : {class_name}")
    print(f"Estimated Calories: {calories}")


#############################################################################################################
# Main
#############################################################################################################
def main():
    border = "-" * 120
    print(border)
    print(" " * 30 + "FOOD ITEM RECOGNITION & CALORIE ESTIMATION (MobileNetV2)")
    print(border)

    create_image_directory()

    X, y = load_dataset(DATASET_PATH)
    y_onehot, encoder = encode_labels(y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_onehot, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    model = build_model(num_classes=y_onehot.shape[1])

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=32,
        verbose=1
    )

    plot_accuracy(history)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {acc * 100:.2f}%")

    model.save(MODEL_PATH)
    joblib.dump(encoder, "food_label_encoder.joblib")
    print(f"Model saved: {MODEL_PATH}")

    while True:
        image_path = input("\nEnter image path to predict (or type 'exit'): ")
        if image_path.lower() == "exit":
            break
        predict_and_calories(model, encoder, image_path)

    print(border)
    print(" " * 45 + "PROGRAM TERMINATED")
    print(border)


#############################################################################################################
# Application Starter
#############################################################################################################
if __name__ == "__main__":
    main()
