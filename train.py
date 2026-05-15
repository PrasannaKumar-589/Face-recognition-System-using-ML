import os
import sys

# Fix for TensorFlow DLL issues on some Windows systems
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

print("Initializing libraries...")
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
    from tensorflow.keras.utils import to_categorical
    print(f"TensorFlow {tf.__version__} initialized.")
except Exception as e:
    print(f"Error initializing TensorFlow: {e}")
    sys.exit(1)

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import pickle

def train_model():
    data = []
    labels = []
    dataset_path = "dataset"

    if not os.path.exists(dataset_path):
        print("Dataset directory not found!")
        return

    print("Loading dataset...")
    for person in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person)
        if not os.path.isdir(person_folder): continue
        for image_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, image_name)
            img = cv2.imread(img_path)
            if img is None: continue
            img = cv2.resize(img, (100, 100)) / 255.0
            data.append(img)
            labels.append(person)

    if len(np.unique(labels)) < 2:
        print(f"Only found {len(np.unique(labels))} class(es). Need at least 2 for training.")
        return

    data = np.array(data)
    labels = np.array(labels)

    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    num_classes = len(le.classes_)
    labels_one_hot = to_categorical(labels_encoded)

    if not os.path.exists("models"): os.makedirs("models")
    with open("models/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    X_train, X_test, y_train, y_test = train_test_split(data, labels_one_hot, test_size=0.2, random_state=42)

    # 1. CNN Model
    print("\n[1/3] Training CNN Model...")
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=32, verbose=1)
    cnn_acc = history.history['val_accuracy'][-1]

    # 2. SVM & KNN (Flattened Data)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    y_train_labels = np.argmax(y_train, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)

    print("\n[2/3] Training SVM Model...")
    svm_model = SVC(kernel='linear', probability=True)
    svm_model.fit(X_train_flat, y_train_labels)
    svm_acc = accuracy_score(y_test_labels, svm_model.predict(X_test_flat))

    print("[3/3] Training KNN Model...")
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_flat, y_train_labels)
    knn_acc = accuracy_score(y_test_labels, knn_model.predict(X_test_flat))

    print("\n" + "="*30)
    print("      FINAL COMPARISON")
    print("="*30)
    print(f"CNN Accuracy: {cnn_acc*100:.2f}%")
    print(f"SVM Accuracy: {svm_acc*100:.2f}%")
    print(f"KNN Accuracy: {knn_acc*100:.2f}%")
    print("="*30)

    model.save("models/face_recognition_model.h5")
    print("\nBest Model (CNN) saved to 'models/face_recognition_model.h5'")

    # Save training history plot
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Training Performance')
    plt.legend()
    plt.savefig("models/training_history.png")
    print("Performance graph saved to 'models/training_history.png'")

if __name__ == "__main__":
    train_model()
