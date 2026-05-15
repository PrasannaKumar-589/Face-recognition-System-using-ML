import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
import pickle

def train_minimal():
    dataset_path = "dataset"
    data = []
    labels = []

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
        print("\n[ERROR] You only have data for one person.")
        print("Face Recognition requires at least TWO people to distinguish between.")
        print("Please run 'python collect_data.py' for another person (e.g. S. Raghunadh Reddy).")
        return

    data = np.array(data)
    le = LabelEncoder()
    labels_encoded = to_categorical(le.fit_transform(labels))
    
    if not os.path.exists("models"): os.makedirs("models")
    with open("models/label_encoder.pkl", "wb") as f: pickle.dump(le, f)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(len(le.classes_), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("Training...")
    model.fit(data, labels_encoded, epochs=5, batch_size=32)
    model.save("models/face_recognition_model.h5")
    print("Model saved!")

if __name__ == "__main__":
    train_minimal()
