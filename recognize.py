import os
import sys

# Fix for TensorFlow DLL issues
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    print(f"TensorFlow {tf.__version__} initialized.")
except Exception as e:
    print(f"Error initializing TensorFlow: {e}")
    sys.exit(1)

import cv2
import numpy as np
import pickle

def recognize_faces():
    model_path = "models/face_recognition_model.h5"
    le_path = "models/label_encoder.pkl"

    if not os.path.exists(model_path) or not os.path.exists(le_path):
        print("Model or Label Encoder not found! Run train.py first.")
        return

    print("Loading models...")
    model = load_model(model_path)
    with open(le_path, "rb") as f:
        le = pickle.load(f)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    print("\nStarting Real-time Recognition...")
    print("Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            try:
                face = frame[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (100, 100)) / 255.0
                face_input = np.expand_dims(face_resized, axis=0)

                preds = model.predict(face_input, verbose=0)
                pred_idx = np.argmax(preds[0])
                confidence = preds[0][pred_idx]
                
                if confidence > 0.8:
                    label = le.classes_[pred_idx]
                    color = (0, 255, 0) # Green
                else:
                    label = "Unknown"
                    color = (0, 0, 255) # Red

                text = f"{label} ({confidence*100:.1f}%)"
                cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            except Exception as e:
                continue

        cv2.imshow("Face Recognition System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces()
