import sys
import cv2
import tensorflow as tf
import numpy as np
import sklearn
import matplotlib

def test_environment():
    print("--- Environment Check ---")
    print(f"Python version: {sys.version}")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"Scikit-learn version: {sklearn.__version__}")
    print(f"Matplotlib version: {matplotlib.__version__}")
    
    print("\n--- Webcam Check ---")
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("Webcam: Accessible")
        cap.release()
    else:
        print("Webcam: NOT ACCESSIBLE")
    
    print("\nEnvironment setup is complete!")

if __name__ == "__main__":
    test_environment()
