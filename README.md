# Face Recognition System

A high-performance face recognition system built using Convolutional Neural Networks (CNN) and OpenCV. This project was developed as a mini-project for the Department of Computer Science & Engineering, Vasavi College of Engineering.

## Features
- **Data Collection**: Capture facial data directly from your webcam.
- **CNN Architecture**: Robust deep learning model for high accuracy (92%+).
- **Real-time Recognition**: Instant identification of individuals with confidence scores.
- **Evaluation**: Automatic generation of classification reports and training history plots.

## Project Structure
- `collect_data.py`: Run this first to build your dataset.
- `train.py`: Trains the CNN model on the collected data.
- `recognize.py`: Real-time inference using your webcam.
- `models/`: Stores the trained model, label encoder, and performance graphs.
- `dataset/`: Stores captured face images organized by person.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect Data
Run the data collection script for each person you want the system to recognize.
```bash
python collect_data.py
```
*Enter the person's name when prompted. The system will capture 100 images.*

### 3. Train the Model
Once you have collected data for at least two people, train the model.
```bash
python train.py
```

### 4. Recognize Faces
Start the real-time recognition system.
```bash
python recognize.py
```

## Authors
- **R. Prasanna Kumar**