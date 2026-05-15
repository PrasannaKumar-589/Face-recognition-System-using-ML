import cv2
import os

def collect_data(person_name):
    # Create directory for the person
    dataset_path = "dataset"
    person_path = os.path.join(dataset_path, person_name)
    if not os.path.exists(person_path):
        os.makedirs(person_path)

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    count = 0
    print(f"Starting data collection for {person_name}. Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            # Crop the face
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (100, 100))
            
            # Save the face image
            file_name = os.path.join(person_path, f"{count}.jpg")
            cv2.imwrite(file_name, face)

            # Draw rectangle around face for visualization
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Captured: {count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        cv2.imshow("Collecting Face Data", frame)

        # Stop after 100 images or 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 100:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Successfully collected {count} images for {person_name}.")

if __name__ == "__main__":
    name = input("Enter the name of the person: ")
    collect_data(name)
