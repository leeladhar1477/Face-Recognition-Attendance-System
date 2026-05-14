import cv2
import face_recognition
import os
import numpy as np
import csv
import time
from datetime import datetime

# -----------------------------------
# Load known faces
# -----------------------------------

known_face_encodings = []
known_face_names = []

known_faces_folder = "known_faces"
unknown_faces_folder = "Unknown_faces"

os.makedirs(unknown_faces_folder, exist_ok=True)

for filename in os.listdir(known_faces_folder):

    if filename.endswith(".jpg") or filename.endswith(".jpeg") or filename.endswith(".png"):

        image_path = os.path.join(known_faces_folder, filename)

        image = face_recognition.load_image_file(image_path)

        face_encodings = face_recognition.face_encodings(image)

        if len(face_encodings) > 0:

            known_face_encodings.append(face_encodings[0])

            # Remove file extension
            name = os.path.splitext(filename)[0]

            known_face_names.append(name)

# -----------------------------------
# Attendance File Setup
# -----------------------------------

attendance_file = "attendance.csv"

# Create attendance file if not exists
if not os.path.exists(attendance_file):

    with open(attendance_file, mode="w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Name", "Date", "Time"])

# Store already marked attendance
marked_attendance = set()

# Timer for unknown screenshots
last_unknown_capture = 0

# -----------------------------------
# Open Webcam
# -----------------------------------

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# -----------------------------------
# Webcam Loop
# -----------------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Failed to access webcam")
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(
        frame,
        (0, 0),
        fx=0.25,
        fy=0.25
    )

    # Convert BGR to RGB
    rgb_small_frame = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect face locations
    face_locations = face_recognition.face_locations(
        rgb_small_frame
    )

    # Encode detected faces
    face_encodings = face_recognition.face_encodings(
        rgb_small_frame,
        face_locations
    )

    # Process faces
    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        matches = face_recognition.compare_faces(
            known_face_encodings,
            face_encoding
        )

        name = "Unknown"

        face_distances = face_recognition.face_distance(
            known_face_encodings,
            face_encoding
        )

        if len(face_distances) > 0:

            best_match_index = np.argmin(face_distances)

            if matches[best_match_index]:
                name = known_face_names[best_match_index]

        # -----------------------------------
        # Mark Attendance
        # -----------------------------------

        if name != "Unknown" and name not in marked_attendance:

            now = datetime.now()

            current_date = now.strftime("%Y-%m-%d")

            current_time = now.strftime("%I:%M %p")

            with open(
                attendance_file,
                mode="a",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    name,
                    current_date,
                    current_time
                ])

            marked_attendance.add(name)

            print(f"Attendance marked for {name}")

        # -----------------------------------
        # Save Unknown Face Screenshot
        # -----------------------------------

        if name == "Unknown":

            current_time_seconds = time.time()

            # Save only once every 5 seconds
            if current_time_seconds - last_unknown_capture > 5:

                timestamp = datetime.now().strftime(
                    "%Y-%m-%d_%H-%M-%S"
                )

                unknown_image_name = (
                    f"unknown_{timestamp}.jpg"
                )

                unknown_image_path = os.path.join(
                    unknown_faces_folder,
                    unknown_image_name
                )

                cv2.imwrite(
                    unknown_image_path,
                    frame
                )

                print(
                    f"Unknown person detected: "
                    f"{unknown_image_name}"
                )

                last_unknown_capture = current_time_seconds

        # Scale face coordinates back
        top, right, bottom, left = face_location

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw rectangle
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Display name
        cv2.putText(
            frame,
            name,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Show webcam
    cv2.imshow(
        "Face Recognition Attendance System",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------------
# Cleanup
# -----------------------------------

camera.release()
cv2.destroyAllWindows()