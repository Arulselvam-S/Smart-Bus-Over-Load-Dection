import cv2
import numpy as np
from ultralytics import YOLO
import serial
import time

# Initialize Serial Communication (Replace COM3 with your port)
ser = serial.Serial('COM3', 9600)  
time.sleep(2)

# Set Passenger Limit
PASSENGER_LIMIT = 2

# Load YOLOv8 Model
model = YOLO("yolov8n.pt")

# Open Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
line_x = frame_width // 2

tracked_objects = {}
next_object_id = 1
inside_count = 0

# Function to send data to the serial port
def send_data(count):
    try:
        ser.write(str(count).encode())  # Send count as a string
        print(f"Passenger Count Sent: {count}")
        time.sleep(1)  # Small delay to ensure serial communication works
    except Exception as e:
        print(f"Error sending data: {e}")

# Process the frame to detect and track objects
def process_frame(results, frame, tracked_objects, next_object_id, inside_count):
    current_frame_objects = {}

    if len(results[0].boxes.data) == 0:
        return tracked_objects, next_object_id, inside_count

    for detection in results[0].boxes.data:
        class_id = int(detection[5])  # Class ID (0 = person)
        confidence = float(detection[4])  # Confidence score

        if class_id == 0 and confidence > 0.4:  # Detect only people (class_id = 0)
            x1, y1, x2, y2 = map(int, detection[:4])  # Bounding box coordinates
            person_center_x = (x1 + x2) // 2  # Horizontal center of the bounding box

            assigned_id = None
            for object_id, (prev_x, prev_door) in tracked_objects.items():
                if abs(person_center_x - prev_x) < 50:  # Matching object from previous frame
                    assigned_id = object_id
                    break

            if assigned_id is None:
                assigned_id = next_object_id
                next_object_id += 1

            current_frame_objects[assigned_id] = (person_center_x, 1)  # Track object with ID and position

            # Entry/exit logic
            if assigned_id in tracked_objects:
                prev_x, prev_door = tracked_objects[assigned_id]
                if prev_door == 1:  # We are tracking a person at this door (camera)
                    if prev_x < line_x and person_center_x >= line_x:  # Entered the area
                        inside_count += 1
                        print(f"Person {assigned_id} ENTERED.")
                    elif prev_x > line_x and person_center_x <= line_x:  # Exited the area
                        inside_count -= 1
                        inside_count = max(inside_count, 0)
                        print(f"Person {assigned_id} EXITED.")

            # Draw bounding box and ID on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {assigned_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    tracked_objects.update(current_frame_objects)

    # Send the current inside count to the serial port
    send_data(inside_count)

    return tracked_objects, next_object_id, inside_count

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image.")
        break

    # Run YOLO object detection on the current frame
    results = model(frame)

    # Process the frame to track people and count inside
    tracked_objects, next_object_id, inside_count = process_frame(results, frame, tracked_objects, next_object_id, inside_count)

    # Draw Central Line to indicate entry/exit point
    cv2.line(frame, (line_x, 0), (line_x, frame_height), (0, 0, 255), 2)

    # Display the current passenger count and the limit
    cv2.putText(frame, f"Inside: {inside_count}/{PASSENGER_LIMIT}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Check for overload condition
    if inside_count > PASSENGER_LIMIT:
        cv2.putText(frame, "Overload Detected", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        print("🚨 Overload Detected!")

    # Show the live camera feed
    cv2.imshow("People Counter - Live Camera", frame)

    # Exit the loop if the 'x' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
