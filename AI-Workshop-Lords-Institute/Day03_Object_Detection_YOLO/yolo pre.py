import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("best.pt")  # or "yolo11n-seg.pt" if you want segmentation

# Open the webcam (0 = default camera, 1 = external camera if you have one)
cap = cv2.VideoCapture(0)

# Loop through the webcam frames
while cap.isOpened():
    success, frame = cap.read()

    if success:
        # Run YOLO inference on the frame
        results = model(frame)

        # Visualize the results on the frame
        annotated_frame = results[0].plot()

        # Display the annotated frame
        cv2.imshow("YOLO Webcam Inference", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        print("⚠️ Cannot read from webcam.")
        break

# Release webcam and close window
cap.release()
cv2.destroyAllWindows()
