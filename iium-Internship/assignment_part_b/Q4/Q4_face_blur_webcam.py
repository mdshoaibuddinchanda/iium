"""
Advanced Face Blurring (OpenCV DNN + MediaPipe FaceMesh)
--------------------------------------------------------
Features:
- Detects faces using OpenCV DNN (faster & accurate than Haar).
- Uses MediaPipe FaceMesh for precise facial landmarks.
- Blurs only the face area (polygon mask) for privacy.
- Works for Webcam or Video input.
- Live FPS display.
- Option to save processed video anytime during runtime.
"""

import cv2
import numpy as np
import mediapipe as mp
import os
import time

# ------------------ Configuration ------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(script_dir, '..', 'result', 'Q4')
os.makedirs(RESULT_DIR, exist_ok=True)

# ------------------ DNN Model Paths ------------------
modelFile = os.path.join(script_dir, "res10_300x300_ssd_iter_140000.caffemodel")
weightsFile = os.path.join(script_dir, "deploy.prototxt")

# Check if files exist
if not os.path.exists(modelFile):
    print(f"[ERROR] Model file not found: {modelFile}")
    exit()
if not os.path.exists(weightsFile):
    print(f"[ERROR] Weights file not found: {weightsFile}")
    exit()

# Load DNN model
face_net = cv2.dnn.readNetFromCaffe(weightsFile, modelFile)

# ------------------ MediaPipe FaceMesh ------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ------------------ Input Choice ------------------
choice = input("Use Webcam or Video? (w/v): ").strip().lower()
save_video = False
if choice == "w":
    cap = cv2.VideoCapture(0)
    default_fps = 30
elif choice == "v":
    video_path = input("Enter full path of video: ").strip()
    if not os.path.exists(video_path):
        print("[ERROR] Video not found!")
        exit()
    cap = cv2.VideoCapture(video_path)
    default_fps = cap.get(cv2.CAP_PROP_FPS) or 30
else:
    print("[ERROR] Invalid choice!")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
output_path = os.path.join(RESULT_DIR, f"blurred_output_{int(time.time())}.mp4")
out = None  # Initialize later when saving starts

print("\n[INFO] Processing... Press ESC to quit, 's' to start/stop saving video.\n")

prev_time = 0

# ------------------ Processing Loop ------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    H, W = frame.shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)

    # 1. Face Detection using DNN
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], False, False)
    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([W, H, W, H])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # MediaPipe FaceMesh for precise landmarks
            rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            results_mesh = face_mesh.process(rgb_face)

            if results_mesh.multi_face_landmarks:
                for landmarks in results_mesh.multi_face_landmarks:
                    points = []
                    for lm in landmarks.landmark:
                        px = int(lm.x * (x2 - x1)) + x1
                        py = int(lm.y * (y2 - y1)) + y1
                        points.append([px, py])
                    points = np.array(points, dtype=np.int32)
                    hull = cv2.convexHull(points)
                    cv2.fillConvexPoly(mask, hull, 255)

    # 2. Apply Gaussian blur only on face mask
    if mask.sum() > 0:
        blurred = cv2.GaussianBlur(frame, (99, 99), 30)
        face_only = cv2.bitwise_and(blurred, blurred, mask=mask)
        background = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        output = cv2.add(background, face_only)
    else:
        output = frame

    # 3. FPS display
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time
    cv2.putText(output, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(output, "Press 'ESC' to quit, 's' to save video", (10, H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Face Blurring", output)

    # 4. Key press handling
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord("s"):  # Toggle video saving
        if out is None:
            out = cv2.VideoWriter(output_path, fourcc, default_fps, (W, H))
            save_video = True
            print(f"[INFO] Saving video to: {output_path}")
        else:
            save_video = not save_video
            print(f"[INFO] Video saving {'resumed' if save_video else 'paused'}")

    # Write frame if saving
    if save_video and out is not None:
        out.write(output)

# ------------------ Cleanup ------------------
cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
print(f"\n[INFO] Done! Processed video saved at: {output_path if out else 'Not saved'}")
