"""
Q3: Face Detection and Feature Localization System

🎯 What this program does:
This script detects human faces in images or webcam video and precisely locates
key facial features (landmarks). It's like teaching a computer to "see" faces
the same way humans do.

👁️ Key features detected:
- Left eye center (pupil location)
- Right eye center (pupil location)  
- Nose tip (end of the nose)

🧠 Technology used:
- Google's MediaPipe Face Mesh: Advanced AI model trained on millions of faces
- OpenCV: Computer vision library for image processing
- Real-time processing: Works on live webcam or static images

✨ Program features:
✅ Clear visual labels for each detected feature
✅ Real-time FPS (frames per second) display for webcam
✅ Face counter (shows how many faces are detected)
✅ Saves annotated images with detected landmarks
✅ Beginner-friendly with clear visual feedback

🎮 How to use:
1. Run the script
2. Choose between image analysis or webcam mode
3. For images: provide the image path
4. For webcam: press 'q' to quit

Author: Computer Vision Assignment
Date: 2024
"""

# Import necessary libraries
import cv2          # OpenCV - for image processing and computer vision
import mediapipe as mp  # Google's MediaPipe - for face detection and landmarks
import os           # Operating system interface - for file operations
import time         # Time utilities - for FPS calculation

# Configuration: Auto-detect project root and create output directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Current script folder
RESULT_DIR = os.path.join(BASE_DIR, "..", "result", "Q3")  # ../result/Q3
os.makedirs(RESULT_DIR, exist_ok=True)  # Create directory if it doesn't exist
print(f"📁 Results will be saved to: {RESULT_DIR}")

# MediaPipe Face Mesh Landmark Indexes
# MediaPipe detects 468 facial landmarks (points) on each face
# We only need 3 specific points for this assignment:
LEFT_EYE_IDX = 468    # Index for left eye center (left iris center)
RIGHT_EYE_IDX = 473   # Index for right eye center (right iris center)  
NOSE_TIP_IDX = 1      # Index for nose tip (the end point of the nose)

print("🧠 MediaPipe Face Mesh initialized with landmark indexes:")
print(f"   👁️ Left Eye: Index {LEFT_EYE_IDX}")
print(f"   👁️ Right Eye: Index {RIGHT_EYE_IDX}")
print(f"   👃 Nose Tip: Index {NOSE_TIP_IDX}")


def get_landmarks(img, face_landmarks):
    """
    🎯 Convert MediaPipe's normalized coordinates to actual pixel positions.
    """
    h, w, _ = img.shape
    
    def to_px(idx):
        pt = face_landmarks.landmark[idx]
        return int(pt.x * w), int(pt.y * h)

    landmarks = {
        "left_eye": to_px(LEFT_EYE_IDX),
        "right_eye": to_px(RIGHT_EYE_IDX),
        "nose_tip": to_px(NOSE_TIP_IDX),
    }
    
    return landmarks


def draw_landmarks(img, lm):
    """
    🎨 Draw visual annotations on the image to show detected facial features.
    """
    # Left Eye
    cv2.circle(img, lm["left_eye"], 8, (0, 255, 0), -1)
    cv2.putText(img, "Left Eye", (lm["left_eye"][0] - 70, lm["left_eye"][1] - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Right Eye
    cv2.circle(img, lm["right_eye"], 8, (0, 255, 0), -1)
    cv2.putText(img, "Right Eye", (lm["right_eye"][0] + 20, lm["right_eye"][1] - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Nose Tip
    cv2.circle(img, lm["nose_tip"], 8, (0, 0, 255), -1)
    cv2.putText(img, "Nose", (lm["nose_tip"][0] - 30, lm["nose_tip"][1] + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Connecting Lines (triangle)
    cv2.line(img, lm["left_eye"], lm["right_eye"], (255, 255, 0), 2)
    cv2.line(img, lm["left_eye"], lm["nose_tip"], (255, 255, 0), 2)
    cv2.line(img, lm["right_eye"], lm["nose_tip"], (255, 255, 0), 2)
    
    print("   🎨 Drew landmarks: 2 eyes (green) + nose (red) + connecting lines (yellow)")


def process_image(image_path):
    """
    📸 Process a single image to detect faces and extract key landmarks.
    """
    print(f"\n📸 Processing image: {os.path.basename(image_path)}")
    
    img = cv2.imread(image_path)
    if img is None:
        print("❌ ERROR: Could not read image. Please check the file path.")
        return
    print(f"   ✅ Image loaded successfully: {img.shape[1]}x{img.shape[0]} pixels")

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as face_mesh:
        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        print("   ℹ️ No faces detected in this image.")
        return

    print(f"   🎉 Found {len(results.multi_face_landmarks)} face(s) in the image!")

    face_landmarks = results.multi_face_landmarks[0]
    landmarks = get_landmarks(img, face_landmarks)
    print("   🎯 Extracting key landmarks...")
    draw_landmarks(img, landmarks)

    # Save annotated image
    base_name = os.path.basename(image_path)
    name_without_ext = os.path.splitext(base_name)[0]
    out_path = os.path.join(RESULT_DIR, name_without_ext + "_annotated.jpg")
    if cv2.imwrite(out_path, img):
        print(f"   💾 Annotated image saved: {out_path}")
    else:
        print("   ❌ Failed to save annotated image")

    # Display results
    cv2.imshow("Face Landmark Detection - Press any key to close", img)
    print(f"\n📊 Landmark Coordinates for {base_name}:")
    print(f"   👁️ Left Eye Center:  {landmarks['left_eye']}")
    print(f"   👁️ Right Eye Center: {landmarks['right_eye']}")
    print(f"   👃 Nose Tip:         {landmarks['nose_tip']}")
    print(f"   📈 Total Faces Found: {len(results.multi_face_landmarks)}")
    
    print("\n💡 Press any key to close the image window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_webcam():
    """
    📹 Real-time face detection using webcam with live performance metrics.
    """
    print("\n📹 Starting webcam face detection...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam")
        return

    print("   ✅ Webcam connected successfully")
    mp_face_mesh = mp.solutions.face_mesh
    prev_time = 0

    with mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=5) as face_mesh:
        print("   🎬 Starting real-time detection... Press 'q' to quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("   ⚠️ Failed to capture frame from webcam")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            display = frame.copy()
            face_count = 0

            if results.multi_face_landmarks:
                face_count = len(results.multi_face_landmarks)
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = get_landmarks(frame, face_landmarks)
                    draw_landmarks(display, landmarks)

            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time

            # Add metrics
            cv2.putText(display, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(display, f"Faces: {face_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(display, "Press 'q' to quit", (10, display.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Real-time Face Detection - Press 'q' to quit", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("   👋 User pressed 'q' - stopping webcam...")
                break

    cap.release()
    cv2.destroyAllWindows()
    print("   ✅ Webcam session ended successfully")


# MAIN PROGRAM EXECUTION
if __name__ == "__main__":
    print("=" * 60)
    print("👁️ FACE DETECTION AND LANDMARK LOCALIZATION SYSTEM")
    print("=" * 60)
    print("🎯 This program detects faces and locates key features:")
    print("   • Left eye center")
    print("   • Right eye center") 
    print("   • Nose tip")
    print("\n🧠 Powered by Google's MediaPipe AI technology")
    print("📁 Results are automatically saved to:", RESULT_DIR)
    
    print("\n" + "=" * 60)
    print("📋 CHOOSE INPUT MODE:")
    print("=" * 60)
    print("1. 📸 Image Mode - Analyze a single image file")
    print("2. 📹 Webcam Mode - Real-time face detection\n")
    
    while True:
        choice = input("👆 Enter your choice (1 or 2): ").strip()
        
        if choice == "1":
            print("\n📸 IMAGE MODE SELECTED")
            while True:
                path = input("📁 Enter the full path to your image file: ").strip().strip('"').strip("'")
                if os.path.exists(path):
                    print(f"   ✅ File found: {os.path.basename(path)}")
                    break
                else:
                    print(f"   ❌ File not found: {path}")
                    retry = input("   🔄 Try again? (y/n): ").strip().lower()
                    if retry != 'y':
                        print("   👋 Exiting image mode...")
                        exit()
            process_image(path)
            break
            
        elif choice == "2":
            print("\n📹 WEBCAM MODE SELECTED")
            confirm = input("🚀 Start webcam now? (y/n): ").strip().lower()
            if confirm == 'y':
                process_webcam()
            else:
                print("   👋 Webcam mode cancelled")
            break
            
        else:
            print("❌ Invalid choice. Please enter 1 or 2.\n")
    
    print("\n" + "=" * 60)
    print("🎉 FACE DETECTION SESSION COMPLETE!")
    print("=" * 60)
