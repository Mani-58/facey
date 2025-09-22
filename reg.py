import cv2
import face_recognition
import sqlite3
import numpy as np
from collections import Counter
import time

# ------------------ Database Setup ------------------
conn = sqlite3.connect("faces.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    embedding BLOB,
    quality_score REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

# ------------------ Image Processing Functions ------------------
def enhance_image(image):
    """Apply lighting normalization and enhancement"""
    # Convert to LAB color space for better lighting correction
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    
    # Merge channels and convert back to RGB
    enhanced_lab = cv2.merge([l_channel, a_channel, b_channel])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    
    # Additional gamma correction for better visibility
    gamma = 1.2
    enhanced_rgb = np.power(enhanced_rgb / 255.0, 1/gamma) * 255.0
    enhanced_rgb = np.uint8(np.clip(enhanced_rgb, 0, 255))
    
    return enhanced_rgb

def calculate_face_quality(face_image, face_landmarks):
    """Calculate quality score based on various factors"""
    quality_score = 0.0
    
    # 1. Face size (larger faces generally better)
    face_area = face_image.shape[0] * face_image.shape[1]
    size_score = min(face_area / (150 * 150), 1.0) * 30  # Max 30 points
    
    # 2. Blur detection using Laplacian variance
    gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(blur_score / 1000, 1.0) * 25  # Max 25 points
    
    # 3. Lighting uniformity
    mean_brightness = np.mean(gray)
    brightness_score = 1.0 - abs(mean_brightness - 127) / 127  # Prefer balanced lighting
    brightness_score *= 20  # Max 20 points
    
    # 4. Face frontality (using eye distance ratio)
    if face_landmarks:
        left_eye = face_landmarks[0]['left_eye']
        right_eye = face_landmarks[0]['right_eye']
        
        left_eye_center = np.mean(left_eye, axis=0)
        right_eye_center = np.mean(right_eye, axis=0)
        
        # Calculate eye distance and vertical alignment
        eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
        vertical_diff = abs(left_eye_center[1] - right_eye_center[1])
        
        frontality_score = max(0, 1.0 - (vertical_diff / eye_distance)) * 25  # Max 25 points
    else:
        frontality_score = 10  # Default if no landmarks
    
    quality_score = size_score + blur_score + brightness_score + frontality_score
    return min(quality_score, 100.0)  # Cap at 100

def extract_high_quality_face(image, face_location):
    """Extract and resize face region to optimal size"""
    top, right, bottom, left = face_location
    
    # Add padding around face (20% on each side)
    height, width = image.shape[:2]
    face_height = bottom - top
    face_width = right - left
    
    padding_h = int(face_height * 0.2)
    padding_w = int(face_width * 0.2)
    
    # Calculate padded coordinates
    top = max(0, top - padding_h)
    bottom = min(height, bottom + padding_h)
    left = max(0, left - padding_w)
    right = min(width, right + padding_w)
    
    # Extract face region
    face_image = image[top:bottom, left:right]
    
    # Resize to optimal size for face recognition (160x160)
    if face_image.size > 0:
        face_image = cv2.resize(face_image, (160, 160), interpolation=cv2.INTER_CUBIC)
    
    return face_image

def normalize_encoding(encoding):
    """Normalize face encoding for better comparison"""
    norm = np.linalg.norm(encoding)
    if norm == 0:
        return encoding
    return encoding / norm

# ------------------ Save Multiple Embeddings ------------------
def save_embeddings(name, encodings, quality_scores):
    """Save multiple embeddings for the same person"""
    for encoding, quality in zip(encodings, quality_scores):
        normalized_encoding = normalize_encoding(encoding)
        emb_bytes = normalized_encoding.tobytes()
        cursor.execute("INSERT INTO users (name, embedding, quality_score) VALUES (?, ?, ?)", 
                      (name, emb_bytes, quality))
    conn.commit()

# ------------------ Registration Process ------------------
def register_person(name, required_samples=8, quality_threshold=60.0):
    """Register a person with multiple high-quality samples"""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Higher resolution
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    collected_encodings = []
    collected_qualities = []
    frame_count = 0
    last_capture_time = 0
    
    print(f"[INFO] Registering {name}. Need {required_samples} high-quality samples.")
    print("[INFO] Move your head slightly between captures for better coverage")
    print("[INFO] Press 's' to capture when face is green, 'q' to quit")
    
    while len(collected_encodings) < required_samples:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Process every 3rd frame for better performance
        if frame_count % 3 != 0:
            continue
        
        # Convert BGR -> RGB for face_recognition
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Enhance image quality
        enhanced_rgb = enhance_image(rgb)
        
        # Detect faces with higher accuracy model
        boxes = face_recognition.face_locations(enhanced_rgb, model="hog", number_of_times_to_upsample=1)
        
        if len(boxes) == 1:  # Only proceed if exactly one face detected
            face_landmarks = face_recognition.face_landmarks(enhanced_rgb, boxes)
            
            # Extract high-quality face region
            face_image = extract_high_quality_face(enhanced_rgb, boxes[0])
            
            if face_image.size > 0:
                # Calculate quality score
                quality_score = calculate_face_quality(face_image, face_landmarks)
                
                # Generate encoding from high-quality face
                face_encodings = face_recognition.face_encodings(enhanced_rgb, boxes, num_jitters=10)
                
                if face_encodings:
                    encoding = face_encodings[0]
                    
                    # Color code the rectangle based on quality
                    top, right, bottom, left = boxes[0]
                    if quality_score >= quality_threshold:
                        color = (0, 255, 0)  # Green for good quality
                        status = f"Quality: {quality_score:.1f} - GOOD"
                    else:
                        color = (0, 255, 255)  # Yellow for low quality
                        status = f"Quality: {quality_score:.1f} - LOW"
                    
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(frame, status, (left, top - 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Show progress
                    progress = f"Samples: {len(collected_encodings)}/{required_samples}"
                    cv2.putText(frame, progress, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Manual capture with quality check
                    key = cv2.waitKey(1) & 0xFF
                    current_time = time.time()
                    
                    if (key == ord("s") and quality_score >= quality_threshold and 
                        current_time - last_capture_time > 1.0):  # Prevent rapid captures
                        
                        # Check if this encoding is sufficiently different from existing ones
                        is_unique = True
                        for existing_encoding in collected_encodings:
                            similarity = np.dot(normalize_encoding(encoding), existing_encoding)
                            if similarity > 0.95:  # Too similar to existing encoding
                                is_unique = False
                                print("[INFO] Sample too similar to existing one, try a different angle")
                                break
                        
                        if is_unique:
                            collected_encodings.append(normalize_encoding(encoding))
                            collected_qualities.append(quality_score)
                            last_capture_time = current_time
                            print(f"[INFO] Captured sample {len(collected_encodings)}/{required_samples} "
                                  f"(Quality: {quality_score:.1f})")
                        
                    elif key == ord("q"):
                        break
        else:
            # No face or multiple faces detected
            cv2.putText(frame, "Position yourself so only your face is visible", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Registration", frame)
    
    cap.release()
    cv2.destroyAllWindows()
    
    if len(collected_encodings) >= required_samples:
        save_embeddings(name, collected_encodings, collected_qualities)
        avg_quality = np.mean(collected_qualities)
        print(f"[SUCCESS] Registered {name} with {len(collected_encodings)} samples "
              f"(Avg quality: {avg_quality:.1f})")
        return True
    else:
        print(f"[FAILED] Could not collect enough high-quality samples for {name}")
        return False

# ------------------ Main Registration Loop ------------------
if __name__ == "__main__":
    try:
        while True:
            name = input("\nEnter name to register (or 'quit' to exit): ").strip()
            if name.lower() == 'quit':
                break
            if name:
                register_person(name)
            else:
                print("Please enter a valid name")
    except KeyboardInterrupt:
        print("\n[INFO] Registration interrupted")
    finally:
        conn.close()
        print("[INFO] Database connection closed")