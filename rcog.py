import cv2
import face_recognition
import sqlite3
import numpy as np
from collections import defaultdict, deque
import time

# ------------------ Load Database ------------------
conn = sqlite3.connect("faces.db")
cursor = conn.cursor()

cursor.execute("SELECT name, embedding, quality_score FROM users")
rows = cursor.fetchall()

# Group embeddings by name and sort by quality
user_embeddings = defaultdict(list)
for name, emb_bytes, quality_score in rows:
    embedding = np.frombuffer(emb_bytes, dtype=np.float64)
    user_embeddings[name].append((embedding, quality_score))

# Sort embeddings by quality and keep top ones
known_names = []
known_encodings = []
known_qualities = []

for name, embeddings_qualities in user_embeddings.items():
    # Sort by quality (descending) and take top 5 embeddings per person
    embeddings_qualities.sort(key=lambda x: x[1], reverse=True)
    top_embeddings = embeddings_qualities[:5]
    
    for embedding, quality in top_embeddings:
        known_names.append(name)
        known_encodings.append(embedding)
        known_qualities.append(quality)

print(f"[INFO] Loaded {len(set(known_names))} people with {len(known_encodings)} total embeddings")

# ------------------ Enhanced Recognition Functions ------------------
def enhance_image(image):
    """Apply lighting normalization and enhancement"""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    
    enhanced_lab = cv2.merge([l_channel, a_channel, b_channel])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    
    gamma = 1.2
    enhanced_rgb = np.power(enhanced_rgb / 255.0, 1/gamma) * 255.0
    enhanced_rgb = np.uint8(np.clip(enhanced_rgb, 0, 255))
    
    return enhanced_rgb

def calculate_face_quality(face_image):
    """Calculate quality score for real-time recognition"""
    gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
    
    # Face size
    face_area = face_image.shape[0] * face_image.shape[1]
    size_score = min(face_area / (100 * 100), 1.0) * 30
    
    # Blur detection
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = min(blur_score / 500, 1.0) * 35
    
    # Lighting uniformity
    mean_brightness = np.mean(gray)
    brightness_score = 1.0 - abs(mean_brightness - 127) / 127
    brightness_score *= 35
    
    return min(size_score + blur_score + brightness_score, 100.0)

def adaptive_threshold(face_quality, base_distances):
    """Calculate adaptive threshold based on face quality and distance distribution"""
    # Base threshold
    threshold = 0.45
    
    # Adjust based on face quality (lower quality = stricter threshold)
    quality_factor = face_quality / 100.0
    threshold = 0.45 - (0.1 * (1 - quality_factor))  # Range: 0.35 to 0.45
    
    # Adjust based on distance distribution if we have multiple matches
    if base_distances:
        min_distance = np.min(base_distances)
        distance_gap = np.inf
        
        if len(base_distances) > 1:
            sorted_distances = np.sort(base_distances)
            distance_gap = sorted_distances[1] - sorted_distances[0]
        
        # If there's a clear winner (large gap), be more lenient
        if distance_gap > 0.1:
            threshold += 0.05
        # If distances are close, be stricter
        elif distance_gap < 0.05:
            threshold -= 0.05
    
    return max(0.3, min(0.5, threshold))  # Clamp between 0.3 and 0.5

def recognize_face_advanced(encoding, face_quality):
    """Advanced face recognition with multiple embeddings per person"""
    if not known_encodings:
        return "Unknown", 0.0, 0.6
    
    # Calculate distances to all known encodings
    all_distances = face_recognition.face_distance(known_encodings, encoding)
    
    # Group distances by person name
    person_distances = defaultdict(list)
    for i, (distance, name) in enumerate(zip(all_distances, known_names)):
        person_distances[name].append((distance, known_qualities[i]))
    
    # Calculate weighted average distance for each person
    person_scores = {}
    min_distances = {}
    
    for person_name, distances_qualities in person_distances.items():
        distances = [d[0] for d in distances_qualities]
        qualities = [d[1] for d in distances_qualities]
        
        # Use weighted average (higher quality encodings have more weight)
        weights = np.array(qualities) / 100.0
        weighted_avg_distance = np.average(distances, weights=weights)
        
        # Also track minimum distance
        min_distance = np.min(distances)
        
        person_scores[person_name] = weighted_avg_distance
        min_distances[person_name] = min_distance
    
    if not person_scores:
        return "Unknown", 0.0, 0.6
    
    # Find best match
    best_person = min(person_scores.keys(), key=lambda x: person_scores[x])
    best_distance = person_scores[best_person]
    best_min_distance = min_distances[best_person]
    
    # Calculate adaptive threshold
    all_person_distances = list(person_scores.values())
    threshold = adaptive_threshold(face_quality, all_person_distances)
    
    # Calculate confidence score
    confidence = max(0, 1.0 - (best_distance / 0.6))  # Normalize to 0-1
    
    # Additional validation: check if significantly better than second best
    sorted_scores = sorted(person_scores.values())
    if len(sorted_scores) > 1:
        gap = sorted_scores[1] - sorted_scores[0]
        if gap < 0.03:  # Too close, reduce confidence
            confidence *= 0.7
    
    if best_distance <= threshold and confidence > 0.3:
        return best_person, confidence, threshold
    else:
        return "Unknown", confidence, threshold

# ------------------ Face Tracking Class ------------------
class FaceTracker:
    def __init__(self, max_history=10, confidence_threshold=0.6):
        self.face_history = deque(maxlen=max_history)
        self.confidence_threshold = confidence_threshold
        self.last_positions = {}
        self.face_ids = {}
        self.next_face_id = 0
    
    def update_tracks(self, face_locations, identities, confidences):
        """Update face tracking with temporal smoothing"""
        current_faces = {}
        
        for i, (face_location, identity, confidence) in enumerate(zip(face_locations, identities, confidences)):
            # Find closest previous face based on position
            face_center = ((face_location[1] + face_location[3]) // 2, 
                          (face_location[0] + face_location[2]) // 2)
            
            closest_id = None
            min_distance = float('inf')
            
            for face_id, last_pos in self.last_positions.items():
                distance = np.sqrt((face_center[0] - last_pos[0])**2 + (face_center[1] - last_pos[1])**2)
                if distance < min_distance and distance < 100:  # Within 100 pixels
                    min_distance = distance
                    closest_id = face_id
            
            if closest_id is None:
                closest_id = self.next_face_id
                self.next_face_id += 1
                self.face_ids[closest_id] = deque(maxlen=10)
            
            # Add to history
            self.face_ids[closest_id].append((identity, confidence))
            self.last_positions[closest_id] = face_center
            current_faces[closest_id] = (identity, confidence, face_location)
        
        # Clean up old face IDs
        active_ids = set(current_faces.keys())
        self.last_positions = {k: v for k, v in self.last_positions.items() if k in active_ids}
        self.face_ids = {k: v for k, v in self.face_ids.items() if k in active_ids}
        
        # Get smoothed identities
        smoothed_results = []
        for face_id, (identity, confidence, face_location) in current_faces.items():
            smoothed_identity = self.get_smoothed_identity(face_id)
            smoothed_results.append((face_location, smoothed_identity, confidence))
        
        return smoothed_results
    
    def get_smoothed_identity(self, face_id):
        """Get smoothed identity using voting across recent frames"""
        if face_id not in self.face_ids or not self.face_ids[face_id]:
            return "Unknown"
        
        recent_identities = list(self.face_ids[face_id])
        
        # Weight recent identifications more heavily
        identity_scores = defaultdict(float)
        total_weight = 0
        
        for i, (identity, confidence) in enumerate(recent_identities):
            # More recent = higher weight
            weight = (i + 1) / len(recent_identities)
            weight *= confidence  # Also weight by confidence
            
            identity_scores[identity] += weight
            total_weight += weight
        
        if not identity_scores:
            return "Unknown"
        
        # Normalize scores
        for identity in identity_scores:
            identity_scores[identity] /= total_weight
        
        # Return identity with highest weighted score
        best_identity = max(identity_scores.keys(), key=lambda x: identity_scores[x])
        best_score = identity_scores[best_identity]
        
        # Require minimum confidence for positive identification
        if best_identity != "Unknown" and best_score < 0.4:
            return "Unknown"
        
        return best_identity

# ------------------ Main Recognition Loop ------------------
def run_recognition():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    tracker = FaceTracker()
    frame_count = 0
    fps_counter = deque(maxlen=30)
    last_fps_time = time.time()
    
    print("[INFO] Starting enhanced face recognition...")
    print("[INFO] Press 'q' to quit, 'd' for debug info")
    
    debug_mode = False
    
    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Process every 2nd frame for better performance while maintaining smoothness
        if frame_count % 2 == 0:
            # Convert and enhance
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            enhanced_rgb = enhance_image(rgb)
            
            # Detect faces
            face_locations = face_recognition.face_locations(enhanced_rgb, 
                                                           model="hog", 
                                                           number_of_times_to_upsample=1)
            
            identities = []
            confidences = []
            
            if face_locations:
                # Get encodings with multiple jitters for better accuracy
                face_encodings = face_recognition.face_encodings(enhanced_rgb, face_locations, num_jitters=5)
                
                for encoding, location in zip(face_encodings, face_locations):
                    # Extract face for quality assessment
                    top, right, bottom, left = location
                    face_img = enhanced_rgb[top:bottom, left:right]
                    
                    if face_img.size > 0:
                        face_quality = calculate_face_quality(face_img)
                        identity, confidence, threshold = recognize_face_advanced(encoding, face_quality)
                        
                        identities.append(identity)
                        confidences.append(confidence)
                    else:
                        identities.append("Unknown")
                        confidences.append(0.0)
            
            # Update tracking
            if face_locations:
                tracked_faces = tracker.update_tracks(face_locations, identities, confidences)
            else:
                tracked_faces = []
        else:
            # Use previous frame results for non-processing frames
            tracked_faces = getattr(run_recognition, 'last_tracked_faces', [])
        
        # Store for next iteration
        run_recognition.last_tracked_faces = tracked_faces
        
        # Draw results
        for face_location, identity, confidence in tracked_faces:
            top, right, bottom, left = face_location
            
            # Color coding based on confidence
            if identity == "Unknown":
                color = (0, 0, 255)  # Red
                display_text = "Unknown"
            elif confidence > 0.7:
                color = (0, 255, 0)  # Green - high confidence
                display_text = f"{identity} ({confidence:.2f})"
            else:
                color = (0, 255, 255)  # Yellow - medium confidence
                display_text = f"{identity}? ({confidence:.2f})"
            
            # Draw rectangle and text
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Background for text
            text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (left, top - 25), (left + text_size[0], top), color, -1)
            
            cv2.putText(frame, display_text, (left, top - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Calculate and display FPS
        current_time = time.time()
        fps_counter.append(1.0 / (current_time - start_time))
        
        if current_time - last_fps_time > 1.0:  # Update FPS display every second
            avg_fps = np.mean(fps_counter) if fps_counter else 0
            cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            last_fps_time = current_time
        
        # Debug information
        if debug_mode:
            cv2.putText(frame, f"Faces: {len(tracked_faces)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Known: {len(set(known_names))} people", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Enhanced Recognition", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            debug_mode = not debug_mode
            print(f"[INFO] Debug mode: {'ON' if debug_mode else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()

# ------------------ Main Execution ------------------
if __name__ == "__main__":
    try:
        if not known_encodings:
            print("[WARNING] No face encodings found in database!")
            print("Please run the registration script first to add some faces.")
        else:
            run_recognition()
    except KeyboardInterrupt:
        print("\n[INFO] Recognition stopped by user")
    finally:
        conn.close()
        print("[INFO] Database connection closed")