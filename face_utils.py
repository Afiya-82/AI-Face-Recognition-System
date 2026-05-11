import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

def get_face_embedding(face_img):
    """Convert face image to embedding vector for comparison"""
    # Resize to consistent size
    face_img = cv2.resize(face_img, (50, 50))
    # Flatten and normalize
    embedding = face_img.ravel()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def compute_similarity(face1_embedding, face2_embedding):
    """Compute cosine similarity between two face embeddings"""
    similarity = cosine_similarity(
        face1_embedding.reshape(1, -1), 
        face2_embedding.reshape(1, -1)
    )[0][0]
    return similarity

def check_face_similarity(new_face, faces_dir, threshold=0.85, exclude_user=None):
    """
    Check if a face is similar to any existing faces.
    Returns: (bool, str) - (is_similar, similar_user_id)
    """
    new_embedding = get_face_embedding(new_face)
    
    for user_dir in os.listdir(faces_dir):
        if exclude_user and user_dir == exclude_user:
            continue
        user_path = os.path.join(faces_dir, user_dir)
        if not os.path.isdir(user_path):
            continue
        
        for image_name in os.listdir(user_path):
            sample_image_path = os.path.join(user_path, image_name)
            existing_face = cv2.imread(sample_image_path)
            if existing_face is None:
                continue
            
            existing_embedding = get_face_embedding(existing_face)
            similarity = compute_similarity(new_embedding, existing_embedding)
            if similarity >= threshold:
                return True, user_dir
    
    return False, None

def validate_face_capture(frame, face_detector):
    """
    Validate face quality in captured frame
    Returns: (bool, str) - (is_valid, error_message)
    """
    if frame is None:
        return False, "No frame captured"
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        return False, "No face detected"
    elif len(faces) > 1:
        return False, "Multiple faces detected"
        
    # Get face region
    (x, y, w, h) = faces[0]
    face_region = frame[y:y+h, x:x+w]
    
    # Check face size
    if w < 100 or h < 100:
        return False, "Face too small, please move closer"
        
    # Check brightness
    brightness = np.mean(face_region)
    if brightness < 40:
        return False, "Image too dark"
    elif brightness > 240:
        return False, "Image too bright"
        
    return True, None