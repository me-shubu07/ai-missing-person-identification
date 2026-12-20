"""
Face Detection and Recognition System using DeepFace
This system allows you to:
1. Upload a reference person's photo
2. Upload a second photo to search for that person
3. Find and highlight the person in the second photo
"""

import os
import cv2
import numpy as np
from deepface import DeepFace
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import argparse

class FaceDetectionSystem:
    def __init__(self, model_name: str = "VGG-Face", detector_backend: str = "opencv"):
        """
        Initialize the Face Detection System
        
        Args:
            model_name: Model to use for face recognition 
                       (VGG-Face, Facenet, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace)
            detector_backend: Backend for face detection
                            (opencv, ssd, dlib, mtcnn, retinaface, mediapipe)
        """
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.reference_image_path = None
        self.reference_embedding = None
        
    def load_reference_image(self, image_path: str) -> bool:
        """
        Load and process the reference person's image
        
        Args:
            image_path: Path to the reference image
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return False
        
        try:
            faces = DeepFace.extract_faces(
                img_path=image_path,
                detector_backend=self.detector_backend,
                enforce_detection=True
            )
            if len(faces) == 0:
                print("No face detected in the reference image!")
                return False
            if len(faces) > 1:
                print("Warning: Multiple faces detected. Using the first one.")
            self.reference_image_path = image_path
            reps = DeepFace.represent(
                img_path=image_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True
            )
            self.reference_embedding = reps[0]["embedding"]
            print(f"✓ Reference image loaded successfully: {image_path}")
            print(f"  Found {len(faces)} face(s) in the image")
            return True
        except Exception as e:
            print(f"Error loading reference image: {str(e)}")
            return False
    
    def find_person_in_image(self, target_image_path: str, 
                            threshold: float = 0.6) -> List[dict]:
        """
        Find the reference person in the target image
        
        Args:
            target_image_path: Path to the image to search
            threshold: Similarity threshold (lower = more strict)
            
        Returns:
            List of dictionaries containing match information
        """
        if self.reference_image_path is None:
            print("Error: No reference image loaded!")
            return []
        
        if not os.path.exists(target_image_path):
            print(f"Error: Target image not found at {target_image_path}")
            return []
        
        try:
            print(f"\nSearching for person in: {target_image_path}")
            
            faces = DeepFace.extract_faces(
                img_path=target_image_path,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if len(faces) == 0:
                print("No faces detected in target image!")
                return []
            
            print(f"Found {len(faces)} face(s) in target image")
            
            matches = []
            
            for idx, face_data in enumerate(faces):
                try:
                    face_img = face_data.get('face')
                    result = DeepFace.verify(
                        img1_path=self.reference_image_path,
                        img2_path=face_img,
                        model_name=self.model_name,
                        detector_backend=self.detector_backend,
                        enforce_detection=False
                    )
                    distance = result.get('distance')
                    is_match = result.get('verified')
                    facial_area = face_data['facial_area']
                    thr = result.get('threshold', threshold)
                    conf = 1.0 - (distance / thr) if thr else 0.0
                    if conf < 0.0:
                        conf = 0.0
                    if conf > 1.0:
                        conf = 1.0
                    match_info = {
                        'face_index': idx,
                        'is_match': is_match,
                        'distance': distance,
                        'confidence': conf,
                        'facial_area': facial_area,
                        'x': facial_area['x'],
                        'y': facial_area['y'],
                        'w': facial_area['w'],
                        'h': facial_area['h']
                    }
                    matches.append(match_info)
                    status = "✓ MATCH" if is_match else "✗ No match"
                    print(f"  Face {idx + 1}: {status} (distance: {distance:.4f})")
                except Exception as e:
                    print(f"  Face {idx + 1}: Error comparing - {str(e)}")
            
            return matches
            
        except Exception as e:
            print(f"Error during search: {str(e)}")
            return []
    
    def visualize_results(self, target_image_path: str, 
                         matches: List[dict], 
                         output_path: Optional[str] = None,
                         show: bool = True):
        """
        Visualize the detection results with bounding boxes
        
        Args:
            target_image_path: Path to the target image
            matches: List of match dictionaries
            output_path: Optional path to save the output image
        """
        # Read the image
        img = cv2.imread(target_image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Draw bounding boxes
        for match in matches:
            x, y, w, h = match['x'], match['y'], match['w'], match['h']
            
            # Choose color based on match status
            if match['is_match']:
                color = (0, 255, 0)  # Green for matches
                label = f"MATCH ({match['confidence']:.2f})"
            else:
                color = (255, 0, 0)  # Red for non-matches
                label = f"Not Match ({match['distance']:.2f})"
            
            # Draw rectangle
            cv2.rectangle(img_rgb, (x, y), (x + w, y + h), color, 3)
            
            # Draw label background
            cv2.rectangle(img_rgb, (x, y - 30), (x + w, y), color, -1)
            
            # Draw label text
            cv2.putText(img_rgb, label, (x + 5, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display the image
        plt.figure(figsize=(12, 8))
        plt.imshow(img_rgb)
        plt.axis('off')
        plt.title('Face Detection Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', dpi=150)
            print(f"\n✓ Results saved to: {output_path}")
        if show:
            plt.show()

    def find_person_in_frame(self, frame: np.ndarray, threshold: float = 0.6) -> List[dict]:
        if self.reference_image_path is None:
            return []
        try:
            faces = DeepFace.extract_faces(
                img_path=frame,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            matches: List[dict] = []
            for idx, face_data in enumerate(faces):
                try:
                    face_img = face_data.get('face')
                    result = DeepFace.verify(
                        img1_path=self.reference_image_path,
                        img2_path=face_img,
                        model_name=self.model_name,
                        detector_backend=self.detector_backend,
                        enforce_detection=False
                    )
                    distance = result.get('distance')
                    is_match = result.get('verified')
                    facial_area = face_data['facial_area']
                    thr = result.get('threshold', threshold)
                    conf = 1.0 - (distance / thr) if thr else 0.0
                    if conf < 0.0:
                        conf = 0.0
                    if conf > 1.0:
                        conf = 1.0
                    matches.append({
                        'face_index': idx,
                        'is_match': is_match,
                        'distance': distance,
                        'confidence': conf,
                        'facial_area': facial_area,
                        'x': facial_area['x'],
                        'y': facial_area['y'],
                        'w': facial_area['w'],
                        'h': facial_area['h']
                    })
                except Exception:
                    pass
            return matches
        except Exception:
            return []


def main():
    """
    Main function demonstrating the face detection system
    """
    print("=" * 60)
    print("Face Detection System using DeepFace")
    print("=" * 60)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=str)
    parser.add_argument("--target", type=str)
    parser.add_argument("--model", type=str, default="VGG-Face")
    parser.add_argument("--detector", type=str, default="opencv")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--output", type=str, default=os.path.join("output", "detection_result.jpg"))
    args = parser.parse_args()

    detector = FaceDetectionSystem(model_name=args.model, detector_backend=args.detector)

    if args.ref and args.target:
        reference_image = args.ref
        target_image = args.target
    else:
        print("\n--- Step 1: Upload Reference Person's Photo ---")
        reference_image = input("Enter path to reference image: ").strip()
        print("\n--- Step 2: Upload Photo to Search ---")
        target_image = input("Enter path to target image: ").strip()

    if detector.load_reference_image(reference_image):
        matches = detector.find_person_in_image(target_image, threshold=0.6)
        if matches:
            print(f"\n{'=' * 60}")
            print(f"RESULTS: Found {sum(1 for m in matches if m['is_match'])} match(es)")
            print(f"{'=' * 60}")
            detector.visualize_results(target_image, matches, args.output, show=not args.no_show)
        else:
            print("\nNo faces detected or no matches found.")
    else:
        print("\nFailed to load reference image. Exiting.")


if __name__ == "__main__":
    # Create output directory if it doesn't exist
    os.makedirs("output", exist_ok=True)
    
    main()
