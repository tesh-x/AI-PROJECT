import os
import random
import time
import tempfile
import threading
import numpy as np
import json
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2
import pygame
import gtts
import io
from playsound import playsound
import tempfile
import subprocess  # Added for chatbot

# ML Libraries
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# Initialize pygame mixer for audio
pygame.mixer.init()

# ============================================
# CONFIGURATION
# ============================================
CONFIG_FILE = "phytoai_config.json"
MODEL_SAVE_DIR = "ml_models"
DATASET_PATH = "C:/Users/Admin/Desktop/PDD/PlantVillage"

# ============================================
# CHATBOT SYSTEM PROMPT
# ============================================
SYSTEM_PROMPT = (
    "You are a plant disease detection assistant. "
    "Explain plant diseases, symptoms, causes, and treatments "
    "in simple, practical language for farmers.\n\n"
)

# ============================================
# CHATBOT FUNCTION
# ============================================
def ask_ai(user_text):
    """Function to get response from local AI model (Ollama phi)"""
    prompt = f"{SYSTEM_PROMPT}\nUser: {user_text}\nAI:"

    try:
        result = subprocess.run(
            ["ollama", "run", "phi"],  # phi model
            input=prompt,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace"
        )
        return result.stdout.strip()
    except Exception as e:
        return f"❌ Error running local AI: {str(e)}\n\nPlease make sure Ollama is installed and the 'phi' model is downloaded."

# ============================================
# DATA MODELS
# ============================================
@dataclass
class DiseaseInfo:
    """Data model for disease information"""
    key: str
    urdu_name: str
    english_name: str
    symptoms_urdu: str
    treatment_urdu: str
    prevention_urdu: str
    symptoms_english: str
    treatment_english: str
    prevention_english: str
    status: str
    severity: str
    color: str


@dataclass
class AlgorithmResult:
    """Data model for algorithm prediction results"""
    algorithm: str
    prediction: str
    confidence: float
    explanation: str
    color: str
    icon: str


@dataclass
class EnsembleResult:
    """Data model for ensemble prediction"""
    final_prediction: str
    algorithm_results: List[AlgorithmResult]
    confidence: float
    votes: Dict[str, int]


# ============================================
# ENHANCED IMAGE VALIDATION MODULE
# ============================================
class ImageValidator:
    """Validates if uploaded image is a plant leaf - IMPROVED VERSION"""
    
    @staticmethod
    def is_plant_leaf(image_path: str) -> Tuple[bool, str]:
        """
        Check if the image is likely a plant leaf
        Returns: (is_plant: bool, reason: str)
        """
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                return False, "Cannot read image file"
            
            # Check image size
            height, width = img.shape[:2]
            if height < 100 or width < 100:
                return False, "Image too small (min 100x100 pixels)"
            
            # Check aspect ratio (plant leaves are usually not extreme)
            aspect_ratio = width / height
            if aspect_ratio > 4 or aspect_ratio < 0.25:
                return False, "Image aspect ratio not typical for leaves"
            
            # Extract features for validation
            features = ImageValidator.extract_validation_features(img)
            
            # Check 1: Green color dominance (CRITICAL for plant leaves)
            green_ratio = features['green_ratio']
            
            # Check 2: Texture complexity
            texture_score = features['texture_score']
            
            # Check 3: Edge density
            edge_density = features['edge_density']
            
            # Check 4: Color variance
            color_variance = features['color_variance']
            
            # Check 5: Shape regularity
            shape_regularity = features['shape_regularity']
            
            # Check 6: Area ratio (leaves usually occupy significant portion)
            area_ratio = features['area_ratio']
            
            # Check 7: Compactness (leaves are not perfect shapes)
            compactness = features['compactness']
            
            # STRICTER Scoring system
            score = 0
            detailed_reasons = []
            
            # CRITICAL: Must have significant green color
            if green_ratio > 0.20:  # At least 20% green (increased from 0.15)
                score += 3
                detailed_reasons.append(f"Strong green presence ({green_ratio:.1%})")
            elif green_ratio > 0.10:
                score += 2
                detailed_reasons.append(f"Moderate green ({green_ratio:.1%})")
            elif green_ratio > 0.05:
                score += 1
                detailed_reasons.append(f"Some green ({green_ratio:.1%})")
            else:
                detailed_reasons.append(f"Lacks green color ({green_ratio:.1%})")
            
            # Texture: Leaves have more texture
            if texture_score > 20:  # Increased threshold
                score += 1
                detailed_reasons.append("Good texture")
            elif texture_score > 10:
                detailed_reasons.append("Average texture")
            else:
                detailed_reasons.append("Low texture")
            
            # Edge density: Leaves have edges
            if edge_density > 0.05:  # Increased threshold
                score += 1
                detailed_reasons.append("High edge density")
            elif edge_density > 0.02:
                detailed_reasons.append("Moderate edges")
            else:
                detailed_reasons.append("Few edges")
            
            # Color variance: Leaves have color variations
            if color_variance > 1000:  # Increased threshold
                score += 1
                detailed_reasons.append("Good color variation")
            
            # Shape: Leaves are irregular
            if 0.2 < shape_regularity < 0.8:  # Not too circular, not too irregular
                score += 1
                detailed_reasons.append("Leaf-like shape")
            else:
                detailed_reasons.append(f"Shape unusual ({shape_regularity:.2f})")
            
            # Area ratio: Leaf should occupy reasonable area
            if 0.3 < area_ratio < 0.9:
                score += 1
                detailed_reasons.append("Good object size")
            
            # Compactness: Leaves are not perfectly compact
            if 0.5 < compactness < 0.9:
                score += 1
                detailed_reasons.append("Leaf-like compactness")
            
            # Additional check: Check for common non-plant patterns
            
            # Check for faces (using simple skin tone detection)
            face_score = ImageValidator.detect_face_like_patterns(img)
            if face_score > 0.3:
                score -= 3  # Heavy penalty for face-like patterns
                detailed_reasons.append("Face-like patterns detected")
            
            # Check for uniform backgrounds
            bg_uniformity = ImageValidator.background_uniformity(img)
            if bg_uniformity > 0.7:
                score -= 2  # Penalty for uniform backgrounds (common in non-plant images)
                detailed_reasons.append("Uniform background")
            
            # Determine if it's likely a plant leaf
            max_score = 9  # Adjusted max score
            
            if score >= 6:  # Increased from 4
                return True, f"✓ Valid plant leaf image (Score: {score}/{max_score}) - {', '.join(detailed_reasons)}"
            elif score >= 4:
                return True, f"✓ Possibly a plant leaf (Score: {score}/{max_score}) - {', '.join(detailed_reasons)}"
            else:
                reasons = []
                if green_ratio < 0.05:
                    reasons.append("insufficient green color")
                if texture_score < 10:
                    reasons.append("lack of texture")
                if edge_density < 0.02:
                    reasons.append("insufficient edges")
                if area_ratio < 0.1:
                    reasons.append("object too small")
                if face_score > 0.1:
                    reasons.append("contains face-like features")
                
                reason_str = f"Not a plant leaf. Issues: {', '.join(reasons)} (Score: {score}/{max_score})"
                return False, reason_str
                
        except Exception as e:
            return False, f"Validation error: {str(e)}"
    
    @staticmethod
    def extract_validation_features(img):
        """Extract features for plant leaf validation - IMPROVED"""
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # 1. Green color dominance (Hue range for green: 35-85 in OpenCV)
        lower_green = np.array([35, 40, 40])  # More sensitive to green
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Morphological operations to clean up mask
        kernel = np.ones((5,5), np.uint8)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        
        green_ratio = np.sum(green_mask > 0) / (img.shape[0] * img.shape[1])
        
        # 2. Texture analysis using Sobel
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)  # Larger kernel
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        texture_score = np.sqrt(np.mean(sobelx**2) + np.mean(sobely**2))
        
        # 3. Edge density using Canny with adaptive thresholds
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / (img.shape[0] * img.shape[1])
        
        # 4. Color variance
        color_variance = np.var(img.reshape(-1, 3), axis=0).mean()
        
        # 5. Shape analysis using contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Area ratio
            total_area = img.shape[0] * img.shape[1]
            area_ratio = area / total_area
            
            # Circularity
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                shape_regularity = circularity
            else:
                shape_regularity = 0
                circularity = 0
            
            # Compactness
            if area > 0:
                # Bounding rectangle
                x, y, w, h = cv2.boundingRect(largest_contour)
                rect_area = w * h
                compactness = area / rect_area if rect_area > 0 else 0
            else:
                compactness = 0
        else:
            shape_regularity = 0
            area_ratio = 0
            compactness = 0
        
        return {
            'green_ratio': float(green_ratio),
            'texture_score': float(texture_score),
            'edge_density': float(edge_density),
            'color_variance': float(color_variance),
            'shape_regularity': float(shape_regularity),
            'area_ratio': float(area_ratio),
            'compactness': float(compactness)
        }
    
    @staticmethod
    def detect_face_like_patterns(img):
        """Simple face/skin tone detection"""
        # Convert to YCrCb for skin detection
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        
        # Skin color range in YCrCb
        lower_skin = np.array([0, 133, 77])
        upper_skin = np.array([255, 173, 127])
        
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Clean up mask
        kernel = np.ones((3,3), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        skin_ratio = np.sum(skin_mask > 0) / (img.shape[0] * img.shape[1])
        
        return float(skin_ratio)
    
    @staticmethod
    def background_uniformity(img):
        """Check if background is too uniform"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate standard deviation of pixel intensities
        std_dev = np.std(gray)
        
        # Normalize to 0-1 range (lower = more uniform)
        uniformity = 1.0 - min(std_dev / 80.0, 1.0)
        
        return float(uniformity)


# ============================================
# REAL MACHINE LEARNING MODELS (7 Steps Implementation)
# ============================================
class RealMLModels:
    """Real Machine Learning models following all 7 steps"""
    
    def __init__(self):
        self.dataset_path = DATASET_PATH
        self.models_dir = MODEL_SAVE_DIR
        self.diseases = ['TYLCV', 'Early Blight', 'Late Blight', 'Healthy']
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.image_validator = ImageValidator()
        
        # Create models directory
        os.makedirs(self.models_dir, exist_ok=True)
        
        # ML Models
        self.models = {
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Support Vector Machine': SVC(kernel='rbf', probability=True, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        # Model colors
        self.algorithm_info = {
            'K-Nearest Neighbors': {
                'color': '#2196F3',
                'icon': '📏',
                'description': 'Compares with similar cases in dataset'
            },
            'Naive Bayes': {
                'color': '#9C27B0',
                'icon': '📊',
                'description': 'Calculates probability from features'
            },
            'Random Forest': {
                'color': '#4CAF50',
                'icon': '🌳',
                'description': 'Multiple decision trees vote'
            },
            'Support Vector Machine': {
                'color': '#FF9800',
                'icon': '📐',
                'description': 'Finds optimal boundaries'
            },
            'Logistic Regression': {
                'color': '#F44336',
                'icon': '📈',
                'description': 'Provides probability scores'
            }
        }
        
        # Check if models are already trained
        self.is_trained = self.check_existing_models()
    
    def check_existing_models(self):
        """Check if trained models exist"""
        required_files = [
            'knn_model.pkl', 'naive_bayes_model.pkl', 
            'random_forest_model.pkl', 'svm_model.pkl', 
            'logistic_model.pkl', 'scaler.pkl', 'label_encoder.pkl'
        ]
        
        return all(os.path.exists(os.path.join(self.models_dir, f)) for f in required_files)
    
    def collect_data(self):
        """Collect and process image data from dataset"""
        print("Step 1: Collecting data...")
        features = []
        labels = []
        
        # Map folder names to disease labels
        disease_mapping = {
            'Tomato_Tomato_YellowLeaf_Curl_Virus': 'TYLCV',
            'Tomato_Early_blight': 'Early Blight',
            'Tomato_Late_blight': 'Late Blight',
            'Tomato_healthy': 'Healthy'
        }
        
        for folder_name, disease_label in disease_mapping.items():
            folder_path = os.path.join(self.dataset_path, folder_name)
            if os.path.exists(folder_path):
                print(f"  Processing {folder_name} -> {disease_label}")
                
                image_files = [f for f in os.listdir(folder_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:50]
                
                for img_file in image_files:
                    img_path = os.path.join(folder_path, img_file)
                    try:
                        is_plant, _ = self.image_validator.is_plant_leaf(img_path)
                        if not is_plant:
                            continue
                        
                        img_features = self.extract_image_features(img_path)
                        if img_features is not None:
                            features.append(img_features)
                            labels.append(disease_label)
                    except Exception as e:
                        print(f"  Error processing {img_file}: {e}")
                        continue
        
        return np.array(features), np.array(labels)
    
    def extract_image_features(self, image_path):
        """Extract features from a plant leaf image"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            img = cv2.resize(img, (128, 128))
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            features = []
            
            # Color features
            for i, color_img in enumerate([img, hsv, lab]):
                for channel in range(3):
                    channel_data = color_img[:, :, channel]
                    features.append(np.mean(channel_data))
                    features.append(np.std(channel_data))
                    features.append(np.median(channel_data))
            
            # Texture features
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            texture_features = [
                np.mean(sobelx), np.std(sobelx),
                np.mean(sobely), np.std(sobely),
                np.mean(np.sqrt(sobelx**2 + sobely**2)),
                np.std(np.sqrt(sobelx**2 + sobely**2))
            ]
            features.extend(texture_features)
            
            # Additional features
            features.append(np.mean(gray))
            features.append(np.std(gray))
            features.append(np.var(gray))
            
            # Color ratios
            lower_green = np.array([35, 50, 50])
            upper_green = np.array([85, 255, 255])
            green_mask = cv2.inRange(hsv, lower_green, upper_green)
            green_ratio = np.sum(green_mask > 0) / (128 * 128)
            features.append(green_ratio)
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def prepare_data(self, features, labels):
        """Prepare data for training"""
        print("Step 2: Preparing data...")
        
        self.label_encoder.fit(self.diseases)
        y_encoded = self.label_encoder.transform(labels)
        X_scaled = self.scaler.fit_transform(features)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def choose_models(self):
        """Choose appropriate ML models"""
        print("Step 3: Selected models:")
        for name, model in self.models.items():
            print(f"  - {name}: {type(model).__name__}")
    
    def train_models(self):
        """Train all models"""
        print("Step 4: Training models...")
        
        print("\n" + "="*50)
        print("Starting ML Pipeline...")
        features, labels = self.collect_data()
        
        if len(features) == 0:
            raise ValueError("No valid plant leaf images found!")
        
        X_train, X_test, y_train, y_test = self.prepare_data(features, labels)
        self.choose_models()
        
        trained_models = {}
        accuracies = {}
        
        for name, model in self.models.items():
            print(f"\n  Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            accuracies[name] = accuracy
            trained_models[name] = model
            
            print(f"    Accuracy: {accuracy:.2%}")
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            print(f"    Cross-validation: {cv_scores.mean():.2%}")
        
        self.save_models(trained_models)
        
        print("\n" + "="*50)
        print("Training Complete!")
        print("Model Accuracies:")
        for name, acc in accuracies.items():
            print(f"  {name}: {acc:.2%}")
        
        self.is_trained = True
        return trained_models, accuracies
    
    def save_models(self, trained_models):
        """Save trained models to disk"""
        print("Saving models...")
        
        for name, model in trained_models.items():
            model_file = os.path.join(self.models_dir, f"{name.lower().replace(' ', '_')}_model.pkl")
            joblib.dump(model, model_file)
        
        joblib.dump(self.scaler, os.path.join(self.models_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(self.models_dir, 'label_encoder.pkl'))
        
        print("All models saved successfully!")
    
    def load_models(self):
        """Load trained models from disk"""
        print("Loading pre-trained models...")
        
        loaded_models = {}
        for name in self.models.keys():
            model_file = os.path.join(self.models_dir, f"{name.lower().replace(' ', '_')}_model.pkl")
            if os.path.exists(model_file):
                loaded_models[name] = joblib.load(model_file)
        
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        encoder_path = os.path.join(self.models_dir, 'label_encoder.pkl')
        
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        if os.path.exists(encoder_path):
            self.label_encoder = joblib.load(encoder_path)
        
        return loaded_models
    
    def predict(self, image_path):
        """Make prediction on a new image"""
        print("\nStep 7: Making predictions...")
        
        if not self.is_trained:
            trained_models, _ = self.train_models()
        else:
            trained_models = self.load_models()
        
        print("Validating image...")
        is_plant, reason = self.image_validator.is_plant_leaf(image_path)
        
        if not is_plant:
            print(f"Validation failed: {reason}")
            return self._create_not_plant_result(reason)
        
        print(f"Validation passed: {reason}")
        
        features = self.extract_image_features(image_path)
        if features is None:
            raise ValueError("Could not extract features from image")
        
        features_scaled = self.scaler.transform([features])
        
        algorithm_results = []
        votes = {}
        predictions = {}
        confidences = {}
        
        for name, model in trained_models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(features_scaled)[0]
                class_idx = np.argmax(proba)
                confidence = proba[class_idx] * 100
            else:
                prediction = model.predict(features_scaled)[0]
                class_idx = prediction
                confidence = 85.0
            
            prediction_label = self.label_encoder.inverse_transform([class_idx])[0]
            predictions[name] = prediction_label
            confidences[name] = confidence
            
            if prediction_label not in votes:
                votes[prediction_label] = 0
            votes[prediction_label] += 1
            
            explanation = self._generate_explanation(name, prediction_label, confidence)
            
            result = AlgorithmResult(
                algorithm=name,
                prediction=prediction_label,
                confidence=confidence,
                explanation=explanation,
                color=self.algorithm_info[name]['color'],
                icon=self.algorithm_info[name]['icon']
            )
            algorithm_results.append(result)
            
            print(f"  {name}: {prediction_label} ({confidence:.1f}%)")
        
        final_prediction = max(votes.items(), key=lambda x: x[1])[0]
        relevant_confidences = [confidences[name] for name in predictions 
                              if predictions[name] == final_prediction]
        final_confidence = np.mean(relevant_confidences) if relevant_confidences else 0
        
        print(f"\nEnsemble Result: {final_prediction} ({final_confidence:.1f}%)")
        
        return EnsembleResult(
            final_prediction=final_prediction,
            algorithm_results=algorithm_results,
            confidence=final_confidence,
            votes=votes
        )
    
    def _create_not_plant_result(self, reason: str):
        """Create result for non-plant images"""
        print(f"Creating 'Not a Plant Leaf' result: {reason}")
        
        algorithm_results = []
        
        # More specific explanations for common non-plant cases
        explanations = {
            'K-Nearest Neighbors': f"This does not resemble any plant leaf in our dataset. {reason}",
            'Naive Bayes': f"Pattern analysis indicates this is unlikely to be a plant leaf. {reason}",
            'Random Forest': f"Multiple decision trees reject this as a plant leaf. {reason}",
            'Support Vector Machine': f"Image features fall outside plant leaf boundaries. {reason}",
            'Logistic Regression': f"Probability scores indicate this is not a plant leaf. {reason}"
        }
        
        for name, info in self.algorithm_info.items():
            result = AlgorithmResult(
                algorithm=name,
                prediction="Not a Plant Leaf",
                confidence=95.0,
                explanation=explanations.get(name, f"This does not appear to be a plant leaf. {reason}"),
                color='#808080',
                icon='❌'
            )
            algorithm_results.append(result)
        
        return EnsembleResult(
            final_prediction="Not a Plant Leaf",
            algorithm_results=algorithm_results,
            confidence=95.0,
            votes={"Not a Plant Leaf": 5}
        )
    
    def _generate_explanation(self, algorithm: str, prediction: str, 
                            confidence: float) -> str:
        """Generate algorithm-specific explanations"""
        explanations = {
            'K-Nearest Neighbors': f"This leaf is {confidence:.1f}% similar to confirmed {prediction} cases.",
            'Naive Bayes': f"Based on patterns, there is {confidence:.1f}% probability of {prediction}.",
            'Random Forest': f"Multiple decision trees indicate {prediction}.",
            'Support Vector Machine': f"Optimal boundary analysis indicates {prediction} with {confidence:.1f}% confidence.",
            'Logistic Regression': f"Probability scores: {confidence:.1f}% for {prediction}."
        }
        
        details = {
            'TYLCV': "Yellow curling patterns detected.",
            'Early Blight': "Brown spots with yellow halos identified.",
            'Late Blight': "Water-soaked lesions detected.",
            'Healthy': "No disease symptoms detected.",
            'Not a Plant Leaf': "Image does not appear to be a plant leaf."
        }
        
        base = explanations.get(algorithm, f"Predicted {prediction} with {confidence:.1f}% confidence.")
        detail = details.get(prediction, "")
        
        return f"{base} {detail}"
    
    def train_if_needed(self):
        """Train models if they don't exist"""
        if not self.is_trained:
            print("Training ML models for the first time...")
            print("This may take a few minutes...")
            
            try:
                self.train_models()
                messagebox.showinfo(
                    "Training Complete",
                    "Machine Learning models have been trained successfully!"
                )
            except Exception as e:
                messagebox.showerror(
                    "Training Error",
                    f"Failed to train models: {str(e)}"
                )
                raise


# ============================================
# CONFIGURATION MANAGER
# ============================================
class ConfigManager:
    """Manages application configuration"""
    
    def __init__(self):
        self.config_file = CONFIG_FILE
        self.config = self.load_config()
    
    def load_config(self):
        """Load configuration from file"""
        default_config = {
            "language": "english",
            "theme": "light"
        }
        
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    for key in default_config:
                        if key not in config:
                            config[key] = default_config[key]
                    return config
        except:
            pass
        
        return default_config
    
    def save_config(self):
        """Save configuration to file"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            return True
        except:
            return False
    
    def get_language(self):
        """Get language preference"""
        return self.config.get("language", "english")
    
    def set_language(self, language):
        """Set language preference"""
        self.config["language"] = language
        self.save_config()


# ============================================
# CONSTANTS & STYLES (AESTHETIC COLORS)
# ============================================
class StyleConfig:
    """Centralized style configuration with aesthetic colors"""
    
    # Modern aesthetic gradient colors - All valid color names/hex codes
    COLORS = {
        # Primary colors - Muted teal/green theme
        'primary': '#2D936C',
        'primary_light': '#43B78D',
        'primary_dark': '#1A5D3F',
        'primary_gradient_start': '#2D936C',
        'primary_gradient_end': '#43B78D',
        
        # Secondary colors - Soft blue
        'secondary': '#4A8BCB',
        'secondary_light': '#6BA7E8',
        'secondary_dark': '#2D68A5',
        
        # Accent colors - Coral/peach
        'accent': '#FF7B6B',
        'accent_light': '#FF9E8F',
        'accent_dark': '#D65A4A',
        
        # Status colors
        'success': '#4CAF50',
        'success_light': '#A5D6A7',
        'success_dark': '#388E3C',
        'warning': '#FF9800',
        'warning_light': '#FFE0B2',
        'warning_dark': '#F57C00',
        'error': '#FF6B6B',
        'error_light': '#FFCDD2',
        'error_dark': '#D32F2F',
        'info': '#4A8BCB',
        'info_light': '#BBDEFB',
        'info_dark': '#1976D2',
        
        # Algorithm colors
        'knn': '#2196F3',
        'naive_bayes': '#9C27B0',
        'random_forest': '#4CAF50',
        'svm': '#FF9800',
        'logistic': '#FF6B6B',
        'invalid': '#78909C',
        
        # Background and surface colors - Light natural theme
        'background': '#F8FCF6',
        'background_dark': '#E8F4E5',
        'surface': '#FFFFFF',
        'surface_light': '#F5FBF3',
        'surface_dark': '#EDF7EA',
        'surface_border': '#D4E8D1',
        
        # Text colors
        'text_primary': '#1B5E20',
        'text_secondary': '#2E7D32',
        'text_light': '#66BB6A',
        'text_dark': '#0D3B1E',
        'text_muted': '#78909C',
        'text_on_primary': '#FFFFFF',
        
        # UI colors
        'shadow': '#E0E7E1',
        'shadow_dark': '#BDC9BD',
        'hover': '#E8F5E9',
        'active': '#C8E6C9',
        'tab_active': '#43B78D',
        'tab_inactive': '#E8F5E9',
        
        # Audio guide colors
        'user_message': '#E3F2FD',
        'assistant_message': '#F1F8E9',
        'system_message': '#FFF3E0',
        'chat_border': '#BBDEFB',
        'chat_user_bg': '#E3F2FD',
        'chat_ai_bg': '#F1F8E9',
        'chat_time': '#78909C',
        'card_shadow': '#D4E8D1',
        
        # New aesthetic additions
        'gradient_teal': '#2D936C',
        'gradient_blue': '#4A8BCB',
        'gradient_coral': '#FF7B6B',
        'gradient_lavender': '#9C89B8',
        'gradient_gold': '#FFD166',
        'gradient_mint': '#A8E6CF',
        'gradient_sky': '#89C2D9',
        'gradient_rose': '#FF8BA7',
        'gradient_sage': '#88B04B',
        
        # Transparent/empty (use white instead of empty string)
        'transparent': '#FFFFFF'  # Use white as transparent background
    }
    
    # REDUCED FONT SIZES FOR LAPTOP SCREEN
    FONTS = {
        'title': ('Poppins', 18, 'bold'),  # Reduced from 24
        'subtitle': ('Poppins', 11, 'medium'),  # Reduced from 14
        'heading': ('Segoe UI', 14, 'bold'),  # Reduced from 18
        'subheading': ('Segoe UI', 11, 'bold'),  # Reduced from 14
        'body': ('Segoe UI', 10),  # Reduced from 11
        'caption': ('Segoe UI', 9),  # Reduced from 10
        'small': ('Segoe UI', 8),  # Reduced from 9
        'mono': ('Consolas', 9),  # Reduced from 10
        'icon': ('Segoe UI Emoji', 12),  # Reduced from 14
        'button': ('Segoe UI', 10, 'bold')  # Reduced from 11
    }
    
    # REDUCED PADDING FOR LAPTOP SCREEN
    PADDING = {
        'xs': 3,  # Reduced from 4
        'small': 6,  # Reduced from 8
        'medium': 9,  # Reduced from 12
        'large': 12,  # Reduced from 16
        'xl': 15,  # Reduced from 20
        'xxl': 18  # Reduced from 24
    }
    
    BORDER_RADIUS = {
        'small': 6,  # Reduced from 8
        'medium': 9,  # Reduced from 12
        'large': 12,  # Reduced from 16
        'xl': 15,  # Reduced from 20
        'pill': 18,  # Reduced from 24
        'circle': 40  # Reduced from 50
    }
    
    SHADOW = {
        'small': '0 1px 4px rgba(45, 147, 108, 0.1)',  # Reduced
        'medium': '0 2px 6px rgba(45, 147, 108, 0.15)',  # Reduced
        'large': '0 4px 12px rgba(45, 147, 108, 0.2)',  # Reduced
        'xlarge': '0 6px 16px rgba(45, 147, 108, 0.25)'  # Reduced
    }


# ============================================
# AUDIO MANAGER
# ============================================
class AudioManager:
    """Manages text-to-speech functionality"""
    
    def __init__(self):
        self.current_language = "english"
        self.is_speaking = False
        
    def speak_text(self, text: str, language: str = "english"):
        """Convert text to speech and play it"""
        try:
            self.is_speaking = True
            self.current_language = language
            
            with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as temp_file:
                temp_path = temp_file.name
            
            tts = gtts.gTTS(text=text, lang='ur' if language == 'urdu' else 'en')
            tts.save(temp_path)
            
            pygame.mixer.music.load(temp_path)
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            
            pygame.mixer.music.unload()
            os.unlink(temp_path)
            
        except Exception as e:
            print(f"Audio error: {e}")
            messagebox.showwarning("Audio Error", "Could not play audio.")
        finally:
            self.is_speaking = False
    
    def stop_speech(self):
        """Stop current speech"""
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
        self.is_speaking = False


# ============================================
# CUSTOM WIDGETS (MOVED UP BEFORE DISEASEDETAILPANEL)
# ============================================
class ModernButton(tk.Button):
    """Modern styled button with aesthetic colors"""
    
    def __init__(self, parent, **kwargs):
        style_config = {
            'bg': kwargs.pop('bg', StyleConfig.COLORS['primary']),
            'fg': kwargs.pop('fg', StyleConfig.COLORS['text_on_primary']),
            'font': kwargs.pop('font', StyleConfig.FONTS['button']),
            'relief': kwargs.pop('relief', 'flat'),
            'borderwidth': kwargs.pop('borderwidth', 0),
            'cursor': kwargs.pop('cursor', 'hand2'),
            'activebackground': kwargs.pop('activebackground', StyleConfig.COLORS['primary_dark']),
            'activeforeground': kwargs.pop('activeforeground', StyleConfig.COLORS['text_on_primary']),
            'padx': kwargs.pop('padx', StyleConfig.PADDING['medium']),
            'pady': kwargs.pop('pady', StyleConfig.PADDING['small']),
        }
        
        style_config.update(kwargs)
        super().__init__(parent, **style_config)
        
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)
    
    def on_enter(self, e):
        self.config(bg=StyleConfig.COLORS['primary_light'])
    
    def on_leave(self, e):
        self.config(bg=StyleConfig.COLORS['primary'])
    
    def on_click(self, e):
        self.config(bg=StyleConfig.COLORS['primary_dark'])
        self.after(100, lambda: self.config(bg=StyleConfig.COLORS['primary']))


class ModernFrame(tk.Frame):
    """Modern styled frame with rounded corners"""
    
    def __init__(self, parent, **kwargs):
        style_config = {
            'bg': kwargs.pop('bg', StyleConfig.COLORS['surface']),
            'highlightbackground': kwargs.pop('highlightbackground', StyleConfig.COLORS['surface_border']),
            'highlightthickness': kwargs.pop('highlightthickness', 1),
            'relief': kwargs.pop('relief', 'flat'),
        }
        style_config.update(kwargs)
        super().__init__(parent, **style_config)


class CardFrame(tk.Frame):
    """Card styled frame with shadow effect"""
    
    def __init__(self, parent, **kwargs):
        style_config = {
            'bg': kwargs.pop('bg', StyleConfig.COLORS['background']),
            'relief': kwargs.pop('relief', 'flat'),
            'borderwidth': kwargs.pop('borderwidth', 0),
        }
        style_config.update(kwargs)
        super().__init__(parent, **style_config)
        
        # Create shadow effect using a border frame
        self.shadow_frame = tk.Frame(
            self,
            bg=StyleConfig.COLORS['card_shadow'],
            padx=1,
            pady=1
        )
        self.shadow_frame.pack(fill='both', expand=True)
        
        self.content_frame = tk.Frame(
            self.shadow_frame,
            bg=StyleConfig.COLORS['surface'],
            padx=StyleConfig.PADDING['medium'],
            pady=StyleConfig.PADDING['medium']
        )
        self.content_frame.pack(fill='both', expand=True)
    
    def pack(self, **kwargs):
        kwargs['padx'] = kwargs.get('padx', StyleConfig.PADDING['small'])
        kwargs['pady'] = kwargs.get('pady', StyleConfig.PADDING['small'])
        super().pack(**kwargs)


# ============================================
# PROGRESS CIRCLE WIDGET
# ============================================
class ProgressCircle(tk.Canvas):
    """Circular progress indicator with aesthetic design"""
    
    def __init__(self, parent, size=80, thickness=8):  # Reduced from 100, 10
        super().__init__(parent, width=size, height=size, 
                        bg=StyleConfig.COLORS['surface'], 
                        highlightthickness=0)
        self.size = size
        self.thickness = thickness
        self.center = size // 2
        self.radius = (size - thickness) // 2 - 2
        self.progress = 0
        self.draw_background()
    
    def draw_background(self):
        """Draw background circle"""
        self.delete("all")
        self.create_oval(
            self.center - self.radius,
            self.center - self.radius,
            self.center + self.radius,
            self.center + self.radius,
            outline=StyleConfig.COLORS['background_dark'],
            width=self.thickness
        )
    
    def set_progress(self, progress):
        """Set progress (0-100)"""
        self.progress = max(0, min(100, progress))
        self.draw_progress()
    
    def draw_progress(self):
        """Draw progress arc"""
        self.draw_background()
        
        if self.progress > 85:
            color = StyleConfig.COLORS['success']
        elif self.progress > 70:
            color = StyleConfig.COLORS['warning']
        else:
            color = StyleConfig.COLORS['error']
        
        angle = (self.progress / 100) * 360
        self.create_arc(
            self.center - self.radius,
            self.center - self.radius,
            self.center + self.radius,
            self.center + self.radius,
            start=90,
            extent=-angle,
            outline=color,
            width=self.thickness,
            style="arc"
        )
        
        self.create_text(
            self.center,
            self.center,
            text=f"{int(self.progress)}%",
            font=('Poppins', 10, 'bold'),  # Reduced from 12
            fill=StyleConfig.COLORS['text_primary']
        )


# ============================================
# DISEASE DETAIL PANEL (NOW AFTER CARDFRAME DEFINITION)
# ============================================
class DiseaseDetailPanel(CardFrame):
    """Panel for displaying disease details with audio options"""
    
    def __init__(self, parent, disease_info: DiseaseInfo, audio_manager: AudioManager):
        super().__init__(parent)
        self.disease_info = disease_info
        self.audio_manager = audio_manager
        self.current_language = "english"
        self.setup_panel()
    
    def setup_panel(self):
        """Setup disease detail panel"""
        # Title
        title_frame = tk.Frame(self.content_frame, bg=StyleConfig.COLORS['surface'])
        title_frame.pack(fill='x', pady=(0, StyleConfig.PADDING['medium']))  # Reduced padding
        
        tk.Label(
            title_frame,
            text="📋 Disease Details",
            font=StyleConfig.FONTS['heading'],  # Using smaller font
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary']
        ).pack(side='left')
        
        # Disease status badge
        status_bg = {
            'Healthy': StyleConfig.COLORS['success_light'],
            'Diseased': StyleConfig.COLORS['error_light'],
            'Invalid': StyleConfig.COLORS['warning_light']
        }.get(self.disease_info.status, StyleConfig.COLORS['info_light'])
        
        status_label = tk.Label(
            title_frame,
            text=f"  {self.disease_info.status}  ",
            font=StyleConfig.FONTS['caption'],  # Using smaller font
            bg=status_bg,
            fg=StyleConfig.COLORS['text_dark'],
            relief='flat'
        )
        status_label.pack(side='right', padx=(0, 8))  # Reduced padding
        
        # Language selector (ALWAYS show, even for "Not a Plant Leaf")
        lang_card = CardFrame(self.content_frame)
        lang_card.content_frame.config(padx=StyleConfig.PADDING['small'],  # Reduced padding
                                      pady=StyleConfig.PADDING['small'])  # Reduced padding
        lang_card.pack(fill='x', pady=(0, StyleConfig.PADDING['small']))  # Reduced padding
        
        tk.Label(
            lang_card.content_frame,
            text="🌐 Select Language:",
            font=StyleConfig.FONTS['body'],  # Using smaller font
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_secondary']
        ).pack(side='left', padx=(0, 8))  # Reduced padding
        
        self.lang_var = tk.StringVar(value="english")
        
        # Language buttons
        lang_button_frame = tk.Frame(lang_card.content_frame, bg=StyleConfig.COLORS['surface'])
        lang_button_frame.pack(side='left')
        
        english_btn = ModernButton(
            lang_button_frame,
            text="English",
            bg=StyleConfig.COLORS['info'] if self.current_language == "english" else StyleConfig.COLORS['surface'],
            fg='white' if self.current_language == "english" else StyleConfig.COLORS['text_primary'],
            command=lambda: self.set_language("english"),
            padx=12,  # Reduced from 15
            pady=3    # Reduced from 4
        )
        english_btn.pack(side='left', padx=(0, 8))  # Reduced padding
        
        urdu_btn = ModernButton(
            lang_button_frame,
            text="Urdu",
            bg=StyleConfig.COLORS['info'] if self.current_language == "urdu" else StyleConfig.COLORS['surface'],
            fg='white' if self.current_language == "urdu" else StyleConfig.COLORS['text_primary'],
            command=lambda: self.set_language("urdu"),
            padx=12,  # Reduced from 15
            pady=3    # Reduced from 4
        )
        urdu_btn.pack(side='left')
        
        # Audio section (ALWAYS show, even for "Not a Plant Leaf")
        audio_card = CardFrame(self.content_frame)
        audio_card.content_frame.config(padx=StyleConfig.PADDING['small'],  # Reduced padding
                                       pady=StyleConfig.PADDING['small'])  # Reduced padding
        audio_card.pack(fill='x', pady=(0, StyleConfig.PADDING['small']))  # Reduced padding
        
        tk.Label(
            audio_card.content_frame,
            text="🔊 Audio Guides:",
            font=StyleConfig.FONTS['body'],  # Using smaller font
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_secondary']
        ).pack(anchor='w', pady=(0, 6))  # Reduced padding
        
        # Audio buttons in grid
        audio_grid = tk.Frame(audio_card.content_frame, bg=StyleConfig.COLORS['surface'])
        audio_grid.pack(fill='x')
        
        # Different button labels for "Not a Plant Leaf" vs actual diseases
        if self.disease_info.key == "Not a Plant Leaf":
            symptoms_text = "🎧 Image Analysis"
            treatment_text = "🎧 Upload Tips"
            prevention_text = "🎧 Best Practices"
        else:
            symptoms_text = "🎧 Symptoms"
            treatment_text = "🎧 Treatment"
            prevention_text = "🎧 Prevention"
        
        self.symptoms_btn = ModernButton(
            audio_grid,
            text=symptoms_text,
            bg=StyleConfig.COLORS['info'],
            fg='white',
            command=self.speak_symptoms,
            padx=15,  # Reduced from 20
            pady=6    # Reduced from 8
        )
        self.symptoms_btn.grid(row=0, column=0, padx=(0, 8), sticky='ew', pady=(0, 8))  # Reduced padding
        
        self.treatment_btn = ModernButton(
            audio_grid,
            text=treatment_text,
            bg=StyleConfig.COLORS['warning'],
            fg='white',
            command=self.speak_treatment,
            padx=15,  # Reduced from 20
            pady=6    # Reduced from 8
        )
        self.treatment_btn.grid(row=0, column=1, padx=(0, 8), sticky='ew', pady=(0, 8))  # Reduced padding
        
        self.prevention_btn = ModernButton(
            audio_grid,
            text=prevention_text,
            bg=StyleConfig.COLORS['success'],
            fg='white',
            command=self.speak_prevention,
            padx=15,  # Reduced from 20
            pady=6    # Reduced from 8
        )
        self.prevention_btn.grid(row=0, column=2, sticky='ew', pady=(0, 8))  # Reduced padding
        
        # Configure grid weights
        audio_grid.columnconfigure(0, weight=1)
        audio_grid.columnconfigure(1, weight=1)
        audio_grid.columnconfigure(2, weight=1)
        
        # Stop button
        stop_frame = tk.Frame(audio_card.content_frame, bg=StyleConfig.COLORS['surface'])
        stop_frame.pack(fill='x', pady=(6, 0))  # Reduced padding
        
        self.stop_btn = ModernButton(
            stop_frame,
            text="⏹️ Stop Audio",
            bg=StyleConfig.COLORS['error'],
            fg='white',
            command=self.stop_audio,
            padx=15,  # Reduced from 20
            pady=4    # Reduced from 6
        )
        self.stop_btn.pack(side='right')
        
        # Text display
        text_card = CardFrame(self.content_frame)
        text_card.content_frame.config(padx=StyleConfig.PADDING['small'],  # Reduced padding
                                      pady=StyleConfig.PADDING['small'])  # Reduced padding
        text_card.pack(fill='both', expand=True)
        
        self.text_area = scrolledtext.ScrolledText(
            text_card.content_frame,
            wrap=tk.WORD,
            font=StyleConfig.FONTS['body'],  # Using smaller font
            bg=StyleConfig.COLORS['surface_light'],
            fg=StyleConfig.COLORS['text_dark'],
            height=10,  # Reduced from 12
            padx=8,     # Reduced from 10
            pady=8,     # Reduced from 10
            relief='flat'
        )
        self.text_area.pack(fill='both', expand=True)
        self.text_area.config(state='normal')
        
        self.update_display()
    
    def set_language(self, language):
        """Set language"""
        self.current_language = language
        self.update_display()
    
    def update_display(self):
        """Update the text display"""
        self.text_area.config(state='normal')
        self.text_area.delete(1.0, tk.END)
        
        if self.disease_info.key == "Not a Plant Leaf":
            # Special display for non-plant images
            if self.current_language == "urdu":
                content = f"""
📝 تصویر کی تفصیلات:

⚠️ نتیجہ: یہ تصویر پودے کے پتے کی نہیں لگتی
📊 حالت: غیر موزوں
🔍 وجہ: تصویر پودے کے پتے کی خصوصیات نہیں رکھتی

🖼️ آپ نے کیا اپ لوڈ کیا:
• یہ تصویر پودے کے پتے کی نہیں لگتی
• ہو سکتا ہے کوئی اور چیز ہو

✅ درست استعمال:
• صرف پودے کے پتوں کی تصاویر اپ لوڈ کریں
• واضح اور روشن تصاویر استعمال کریں
• پتے کو تصویر کے مرکز میں رکھیں

📸 تجاویز:
• ٹماٹر کے پتے کی واضح تصویر لیں
• کافی روشنی میں تصویر لیں
• پس منظر سادہ ہونا چاہیے
"""
            else:
                content = f"""
📝 Image Details:

⚠️ Result: This does not appear to be a plant leaf
📊 Status: Invalid
🔍 Reason: Image does not have plant leaf characteristics

🖼️ What you uploaded:
• This image does not appear to be a plant leaf
• It might be something else

✅ Correct Usage:
• Upload only plant leaf images
• Use clear and bright images
• Center the leaf in the image

📸 Tips for better results:
• Take clear picture of tomato leaf
• Ensure good lighting
• Use plain background
"""
        elif self.current_language == "urdu":
            content = f"""
📝 بیماری کی تفصیلات:

🌿 نام: {self.disease_info.urdu_name}
📊 حالت: {self.disease_info.status}
⚠️ شدت: {self.disease_info.severity}

🔍 علامات:
{self.disease_info.symptoms_urdu}

💊 علاج:
{self.disease_info.treatment_urdu}

🛡️ احتیاطی تدابیر:
{self.disease_info.prevention_urdu}
"""
        else:
            content = f"""
📝 Disease Details:

🌿 Name: {self.disease_info.english_name}
📊 Status: {self.disease_info.status}
⚠️ Severity: {self.disease_info.severity}

🔍 Symptoms:
{self.disease_info.symptoms_english}

💊 Treatment:
{self.disease_info.treatment_english}

🛡️ Prevention:
{self.disease_info.prevention_english}
"""
        
        self.text_area.insert(1.0, content)
        self.text_area.config(state='disabled')
    
    def speak_symptoms(self):
        """Speak symptoms or image analysis"""
        if self.current_language == "urdu":
            if self.disease_info.key == "Not a Plant Leaf":
                text = "یہ تصویر پودے کے پتے کی نہیں لگتی۔ تصویر پودے کے پتے کی خصوصیات نہیں رکھتی۔ براہ کرم صرف پودے کے پتوں کی واضح تصاویر اپ لوڈ کریں۔"
            else:
                text = f"{self.disease_info.urdu_name} کی علامات: {self.disease_info.symptoms_urdu}"
        else:
            if self.disease_info.key == "Not a Plant Leaf":
                text = "This image does not appear to be a plant leaf. The image does not have plant leaf characteristics. Please upload only clear images of plant leaves."
            else:
                text = f"Symptoms of {self.disease_info.english_name}: {self.disease_info.symptoms_english}"
        
        threading.Thread(target=self.audio_manager.speak_text, 
                        args=(text, self.current_language), 
                        daemon=True).start()
    
    def speak_treatment(self):
        """Speak treatment or upload tips"""
        if self.current_language == "urdu":
            if self.disease_info.key == "Not a Plant Leaf":
                text = "درست تصویر اپ لوڈ کرنے کے لیے: صرف پودے کے پتوں کی واضح تصاویر استعمال کریں، کافی روشنی میں تصویر لیں، اور پس منظر سادہ رکھیں۔"
            else:
                text = f"{self.disease_info.urdu_name} کا علاج: {self.disease_info.treatment_urdu}"
        else:
            if self.disease_info.key == "Not a Plant Leaf":
                text = "For proper image upload: Use only clear images of plant leaves, take pictures in good lighting, and keep the background plain."
            else:
                text = f"Treatment for {self.disease_info.english_name}: {self.disease_info.treatment_english}"
        
        threading.Thread(target=self.audio_manager.speak_text, 
                        args=(text, self.current_language), 
                        daemon=True).start()
    
    def speak_prevention(self):
        """Speak prevention or best practices"""
        if self.current_language == "urdu":
            if self.disease_info.key == "Not a Plant Leaf":
                text = "بہترین نتائج کے لیے: ٹماٹر کے پتے کی واضح تصویر لیں، پتے کو تصویر کے مرکز میں رکھیں، اور کافی روشنی میں تصویر لیں۔"
            else:
                text = f"{self.disease_info.urdu_name} سے بچاؤ: {self.disease_info.prevention_urdu}"
        else:
            if self.disease_info.key == "Not a Plant Leaf":
                text = "For best results: Take clear picture of tomato leaf, center the leaf in the image, and ensure good lighting."
            else:
                text = f"Prevention of {self.disease_info.english_name}: {self.disease_info.prevention_english}"
        
        threading.Thread(target=self.audio_manager.speak_text, 
                        args=(text, self.current_language), 
                        daemon=True).start()
    
    def stop_audio(self):
        """Stop current audio"""
        self.audio_manager.stop_speech()


# ============================================
# DISEASE DATABASE
# ============================================
class DiseaseDatabase:
    """Database of plant diseases"""
    
    def __init__(self):
        self.diseases = self._load_diseases()
    
    def _load_diseases(self) -> Dict[str, DiseaseInfo]:
        """Load disease information"""
        return {
            'TYLCV': DiseaseInfo(
                key='TYLCV',
                urdu_name='ٹماٹر یلو کرل وائرس',
                english_name='Tomato Yellow Leaf Curl Virus',
                symptoms_urdu='پتوں کا اوپر کی طرف مڑنا اور پیلا پڑنا',
                treatment_urdu='کیڑے مار ادویات کا استعمال',
                prevention_urdu='مزاحم اقسام کا استعمال',
                symptoms_english='Leaves curling upward and turning yellow',
                treatment_english='Use insecticides to control whiteflies',
                prevention_english='Use resistant varieties',
                status='Diseased',
                severity='High',
                color=StyleConfig.COLORS['error']
            ),
            'Early Blight': DiseaseInfo(
                key='Early Blight',
                urdu_name='ٹماٹر ارلی بلائٹ',
                english_name='Tomato Early Blight',
                symptoms_urdu='پتوں پر گہرے بھورے دھبے',
                treatment_urdu='فنگسائیڈ سپرے کریں',
                prevention_urdu='پودوں کے درمیان مناسب فاصلہ',
                symptoms_english='Dark brown spots on leaves',
                treatment_english='Spray fungicides',
                prevention_english='Proper plant spacing',
                status='Diseased',
                severity='Medium',
                color=StyleConfig.COLORS['warning']
            ),
            'Late Blight': DiseaseInfo(
                key='Late Blight',
                urdu_name='ٹماٹر لیٹ بلائٹ',
                english_name='Tomato Late Blight',
                symptoms_urdu='پانی سے بھرے دھبے',
                treatment_urdu='فوری طور پر fungicide سپرے کریں',
                prevention_urdu='ہوا کی گردش کو بہتر بنائیں',
                symptoms_english='Water-soaked spots on leaves',
                treatment_english='Apply fungicide immediately',
                prevention_english='Improve air circulation',
                status='Diseased',
                severity='High',
                color=StyleConfig.COLORS['error']
            ),
            'Healthy': DiseaseInfo(
                key='Healthy',
                urdu_name='صحت مند ٹماٹر',
                english_name='Healthy Tomato',
                symptoms_urdu='پتے ہرے اور تازہ',
                treatment_urdu='کسی علاج کی ضرورت نہیں',
                prevention_urdu='مناسب پانی',
                symptoms_english='Leaves green and fresh',
                treatment_english='No treatment needed',
                prevention_english='Proper watering',
                status='Healthy',
                severity='None',
                color=StyleConfig.COLORS['success']
            ),
            'Not a Plant Leaf': DiseaseInfo(
                key='Not a Plant Leaf',
                urdu_name='پودے کا پتہ نہیں',
                english_name='Not a Plant Leaf',
                symptoms_urdu='یہ تصویر پودے کے پتے کی نہیں لگتی',
                treatment_urdu='پودے کے پتے کی واضح تصویر اپ لوڈ کریں',
                prevention_urdu='تصویر لیتے وقت پتے کو مرکز میں رکھیں',
                symptoms_english='This image does not appear to be a plant leaf',
                treatment_english='Upload a clear image of a plant leaf',
                prevention_english='When taking pictures, center the leaf',
                status='Invalid',
                severity='None',
                color=StyleConfig.COLORS['invalid']
            )
        }
    
    def get_disease(self, key: str) -> Optional[DiseaseInfo]:
        """Get disease by key"""
        return self.diseases.get(key, self.diseases['Not a Plant Leaf'])


# ============================================
# CHATBOT GUI CLASS
# ============================================
class PlantChatbotGUI:
    """Chatbot GUI for plant disease assistance"""
    
    def __init__(self, parent):
        self.parent = parent
        self.build_ui()
    
    def build_ui(self):
        """Build chatbot UI"""
        # Main container with padding
        main_frame = tk.Frame(self.parent, bg=StyleConfig.COLORS['background'])
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Header
        header_frame = tk.Frame(main_frame, bg=StyleConfig.COLORS['primary'])
        header_frame.pack(fill='x', pady=(0, 10))
        
        tk.Label(
            header_frame,
            text="🤖 Plant Disease AI Assistant",
            font=('Segoe UI', 14, 'bold'),
            bg=StyleConfig.COLORS['primary'],
            fg='white',
            pady=12
        ).pack(fill='x')
        
        # Chat area container
        chat_container = CardFrame(main_frame)
        chat_container.pack(fill='both', expand=True, pady=(0, 10))
        
        # Create canvas and scrollbar for chat
        self.canvas = tk.Canvas(chat_container.content_frame, 
                               bg=StyleConfig.COLORS['surface_light'],
                               highlightthickness=0)
        self.chat_frame = tk.Frame(self.canvas, bg=StyleConfig.COLORS['surface_light'])
        
        scrollbar = ttk.Scrollbar(chat_container.content_frame, 
                                 orient="vertical", 
                                 command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(fill="both", expand=True)
        
        self.canvas.create_window((0, 0), window=self.chat_frame, anchor="nw")
        self.chat_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        # Input area
        input_frame = tk.Frame(main_frame, 
                              bg=StyleConfig.COLORS['surface_dark'],
                              padx=10, 
                              pady=10)
        input_frame.pack(fill='x')
        
        self.entry = tk.Entry(input_frame, 
                             font=StyleConfig.FONTS['body'],
                             bg=StyleConfig.COLORS['surface'],
                             fg=StyleConfig.COLORS['text_primary'],
                             relief='flat',
                             insertbackground=StyleConfig.COLORS['primary'],
                             width=40)
        self.entry.pack(side='left', fill='x', expand=True, ipady=6, padx=(0, 10))
        self.entry.bind("<Return>", self.send_message)
        
        send_btn = ModernButton(
            input_frame,
            text="Send",
            bg=StyleConfig.COLORS['primary'],
            fg='white',
            font=StyleConfig.FONTS['button'],
            command=self.send_message,
            padx=20,
            pady=6
        )
        send_btn.pack(side='right')
        
        # Initial bot message
        self.add_bot_message(
            "Hello! 🌱\nDescribe plant symptoms or ask about diseases, causes, or treatments.\n\nExamples:\n• My tomato leaves are turning yellow\n• How to treat early blight?\n• What causes leaf curling?"
        )
    
    def add_user_message(self, text):
        """Add user message bubble"""
        bubble_frame = tk.Frame(self.chat_frame, bg=StyleConfig.COLORS['surface_light'])
        bubble_frame.pack(anchor='e', pady=5, padx=10, fill='x')
        
        # Bubble with shadow effect
        bubble = tk.Label(
            bubble_frame,
            text=text,
            bg=StyleConfig.COLORS['chat_user_bg'],
            fg=StyleConfig.COLORS['text_dark'],
            font=StyleConfig.FONTS['body'],
            wraplength=350,
            justify='left',
            padx=12,
            pady=8,
            relief='flat',
            borderwidth=0
        )
        bubble.pack(anchor='e')
        
        # Time stamp
        time_label = tk.Label(
            bubble_frame,
            text=datetime.now().strftime("%H:%M"),
            font=StyleConfig.FONTS['small'],
            bg=StyleConfig.COLORS['surface_light'],
            fg=StyleConfig.COLORS['chat_time']
        )
        time_label.pack(anchor='e', pady=(2, 0))
        
        self.scroll_to_bottom()
    
    def add_bot_message(self, text):
        """Add bot message bubble"""
        bubble_frame = tk.Frame(self.chat_frame, bg=StyleConfig.COLORS['surface_light'])
        bubble_frame.pack(anchor='w', pady=5, padx=10, fill='x')
        
        # Bot icon
        icon_label = tk.Label(
            bubble_frame,
            text="🤖",
            font=('Segoe UI Emoji', 12),
            bg=StyleConfig.COLORS['surface_light'],
            fg=StyleConfig.COLORS['primary']
        )
        icon_label.pack(side='left', padx=(0, 5))
        
        # Bubble with shadow effect
        bubble = tk.Label(
            bubble_frame,
            text=text,
            bg=StyleConfig.COLORS['chat_ai_bg'],
            fg=StyleConfig.COLORS['text_dark'],
            font=StyleConfig.FONTS['body'],
            wraplength=350,
            justify='left',
            padx=12,
            pady=8,
            relief='flat',
            borderwidth=0
        )
        bubble.pack(side='left', anchor='w')
        
        # Time stamp
        time_frame = tk.Frame(bubble_frame, bg=StyleConfig.COLORS['surface_light'])
        time_frame.pack(side='left', fill='both', expand=True)
        
        time_label = tk.Label(
            time_frame,
            text=datetime.now().strftime("%H:%M"),
            font=StyleConfig.FONTS['small'],
            bg=StyleConfig.COLORS['surface_light'],
            fg=StyleConfig.COLORS['chat_time']
        )
        time_label.pack(anchor='w', padx=(5, 0), pady=(2, 0))
        
        self.scroll_to_bottom()
    
    def scroll_to_bottom(self):
        """Scroll chat to bottom"""
        self.canvas.update_idletasks()
        self.canvas.yview_moveto(1.0)
    
    def send_message(self, event=None):
        """Send message to AI"""
        user_text = self.entry.get().strip()
        if not user_text:
            return
        
        self.entry.delete(0, tk.END)
        self.add_user_message(user_text)
        
        # Get AI reply in a separate thread
        threading.Thread(target=self.get_ai_response, args=(user_text,), daemon=True).start()
    
    def get_ai_response(self, user_text):
        """Get AI response"""
        reply = ask_ai(user_text)
        # Update UI in main thread
        self.parent.after(0, lambda: self.add_bot_message(reply))


# ============================================
# MAIN GUI WITH TABS (Adjusted for laptop)
# ============================================
class PlantDiseaseDetectorApp:
    """Main application class with modern tabbed interface"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🌿 PhytoDetect AI - Advanced Plant Disease Detection System")
        self.root.geometry("1200x700")  # Reduced from 1400x900
        
        # Make window resizable
        self.root.minsize(1000, 600)
        
        self.root.configure(bg=StyleConfig.COLORS['background'])
        
        # Center the window
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
        
        # Initialize components
        self.config_manager = ConfigManager()
        self.disease_db = DiseaseDatabase()
        self.ml_models = RealMLModels()
        self.audio_manager = AudioManager()
        
        self.current_image_path = None
        self.is_analyzing = False
        self.current_disease_info = None
        self.current_ensemble_result = None
        
        # Setup GUI
        self.setup_styles()
        self.setup_header()
        self.setup_tab_control()
        self.setup_status_bar()
        
        # Check ML models
        self.check_ml_models()
    
    def setup_styles(self):
        """Setup ttk styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure Notebook (tabs) style
        style.configure('Custom.TNotebook', 
                       background=StyleConfig.COLORS['background'],
                       borderwidth=0)
        style.configure('Custom.TNotebook.Tab', 
                       background=StyleConfig.COLORS['tab_inactive'],
                       foreground=StyleConfig.COLORS['text_primary'],
                       padding=[20, 10],
                       font=StyleConfig.FONTS['subheading'],
                       borderwidth=0,
                       focusthickness=0,
                       focuscolor='none')
        style.map('Custom.TNotebook.Tab',
                 background=[('selected', StyleConfig.COLORS['tab_active']),
                           ('active', StyleConfig.COLORS['hover'])],
                 foreground=[('selected', 'white'),
                           ('active', StyleConfig.COLORS['text_primary'])])
        
        # Configure scrollbar
        style.configure("Vertical.TScrollbar",
                       background=StyleConfig.COLORS['surface_border'],
                       darkcolor=StyleConfig.COLORS['surface_border'],
                       lightcolor=StyleConfig.COLORS['surface_border'],
                       troughcolor=StyleConfig.COLORS['background_dark'],
                       bordercolor=StyleConfig.COLORS['surface_border'],
                       arrowcolor=StyleConfig.COLORS['text_primary'],
                       gripcount=0)
    
    def setup_header(self):
        """Setup header with aesthetic gradient effect"""
        header = tk.Frame(self.root, height=90, bg=StyleConfig.COLORS['primary'])  # Reduced from 120
        header.pack(fill='x', pady=(0, 4))  # Reduced padding
        
        # Content on top of gradient
        content_frame = tk.Frame(header, bg=StyleConfig.COLORS['primary'])
        content_frame.place(relx=0.5, rely=0.5, anchor='center', width=1200, height=90)  # Reduced width
        
        # Left side: Logo and title
        left_frame = tk.Frame(content_frame, bg=StyleConfig.COLORS['primary'])
        left_frame.pack(side='left', padx=StyleConfig.PADDING['xl'])  # Reduced padding
        
        # Logo
        logo_label = tk.Label(
            left_frame,
            text="🌿",
            font=('Segoe UI Emoji', 36),  # Reduced from 48
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        )
        logo_label.pack(side='left', padx=(0, 15))  # Reduced padding
        
        # Title
        title_frame = tk.Frame(left_frame, bg=StyleConfig.COLORS['primary'])
        title_frame.pack(side='left')
        
        main_title = tk.Label(
            title_frame,
            text="PhytoDetect AI",
            font=('Poppins', 24, 'bold'),  # Reduced from 32
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        )
        main_title.pack(anchor='w')
        
        subtitle = tk.Label(
            title_frame,
            text="5 Algorithm Ensemble | Audio Guides | AI Chatbot",
            font=('Poppins', 10),  # Reduced from 12
            bg=StyleConfig.COLORS['primary'],
            fg=StyleConfig.COLORS['text_light']
        )
        subtitle.pack(anchor='w')
        
        # Right side: Status indicators
        right_frame = tk.Frame(content_frame, bg=StyleConfig.COLORS['primary'])
        right_frame.pack(side='right', padx=StyleConfig.PADDING['xl'])  # Reduced padding
        
        # Status indicators
        status_frame = tk.Frame(right_frame, bg=StyleConfig.COLORS['primary'])
        status_frame.pack(side='right', padx=(0, 20))  # Reduced padding
        
        # ML Status
        ml_frame = tk.Frame(status_frame, bg=StyleConfig.COLORS['primary'])
        ml_frame.pack(side='left', padx=(0, 15))  # Reduced padding
        
        self.ml_status = tk.Label(
            ml_frame,
            text="●",
            font=('Arial', 14),  # Reduced from 16
            bg=StyleConfig.COLORS['primary'],
            fg='#4CAF50' if self.ml_models.is_trained else '#FF6B6B'
        )
        self.ml_status.pack(side='left', padx=(0, 6))  # Reduced padding
        
        tk.Label(
            ml_frame,
            text="ML Ready" if self.ml_models.is_trained else "Train ML",
            font=StyleConfig.FONTS['caption'],  # Using smaller font
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        ).pack(side='left')
        
        # Audio Status
        audio_frame = tk.Frame(status_frame, bg=StyleConfig.COLORS['primary'])
        audio_frame.pack(side='left')
        
        self.audio_status = tk.Label(
            audio_frame,
            text="●",
            font=('Arial', 14),  # Reduced from 16
            bg=StyleConfig.COLORS['primary'],
            fg='#4CAF50'
        )
        self.audio_status.pack(side='left', padx=(0, 6))  # Reduced padding
        
        tk.Label(
            audio_frame,
            text="Audio Ready",
            font=StyleConfig.FONTS['caption'],  # Using smaller font
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        ).pack(side='left')
        
        # Settings button
        settings_btn = ModernButton(
            right_frame,
            text="⚙️ Settings",
            bg=StyleConfig.COLORS['accent'],
            fg='white',
            command=self.open_settings,
            padx=20,  # Reduced from 25
            pady=6,   # Reduced from 8
            font=('Segoe UI', 10, 'bold')  # Reduced from 11
        )
        settings_btn.pack(side='left')
    
    def setup_tab_control(self):
        """Setup tab control for different sections"""
        # Create notebook (tab control)
        self.notebook = ttk.Notebook(self.root, style='Custom.TNotebook')
        self.notebook.pack(fill='both', expand=True, padx=20, pady=(0, 10))
        
        # Create tabs (added chatbot tab)
        self.upload_tab = tk.Frame(self.notebook, bg=StyleConfig.COLORS['background'])
        self.analysis_tab = tk.Frame(self.notebook, bg=StyleConfig.COLORS['background'])
        self.details_tab = tk.Frame(self.notebook, bg=StyleConfig.COLORS['background'])
        self.chatbot_tab = tk.Frame(self.notebook, bg=StyleConfig.COLORS['background'])
        self.settings_tab = tk.Frame(self.notebook, bg=StyleConfig.COLORS['background'])
        
        # Add tabs to notebook (now 5 tabs with chatbot)
        self.notebook.add(self.upload_tab, text='📁 Upload Leaf')
        self.notebook.add(self.analysis_tab, text='📊 Analysis Results')
        self.notebook.add(self.details_tab, text='📋 Disease Details')
        self.notebook.add(self.chatbot_tab, text='💬 AI Chatbot')
        self.notebook.add(self.settings_tab, text='⚙️ Settings')
        
        # Setup each tab
        self.setup_upload_tab()
        self.setup_analysis_tab()
        self.setup_details_tab()
        self.setup_chatbot_tab()
        self.setup_settings_tab()
        
        # Bind tab change event
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)
    
    def setup_upload_tab(self):
        """Setup upload tab with aesthetic design"""
        # Main container
        main_container = tk.PanedWindow(self.upload_tab, orient=tk.HORIZONTAL, 
                                       bg=StyleConfig.COLORS['background'],
                                       sashwidth=3,  # Reduced from 4
                                       sashrelief='raised',
                                       sashpad=3)  # Reduced from 4
        main_container.pack(fill='both', expand=True, padx=8, pady=8)  # Reduced padding
        
        # Left side: Image upload
        left_frame = ModernFrame(main_container)
        main_container.add(left_frame, width=450)  # Reduced from 500
        
        # Right side: ML Pipeline info
        right_frame = ModernFrame(main_container)
        main_container.add(right_frame, width=350)  # Reduced from 400
        
        # Left side content
        upload_card = CardFrame(left_frame)
        upload_card.pack(fill='both', expand=True, padx=8, pady=8)  # Reduced padding
        
        # Title with icon
        title_frame = tk.Frame(upload_card.content_frame, bg=StyleConfig.COLORS['surface'])
        title_frame.pack(fill='x', pady=(0, StyleConfig.PADDING['medium']))  # Reduced padding
        
        tk.Label(
            title_frame,
            text="📸",
            font=('Segoe UI Emoji', 20),  # Reduced from 24
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['primary']
        ).pack(side='left', padx=(0, 8))  # Reduced padding
        
        tk.Label(
            title_frame,
            text="Upload Plant Leaf Image",
            font=StyleConfig.FONTS['heading'],  # Using smaller font
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary']
        ).pack(side='left')
        
        # Image preview area
        preview_card = CardFrame(upload_card.content_frame)
        preview_card.content_frame.config(pady=StyleConfig.PADDING['medium'])  # Reduced padding
        preview_card.pack(fill='both', expand=True, pady=(0, StyleConfig.PADDING['medium']))  # Reduced padding
        
        self.preview_label = tk.Label(
            preview_card.content_frame,
            text="🖼️\nClick to Browse or Drag & Drop Image\n\n📱 Supported: JPG, PNG, JPEG\n💾 Max Size: 10MB",
            font=StyleConfig.FONTS['body'],  # Using smaller font
            bg=StyleConfig.COLORS['surface_light'],
            fg=StyleConfig.COLORS['text_secondary'],
            justify='center',
            padx=30,  # Reduced from 40
            pady=40,  # Reduced from 60
            cursor='hand2'
        )
        self.preview_label.pack(expand=True, fill='both')
        self.preview_label.bind("<Button-1>", lambda e: self.browse_image())
        
        # Buttons
        button_frame = tk.Frame(upload_card.content_frame, bg=StyleConfig.COLORS['surface'])
        button_frame.pack(fill='x', pady=(0, StyleConfig.PADDING['medium']))  # Reduced padding
        
        browse_btn = ModernButton(
            button_frame,
            text="📂 Browse Image",
            bg=StyleConfig.COLORS['primary'],
            fg='white',
            command=self.browse_image,
            padx=25,  # Reduced from 30
            pady=8    # Reduced from 10
        )
        browse_btn.pack(side='left', padx=(0, 8), fill='x', expand=True)  # Reduced padding
        
        clear_btn = ModernButton(
            button_frame,
            text="🗑️ Clear",
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary'],
            command=self.clear_image,
            padx=25,  # Reduced from 30
            pady=8    # Reduced from 10
        )
        clear_btn.pack(side='left', fill='x', expand=True)
        
        # Analyze button
        self.analyze_btn = ModernButton(
            upload_card.content_frame,
            text="🔍 Analyze with 5 Algorithms",
            bg=StyleConfig.COLORS['accent'],
            fg='white',
            command=self.analyze_image,
            font=StyleConfig.FONTS['subheading'],  # Using smaller font
            padx=30,  # Reduced from 40
            pady=10   # Reduced from 12
        )
        self.analyze_btn.pack(fill='x')
        
        # Right side: ML Pipeline
        info_card = CardFrame(right_frame)
        info_card.pack(fill='both', expand=True, padx=8, pady=8)  # Reduced padding
        
        # Title with icon
        info_title_frame = tk.Frame(info_card.content_frame, bg=StyleConfig.COLORS['surface'])
        info_title_frame.pack(fill='x', pady=(0, StyleConfig.PADDING['medium']))  # Reduced padding
        
        tk.Label(
            info_title_frame,
            text="🤖",
            font=('Segoe UI Emoji', 20),  # Reduced from 24
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['secondary']
        ).pack(side='left', padx=(0, 8))  # Reduced padding
        
        tk.Label(
            info_title_frame,
            text="Machine Learning Pipeline",
            font=StyleConfig.FONTS['heading'],  # Using smaller font
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary']
        ).pack(side='left')
        
        # Steps with aesthetic design
        steps = [
            ("1️⃣", "Data Collection", "Load images from dataset", StyleConfig.COLORS['gradient_teal']),
            ("2️⃣", "Data Preparation", "Extract features, scale, split", StyleConfig.COLORS['gradient_blue']),
            ("3️⃣", "Choose Models", "5 different algorithms", StyleConfig.COLORS['gradient_coral']),
            ("4️⃣", "Train Models", "Fit models to training data", StyleConfig.COLORS['gradient_lavender']),
            ("5️⃣", "Evaluate Models", "Cross-validation, accuracy scores", StyleConfig.COLORS['gradient_gold']),
            ("6️⃣", "Parameter Tuning", "Optimize hyperparameters", StyleConfig.COLORS['gradient_mint']),
            ("7️⃣", "Make Predictions", "Ensemble voting for final result", StyleConfig.COLORS['gradient_sage'])
        ]
        
        for icon, title, description, color in steps:
            step_frame = CardFrame(info_card.content_frame)
            step_frame.content_frame.config(padx=StyleConfig.PADDING['small'],  # Reduced padding
                                          pady=StyleConfig.PADDING['small'])  # Reduced padding
            step_frame.pack(fill='x', pady=(0, 8))  # Reduced padding
            
            left_side = tk.Frame(step_frame.content_frame, bg=StyleConfig.COLORS['surface'])
            left_side.pack(side='left', fill='y')
            
            # Icon in colored circle
            icon_circle = tk.Label(
                left_side,
                text=icon,
                font=('Segoe UI Emoji', 12),  # Reduced from 14
                bg=color,
                fg='white',
                padx=8,   # Reduced from 10
                pady=4    # Reduced from 6
            )
            icon_circle.pack()
            
            right_side = tk.Frame(step_frame.content_frame, bg=StyleConfig.COLORS['surface'])
            right_side.pack(side='left', fill='both', expand=True, padx=(12, 0))  # Reduced padding
            
            tk.Label(
                right_side,
                text=title,
                font=StyleConfig.FONTS['body'],  # Using smaller font (was subheading)
                bg=StyleConfig.COLORS['surface'],
                fg=StyleConfig.COLORS['text_primary'],
                anchor='w'
            ).pack(fill='x')
            
            tk.Label(
                right_side,
                text=description,
                font=StyleConfig.FONTS['caption'],  # Using smaller font
                bg=StyleConfig.COLORS['surface'],
                fg=StyleConfig.COLORS['text_muted'],
                anchor='w'
            ).pack(fill='x')
    
    def setup_analysis_tab(self):
        """Setup analysis results tab for laptop screens"""
        # Main frame
        main_frame = ModernFrame(self.analysis_tab)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Title with icon
        title_frame = tk.Frame(main_frame, bg=StyleConfig.COLORS['background'])
        title_frame.pack(fill='x', pady=(0, 10))
        
        tk.Label(
            title_frame,
            text="📊",
            font=('Segoe UI Emoji', 20),
            bg=StyleConfig.COLORS['background'],
            fg=StyleConfig.COLORS['primary']
        ).pack(side='left', padx=(0, 8))
        
        tk.Label(
            title_frame,
            text="Ensemble Analysis Results",
            font=('Segoe UI', 16, 'bold'),
            bg=StyleConfig.COLORS['background'],
            fg=StyleConfig.COLORS['text_primary']
        ).pack(side='left')
        
        # Create a paned window for left (results) and right (algorithms)
        self.analysis_paned = tk.PanedWindow(main_frame, orient=tk.HORIZONTAL, 
                                           bg=StyleConfig.COLORS['background'],
                                           sashwidth=3,
                                           sashrelief='raised',
                                           sashpad=3)
        self.analysis_paned.pack(fill='both', expand=True)
        
        # LEFT PANE: Overall Results (Fixed width)
        left_container = ModernFrame(self.analysis_paned)
        self.analysis_paned.add(left_container, width=350)
        
        # Ensemble result card
        ensemble_card = CardFrame(left_container)
        ensemble_card.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Top section: Overall result
        top_frame = tk.Frame(ensemble_card.content_frame, bg=StyleConfig.COLORS['surface'])
        top_frame.pack(fill='x', pady=(0, 15))
        
        # Progress circle and text side by side
        result_container = tk.Frame(top_frame, bg=StyleConfig.COLORS['surface'])
        result_container.pack(fill='x')
        
        # Progress circle placeholder
        self.progress_placeholder = tk.Frame(result_container, bg=StyleConfig.COLORS['surface'], 
                                            width=90, height=90)
        self.progress_placeholder.pack(side='left', padx=(0, 15))
        
        # Result text
        result_text_frame = tk.Frame(result_container, bg=StyleConfig.COLORS['surface'])
        result_text_frame.pack(side='left', fill='both', expand=True)
        
        self.disease_label = tk.Label(
            result_text_frame,
            text="Disease: --",
            font=('Segoe UI', 12, 'bold'),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary'],
            anchor='w'
        )
        self.disease_label.pack(fill='x', pady=(0, 5))
        
        self.confidence_label = tk.Label(
            result_text_frame,
            text="Confidence: --%",
            font=('Segoe UI', 11),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_secondary'],
            anchor='w'
        )
        self.confidence_label.pack(fill='x', pady=(0, 5))
        
        self.status_label = tk.Label(
            result_text_frame,
            text="Status: -- | Severity: --",
            font=('Segoe UI', 11),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_secondary'],
            anchor='w'
        )
        self.status_label.pack(fill='x')
        
        # Algorithm voting results
        voting_card = CardFrame(ensemble_card.content_frame)
        voting_card.pack(fill='x', pady=(10, 0))
        
        tk.Label(
            voting_card.content_frame,
            text="📈 Algorithm Voting",
            font=('Segoe UI', 12, 'bold'),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary']
        ).pack(anchor='w', pady=(0, 10))
        
        self.voting_display = tk.Frame(voting_card.content_frame, bg=StyleConfig.COLORS['surface'])
        self.voting_display.pack(fill='x')
        
        # RIGHT PANE: Individual Algorithm Cards (Scrollable)
        right_container = ModernFrame(self.analysis_paned)
        self.analysis_paned.add(right_container)
        
        # Create main container for right pane
        self.right_pane_main = tk.Frame(right_container, bg=StyleConfig.COLORS['background'])
        self.right_pane_main.pack(fill='both', expand=True)
        
        # Create a Frame to hold everything (instead of direct canvas)
        self.algo_main_frame = tk.Frame(self.right_pane_main, bg=StyleConfig.COLORS['background'])
        self.algo_main_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create scrollable frame for algorithm cards
        self.algo_scroll_frame = tk.Frame(self.algo_main_frame, bg=StyleConfig.COLORS['background'])
        self.algo_scroll_frame.pack(fill='both', expand=True)
        
        # Create canvas for scrolling
        self.algo_canvas = tk.Canvas(self.algo_scroll_frame, bg=StyleConfig.COLORS['background'], 
                                    highlightthickness=0)
        
        # Create vertical scrollbar
        self.algo_scrollbar = ttk.Scrollbar(self.algo_scroll_frame, orient='vertical', 
                                          command=self.algo_canvas.yview)
        
        # Create frame inside canvas for algorithm cards
        self.algo_cards_container = tk.Frame(self.algo_canvas, bg=StyleConfig.COLORS['background'])
        
        # Configure canvas
        self.algo_canvas.configure(yscrollcommand=self.algo_scrollbar.set)
        self.algo_canvas.create_window((0, 0), window=self.algo_cards_container, anchor="nw", 
                                      tags="self.algo_cards_container")
        
        # Configure scroll region
        def configure_scroll_region(event):
            self.algo_canvas.configure(scrollregion=self.algo_canvas.bbox("all"))
        
        self.algo_cards_container.bind("<Configure>", configure_scroll_region)
        
        # Pack canvas and scrollbar
        self.algo_canvas.pack(side="left", fill="both", expand=True)
        self.algo_scrollbar.pack(side="right", fill="y")
        
        # Placeholder message
        self.algo_placeholder = tk.Label(
            self.algo_cards_container,
            text="No analysis performed yet.\n\nUpload an image and click 'Analyze'\nto see results from all 5 algorithms.",
            font=('Segoe UI', 10),
            bg=StyleConfig.COLORS['background'],
            fg=StyleConfig.COLORS['text_muted'],
            pady=40
        )
        self.algo_placeholder.pack(expand=True)
        
        # Bind mousewheel for scrolling
        def on_mousewheel(event):
            self.algo_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        self.algo_canvas.bind_all("<MouseWheel>", on_mousewheel)
    
    def setup_details_tab(self):
        """Setup disease details tab"""
        # Create a frame for the details panel
        self.details_container = tk.Frame(self.details_tab, bg=StyleConfig.COLORS['background'])
        self.details_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Placeholder for disease details
        placeholder = tk.Label(
            self.details_container,
            text="No disease details available yet.\n\nUpload an image and click 'Analyze' to see detailed information.",
            font=StyleConfig.FONTS['heading'],
            bg=StyleConfig.COLORS['background'],
            fg=StyleConfig.COLORS['text_muted'],
            justify='center'
        )
        placeholder.pack(expand=True)
    
    def setup_chatbot_tab(self):
        """Setup chatbot tab"""
        # Create chatbot instance
        self.chatbot = PlantChatbotGUI(self.chatbot_tab)
    
    def setup_settings_tab(self):
        """Setup settings tab"""
        # This will be implemented later
        pass
    
    def setup_status_bar(self):
        """Setup status bar at the bottom"""
        status_bar = tk.Frame(self.root, height=30, bg=StyleConfig.COLORS['surface_dark'])
        status_bar.pack(side='bottom', fill='x', padx=2, pady=(0, 2))
        
        # Left side: Status message
        self.status_label = tk.Label(
            status_bar,
            text="Ready",
            font=StyleConfig.FONTS['caption'],
            bg=StyleConfig.COLORS['surface_dark'],
            fg=StyleConfig.COLORS['text_primary']
        )
        self.status_label.pack(side='left', padx=15)
        
        # Right side: Version info
        version_label = tk.Label(
            status_bar,
            text="PhytoDetect AI v1.0",
            font=StyleConfig.FONTS['caption'],
            bg=StyleConfig.COLORS['surface_dark'],
            fg=StyleConfig.COLORS['text_muted']
        )
        version_label.pack(side='right', padx=15)
    
    def check_ml_models(self):
        """Check and update ML model status"""
        if self.ml_models.is_trained:
            self.ml_status.config(fg='#4CAF50')
        else:
            self.ml_status.config(fg='#FF6B6B')
    
    def browse_image(self):
        """Browse for an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Plant Leaf Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.status_label.config(text=f"Image loaded: {os.path.basename(file_path)}")
    
    def display_image(self, image_path):
        """Display the selected image in the preview area"""
        try:
            # Open and resize image
            img = Image.open(image_path)
            img.thumbnail((400, 400))  # Reduced from 500, 500
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)
            
            # Update preview label
            self.preview_label.config(
                image=photo,
                text="",
                bg=StyleConfig.COLORS['surface_light']
            )
            self.preview_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Image Error", f"Cannot display image: {str(e)}")
            self.clear_image()
    
    def clear_image(self):
        """Clear the current image"""
        self.current_image_path = None
        self.preview_label.config(
            image="",
            text="🖼️\nClick to Browse or Drag & Drop Image\n\n📱 Supported: JPG, PNG, JPEG\n💾 Max Size: 10MB",
            bg=StyleConfig.COLORS['surface_light']
        )
        self.status_label.config(text="Ready")
    
    def analyze_image(self):
        """Analyze the uploaded image using ML models"""
        if not self.current_image_path:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return
        
        # Disable analyze button during processing
        self.analyze_btn.config(state='disabled', text="Analyzing...")
        self.is_analyzing = True
        self.status_label.config(text="Analyzing image...")
        
        # Run analysis in a separate thread
        threading.Thread(target=self._perform_analysis, daemon=True).start()
    
    def _perform_analysis(self):
        """Perform the actual analysis"""
        try:
            # Get prediction from ML models
            ensemble_result = self.ml_models.predict(self.current_image_path)
            
            # Get disease information
            disease_info = self.disease_db.get_disease(ensemble_result.final_prediction)
            
            # Store results
            self.current_ensemble_result = ensemble_result
            self.current_disease_info = disease_info
            
            # Update UI in main thread
            self.root.after(0, self._update_ui_after_analysis, ensemble_result, disease_info)
            
        except Exception as e:
            self.root.after(0, self._analysis_error, str(e))
    
    def _update_ui_after_analysis(self, ensemble_result, disease_info):
        """Update UI after analysis is complete"""
        # Update results in analysis tab
        self._update_results(ensemble_result, disease_info)
        
        # Update disease details tab
        self._update_disease_details_tab(disease_info)
        
        # Switch to details tab
        self.notebook.select(self.details_tab)
        
        # Reset button and status
        self.analyze_btn.config(state='normal', text="🔍 Analyze with 5 Algorithms")
        self.is_analyzing = False
        self.status_label.config(text=f"Analysis complete: {disease_info.english_name}")
    
    def _analysis_error(self, error_msg):
        """Handle analysis error"""
        messagebox.showerror("Analysis Error", f"Failed to analyze image: {error_msg}")
        self.analyze_btn.config(state='normal', text="🔍 Analyze with 5 Algorithms")
        self.is_analyzing = False
        self.status_label.config(text="Analysis failed")
    
    def _update_results(self, ensemble_result: EnsembleResult, disease_info: DiseaseInfo):
        """Update results in UI"""
        # Update progress circle
        for widget in self.progress_placeholder.winfo_children():
            widget.destroy()
        
        self.progress_circle = ProgressCircle(self.progress_placeholder, size=90, thickness=8)
        self.progress_circle.pack()
        self.progress_circle.set_progress(ensemble_result.confidence)
        
        # Update disease info
        self.disease_label.config(text=f"Disease: {disease_info.english_name}")
        self.confidence_label.config(text=f"Confidence: {ensemble_result.confidence:.1f}%")
        
        if disease_info.key == "Not a Plant Leaf":
            self.status_label.config(text="Status: Invalid Image | Severity: --")
        else:
            self.status_label.config(text=f"Status: {disease_info.status} | Severity: {disease_info.severity}")
        
        # Update voting display
        for widget in self.voting_display.winfo_children():
            widget.destroy()
        
        # Create voting bars
        max_votes = max(ensemble_result.votes.values())
        for disease, votes in ensemble_result.votes.items():
            vote_frame = tk.Frame(self.voting_display, bg=StyleConfig.COLORS['surface'])
            vote_frame.pack(fill='x', pady=(0, 8))
            
            # Disease name
            disease_color = self.disease_db.get_disease(disease).color if disease != "Not a Plant Leaf" else StyleConfig.COLORS['invalid']
            
            name_label = tk.Label(
                vote_frame,
                text=disease,
                font=('Segoe UI', 9),
                bg=StyleConfig.COLORS['surface'],
                fg=disease_color,
                width=20,
                anchor='w'
            )
            name_label.pack(side='left')
            
            # Progress bar
            progress_width = 150
            if max_votes > 0:
                bar_length = (votes / max_votes) * progress_width
            else:
                bar_length = 0
            
            bar_canvas = tk.Canvas(vote_frame, width=progress_width, height=20, 
                                  bg=StyleConfig.COLORS['surface'], highlightthickness=0)
            bar_canvas.pack(side='left', padx=(10, 10))
            
            # Draw bar
            bar_canvas.create_rectangle(0, 5, bar_length, 15, 
                                       fill=disease_color, outline='')
            bar_canvas.create_text(bar_length + 25, 10, 
                                  text=f"{votes}/5", 
                                  font=('Segoe UI', 9),
                                  fill=StyleConfig.COLORS['text_primary'])
        
        # Clear algorithm cards container
        self.algo_placeholder.pack_forget()
        for widget in self.algo_cards_container.winfo_children():
            widget.destroy()
        
        # Create algorithm cards
        for algo_result in ensemble_result.algorithm_results:
            self.create_algorithm_card(algo_result)
        
        # Update scroll region after all cards are added
        self.algo_canvas.configure(scrollregion=self.algo_canvas.bbox("all"))
    
    def create_algorithm_card(self, algo_result):
        """Create a compact card for algorithm result - optimized for laptop screens"""
        # Main card frame
        card = tk.Frame(
            self.algo_cards_container,
            bg=StyleConfig.COLORS['surface'],
            highlightbackground=StyleConfig.COLORS['surface_border'],
            highlightthickness=1,
            relief='flat',
            width=280  # Fixed width for consistent grid
        )
        
        # Make card expand to fill grid cell
        card.grid_propagate(False)
        
        # Content frame
        content_frame = tk.Frame(card, bg=StyleConfig.COLORS['surface'])
        content_frame.pack(fill='both', expand=True, padx=12, pady=12)
        
        # TOP: Algorithm icon and name
        top_frame = tk.Frame(content_frame, bg=StyleConfig.COLORS['surface'])
        top_frame.pack(fill='x', pady=(0, 10))
        
        # Icon
        icon_label = tk.Label(
            top_frame,
            text=algo_result.icon,
            font=('Segoe UI Emoji', 20),
            bg=StyleConfig.COLORS['surface'],
            fg=algo_result.color
        )
        icon_label.pack(side='left', padx=(0, 10))
        
        # Algorithm name
        # Shorten long names
        display_name = algo_result.algorithm
        if algo_result.algorithm == 'K-Nearest Neighbors':
            display_name = 'KNN'
        elif algo_result.algorithm == 'Support Vector Machine':
            display_name = 'SVM'
        elif algo_result.algorithm == 'Logistic Regression':
            display_name = 'Logistic'
        
        name_label = tk.Label(
            top_frame,
            text=display_name,
            font=('Segoe UI', 11, 'bold'),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_primary'],
            anchor='w'
        )
        name_label.pack(side='left', fill='x', expand=True)
        
        # MIDDLE: Prediction and Confidence
        middle_frame = tk.Frame(content_frame, bg=StyleConfig.COLORS['surface'])
        middle_frame.pack(fill='x', pady=(0, 10))
        
        # Prediction
        pred_label = tk.Label(
            middle_frame,
            text=f"Prediction: {algo_result.prediction}",
            font=('Segoe UI', 10, 'bold'),
            bg=StyleConfig.COLORS['surface'],
            fg=algo_result.color,
            anchor='w'
        )
        pred_label.pack(fill='x', pady=(0, 5))
        
        # Confidence with colored badge
        conf_frame = tk.Frame(middle_frame, bg=StyleConfig.COLORS['surface'])
        conf_frame.pack(fill='x')
        
        # Determine badge color
        if algo_result.confidence > 85:
            badge_color = StyleConfig.COLORS['success']
        elif algo_result.confidence > 70:
            badge_color = StyleConfig.COLORS['warning']
        else:
            badge_color = StyleConfig.COLORS['error']
        
        conf_badge = tk.Label(
            conf_frame,
            text=f"{algo_result.confidence:.1f}% Confidence",
            font=('Segoe UI', 9, 'bold'),
            bg=badge_color,
            fg='white',
            padx=10,
            pady=3
        )
        conf_badge.pack(anchor='w')
        
        # BOTTOM: Short explanation
        bottom_frame = tk.Frame(content_frame, bg=StyleConfig.COLORS['surface'])
        bottom_frame.pack(fill='x')
        
        # Truncate explanation if too long
        explanation = algo_result.explanation
        if len(explanation) > 80:
            explanation = explanation[:77] + "..."
        
        expl_label = tk.Label(
            bottom_frame,
            text=explanation,
            font=('Segoe UI', 8),
            bg=StyleConfig.COLORS['surface'],
            fg=StyleConfig.COLORS['text_muted'],
            anchor='w',
            wraplength=250,
            justify='left'
        )
        expl_label.pack(fill='x')
        
        # Add hover effect
        def on_enter(e):
            card.config(bg=StyleConfig.COLORS['hover'])
            content_frame.config(bg=StyleConfig.COLORS['hover'])
            top_frame.config(bg=StyleConfig.COLORS['hover'])
            middle_frame.config(bg=StyleConfig.COLORS['hover'])
            conf_frame.config(bg=StyleConfig.COLORS['hover'])
            bottom_frame.config(bg=StyleConfig.COLORS['hover'])
        
        def on_leave(e):
            card.config(bg=StyleConfig.COLORS['surface'])
            content_frame.config(bg=StyleConfig.COLORS['surface'])
            top_frame.config(bg=StyleConfig.COLORS['surface'])
            middle_frame.config(bg=StyleConfig.COLORS['surface'])
            conf_frame.config(bg=StyleConfig.COLORS['surface'])
            bottom_frame.config(bg=StyleConfig.COLORS['surface'])
        
        card.bind("<Enter>", on_enter)
        card.bind("<Leave>", on_leave)
        content_frame.bind("<Enter>", on_enter)
        content_frame.bind("<Leave>", on_leave)
        
        # Pack card
        card.pack(fill='x', pady=(0, 10))
    
    def _update_disease_details_tab(self, disease_info):
        """Update disease details tab"""
        # Clear existing content
        for widget in self.details_container.winfo_children():
            widget.destroy()
        
        # Create new disease detail panel
        self.disease_panel = DiseaseDetailPanel(
            self.details_container,
            disease_info,
            self.audio_manager
        )
        self.disease_panel.pack(fill='both', expand=True)
    
    def open_settings(self):
        """Open settings dialog"""
        messagebox.showinfo("Settings", "Settings will be implemented in a future version.")
    
    def on_tab_changed(self, event):
        """Handle tab change event"""
        selected_tab = self.notebook.index(self.notebook.select())
        tabs = ["Upload Leaf", "Analysis Results", "Disease Details", "AI Chatbot", "Settings"]
        self.status_label.config(text=f"Viewing: {tabs[selected_tab]}")


# ============================================
# APPLICATION ENTRY POINT (Adjusted splash screen)
# ============================================
def main():
    """Main entry point"""
    try:
        # Check for required packages
        try:
            from PIL import Image, ImageTk
        except ImportError:
            messagebox.showerror(
                "Missing Dependencies",
                "Please install required packages:\n\n"
                "pip install pillow pygame gtts playsound scikit-learn joblib opencv-python\n\n"
                "These are required for image processing, audio, and ML features."
            )
            return
        
        root = tk.Tk()
        
        # Set window icon and title
        root.title("🌿 PhytoDetect AI")
        
        # Create splash screen
        splash = tk.Toplevel(root)
        splash.title("PhytoDetect AI")
        splash.geometry("350x250")  # Reduced from 400x300
        splash.configure(bg=StyleConfig.COLORS['primary'])
        splash.overrideredirect(True)  # Remove window decorations
        
        # Center splash screen
        splash.update_idletasks()
        width = splash.winfo_width()
        height = splash.winfo_height()
        x = (splash.winfo_screenwidth() // 2) - (width // 2)
        y = (splash.winfo_screenheight() // 2) - (height // 2)
        splash.geometry(f'{width}x{height}+{x}+{y}')
        
        # Splash content
        content_frame = tk.Frame(splash, bg=StyleConfig.COLORS['primary'])
        content_frame.place(relx=0.5, rely=0.5, anchor='center')
        
        tk.Label(
            content_frame,
            text="🌿",
            font=('Segoe UI Emoji', 36),  # Reduced from 48
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        ).pack(pady=(0, 8))  # Reduced padding
        
        tk.Label(
            content_frame,
            text="PhytoDetect AI",
            font=('Poppins', 22, 'bold'),  # Reduced from 28
            bg=StyleConfig.COLORS['primary'],
            fg='white'
        ).pack(pady=(0, 4))  # Reduced padding
        
        tk.Label(
            content_frame,
            text="Plant Disease Detection System",
            font=('Poppins', 10),  # Reduced from 12
            bg=StyleConfig.COLORS['primary'],
            fg=StyleConfig.COLORS['text_light']
        ).pack(pady=(0, 20))  # Reduced padding
        
        progress = ttk.Progressbar(content_frame, mode='indeterminate', length=180)  # Reduced from 200
        progress.pack(pady=(0, 15))  # Reduced padding
        progress.start()
        
        def destroy_splash():
            splash.destroy()
            app = PlantDiseaseDetectorApp(root)
            root.mainloop()
        
        # Destroy splash after 1.5 seconds (faster)
        splash.after(1500, destroy_splash)
        splash.mainloop()
        
    except Exception as e:
        messagebox.showerror("Application Error", f"Failed to start: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()