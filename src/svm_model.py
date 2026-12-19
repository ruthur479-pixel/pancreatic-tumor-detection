"""
Module: svm_model.py
Description: Baseline Machine Learning Classifier using Support Vector Machine (SVM)
with radiomic and GLCM texture features.
"""

import os
import joblib
from typing import Tuple, Dict, Any, Optional
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from src.feature_extraction import extract_radiomic_features


class PancreaticSVMClassifier:
    """
    Support Vector Machine baseline classifier for pancreatic tumor detection.
    Operates on handcrafted statistical and GLCM texture feature vectors.
    """

    def __init__(self, c_param: float = 2.0, kernel: str = "rbf", gamma: str = "scale"):
        self.c_param = c_param
        self.kernel = kernel
        self.gamma = gamma
        self.scaler = StandardScaler()
        self.model = SVC(
            C=c_param,
            kernel=kernel,
            gamma=gamma,
            probability=True,
            random_state=42
        )
        self.is_trained = False

    def extract_dataset_features(self, images: np.ndarray) -> np.ndarray:
        """
        Extracts feature vectors for an array of preprocessed CT slices.
        """
        feats = []
        for img in images:
            f = extract_radiomic_features(img)
            feats.append(f)
        return np.array(feats, dtype=np.float32)

    def train(
        self,
        X_train_imgs: np.ndarray,
        y_train: np.ndarray,
        X_val_imgs: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Extracts features, normalizes them, and trains the SVM classifier.
        """
        print("[SVM] Extracting radiomic & GLCM features for training data...")
        X_train_feats = self.extract_dataset_features(X_train_imgs)
        X_train_scaled = self.scaler.fit_transform(X_train_feats)

        print(f"[SVM] Training SVM ({self.kernel} kernel, C={self.c_param})...")
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        train_preds = self.model.predict(X_train_scaled)
        train_acc = float(accuracy_score(y_train, train_preds))

        results = {"train_accuracy": train_acc}

        if X_val_imgs is not None and y_val is not None:
            X_val_feats = self.extract_dataset_features(X_val_imgs)
            X_val_scaled = self.scaler.transform(X_val_feats)
            val_preds = self.model.predict(X_val_scaled)
            val_acc = float(accuracy_score(y_val, val_preds))
            results["val_accuracy"] = val_acc
            print(f"[SVM] Train Accuracy: {train_acc * 100:.2f}%, Val Accuracy: {val_acc * 100:.2f}%")
        else:
            print(f"[SVM] Train Accuracy: {train_acc * 100:.2f}%")

        return results

    def predict_slice(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Predicts whether a single preprocessed 2D slice has a tumor.

        Returns:
            dict: {
                'prediction': 'Tumor Detected' or 'Normal Pancreas',
                'class_id': 1 or 0,
                'tumor_probability': float (0.0 to 1.0),
                'normal_probability': float (0.0 to 1.0),
                'features': np.ndarray
            }
        """
        if not self.is_trained:
            raise RuntimeError("SVM model has not been trained or loaded yet.")

        feats = extract_radiomic_features(image).reshape(1, -1)
        feats_scaled = self.scaler.transform(feats)

        pred_class = int(self.model.predict(feats_scaled)[0])
        probs = self.model.predict_proba(feats_scaled)[0]

        # In sklearn binary classification, classes_ usually [0, 1]
        normal_prob = float(probs[0])
        tumor_prob = float(probs[1]) if len(probs) > 1 else float(1.0 - normal_prob)

        label_str = "Tumor Detected" if pred_class == 1 else "Normal Pancreas"

        return {
            "prediction": label_str,
            "class_id": pred_class,
            "tumor_probability": tumor_prob,
            "normal_probability": normal_prob,
            "features": feats[0]
        }

    def predict_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inference on an array of images.
        Returns:
            preds: (N,) binary predictions (0 or 1).
            probs: (N, 2) probabilities for [normal, tumor].
        """
        feats = self.extract_dataset_features(images)
        feats_scaled = self.scaler.transform(feats)
        preds = self.model.predict(feats_scaled)
        probs = self.model.predict_proba(feats_scaled)
        return preds, probs

    def save(self, filepath: str) -> None:
        """Saves both the SVM model and scaler."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "is_trained": self.is_trained}, filepath)
        print(f"[SVM] Model successfully saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Loads saved SVM model and scaler."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Trained SVM model not found at '{filepath}'. "
                "Please verify the 'models/' directory from the repository or run 'python run_pipeline.py' to train it."
            )
        data = joblib.load(filepath)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.is_trained = data["is_trained"]
        print(f"[SVM] Model successfully loaded from {filepath}")
