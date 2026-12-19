"""
Module: cnn_model.py
Description: Deep Learning 2D Convolutional Neural Network (CNN) for Pancreatic Tumor Detection.
Includes Grad-CAM explainability, model checkpointing, and GPU/CPU auto-detection.
"""

import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class PancreasCNN(nn.Module):
        """
        4-Stage 2D Deep Convolutional Architecture for Pancreatic CT slices.
        Includes Batch Normalization, Dropout regularization, and Adaptive Pooling.
        """
        def __init__(self, num_classes: int = 2):
            super().__init__()
            # Stage 1: (1, 224, 224) -> (32, 112, 112)
            self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.pool1 = nn.MaxPool2d(2, 2)

            # Stage 2: (32, 112, 112) -> (64, 56, 56)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            self.pool2 = nn.MaxPool2d(2, 2)

            # Stage 3: (64, 56, 56) -> (128, 28, 28)
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(128)
            self.pool3 = nn.MaxPool2d(2, 2)

            # Stage 4: (128, 28, 28) -> (256, 2, 2)
            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
            self.bn4 = nn.BatchNorm2d(256)
            self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 2))

            # Fully Connected Classifier
            self.dropout1 = nn.Dropout(0.3)
            self.fc1 = nn.Linear(256 * 2 * 2, 64)
            self.relu = nn.ReLU(inplace=True)
            self.dropout2 = nn.Dropout(0.2)
            self.fc2 = nn.Linear(64, num_classes)

            # Placeholder for Grad-CAM gradients and activations
            self.gradients = None
            self.activations = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            x = self.pool3(F.relu(self.bn3(self.conv3(x))))

            # Stage 4 (Target for Grad-CAM)
            feat = F.relu(self.bn4(self.conv4(x)))
            if self.training is False and x.requires_grad:
                self.activations = feat
                feat.register_hook(self._save_gradient)

            x = self.adaptive_pool(feat)
            x = torch.flatten(x, 1)
            x = self.dropout1(x)
            x = self.relu(self.fc1(x))
            x = self.dropout2(x)
            logits = self.fc2(x)
            return logits

        def _save_gradient(self, grad):
            self.gradients = grad


class PancreaticCNNClassifier:
    """
    High-level manager for 2D CNN training, inference, and Grad-CAM generation.
    """

    def __init__(self, device: Optional[str] = None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed in the current environment.")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[CNN] Utilizing compute device: {self.device}")
        self.model = PancreasCNN(num_classes=2).to(self.device)
        self.is_trained = False
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 15,
        batch_size: int = 16,
        lr: float = 0.0005
    ) -> Dict[str, Any]:
        """
        Trains the 2D CNN using Adam optimizer and CrossEntropyLoss.
        """
        # Convert to PyTorch tensors (N, 1, 224, 224)
        t_X_train = torch.tensor(X_train[:, np.newaxis, :, :], dtype=torch.float32)
        t_y_train = torch.tensor(y_train, dtype=torch.long)
        train_dataset = TensorDataset(t_X_train, t_y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            t_X_val = torch.tensor(X_val[:, np.newaxis, :, :], dtype=torch.float32)
            t_y_val = torch.tensor(y_val, dtype=torch.long)
            val_dataset = TensorDataset(t_X_val, t_y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        best_val_acc = 0.0
        best_val_loss = float('inf')
        best_state = None

        print(f"[CNN] Beginning training for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_epoch_loss = running_loss / total
            train_epoch_acc = correct / total
            self.history["train_loss"].append(train_epoch_loss)
            self.history["train_acc"].append(train_epoch_acc)

            val_epoch_loss, val_epoch_acc = 0.0, 0.0
            if val_loader:
                self.model.eval()
                v_loss = 0.0
                v_correct = 0
                v_total = 0
                with torch.no_grad():
                    for v_imgs, v_lbls in val_loader:
                        v_imgs, v_lbls = v_imgs.to(self.device), v_lbls.to(self.device)
                        v_outs = self.model(v_imgs)
                        v_l = criterion(v_outs, v_lbls)
                        v_loss += v_l.item() * v_imgs.size(0)
                        _, v_pred = v_outs.max(1)
                        v_total += v_lbls.size(0)
                        v_correct += v_pred.eq(v_lbls).sum().item()

                val_epoch_loss = v_loss / v_total
                val_epoch_acc = v_correct / v_total
                self.history["val_loss"].append(val_epoch_loss)
                self.history["val_acc"].append(val_epoch_acc)

                if val_epoch_acc > best_val_acc or (val_epoch_acc == best_val_acc and val_epoch_loss < best_val_loss):
                    best_val_acc = val_epoch_acc
                    best_val_loss = val_epoch_loss
                    best_state = self.model.state_dict().copy()

                print(f"[Epoch {epoch:02d}/{epochs}] "
                      f"Train Loss: {train_epoch_loss:.4f}, Train Acc: {train_epoch_acc * 100:.1f}% | "
                      f"Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc * 100:.1f}%")
            else:
                print(f"[Epoch {epoch:02d}/{epochs}] Train Loss: {train_epoch_loss:.4f}, Train Acc: {train_epoch_acc * 100:.1f}%")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.is_trained = True
        return self.history

    def generate_gradcam(self, image: np.ndarray) -> np.ndarray:
        """
        Computes Grad-CAM heatmap highlighting regions the CNN focused on.
        """
        self.model.eval()
        t_img = torch.tensor(image[np.newaxis, np.newaxis, :, :], dtype=torch.float32, device=self.device)
        t_img.requires_grad = True

        outputs = self.model(t_img)
        # Target tumor class index (1)
        score = outputs[0, 1]
        self.model.zero_grad()
        score.backward()

        gradients = self.model.gradients
        activations = self.model.activations

        if gradients is None or activations is None:
            # Fallback simple attention map
            return cv2.applyColorMap((image * 255).astype(np.uint8), cv2.COLORMAP_JET)

        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * activations, dim=1).squeeze().cpu().detach().numpy()

        cam = np.maximum(cam, 0)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)

        cam_resized = cv2.resize(cam, (image.shape[1], image.shape[0]))
        cam_uint8 = np.uint8(255 * cam_resized)
        heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

        # Overlay on grayscale CT
        orig_color = cv2.cvtColor(np.uint8(image * 255), cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(orig_color, 0.6, heatmap, 0.4, 0)
        return overlay

    def predict_slice(self, image: np.ndarray, generate_cam: bool = True) -> Dict[str, Any]:
        """
        Inference on a single preprocessed 2D slice.
        """
        self.model.eval()
        t_img = torch.tensor(image[np.newaxis, np.newaxis, :, :], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.model(t_img)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        normal_prob = float(probs[0])
        tumor_prob = float(probs[1])
        pred_class = int(np.argmax(probs))
        label_str = "Tumor Detected" if pred_class == 1 else "Normal Pancreas"

        gradcam_img = None
        if generate_cam:
            try:
                gradcam_img = self.generate_gradcam(image)
            except Exception as e:
                print(f"[Grad-CAM Warning] {e}")

        return {
            "prediction": label_str,
            "class_id": pred_class,
            "tumor_probability": tumor_prob,
            "normal_probability": normal_prob,
            "gradcam": gradcam_img
        }

    def predict_batch(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inference on an array of images of shape (N, 224, 224).
        """
        self.model.eval()
        t_imgs = torch.tensor(images[:, np.newaxis, :, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(t_imgs)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        preds = np.argmax(probs, axis=1)
        return preds, probs

    def save(self, filepath: str) -> None:
        """Saves model weights."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "history": self.history,
            "is_trained": self.is_trained
        }, filepath)
        print(f"[CNN] Weights successfully saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Loads model weights."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Trained 2D CNN weights not found at '{filepath}'. "
                "Please verify the 'models/' directory from the repository or run 'python run_pipeline.py' to train it."
            )
        try:
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.history = checkpoint.get("history", {})
        self.is_trained = checkpoint.get("is_trained", True)
        self.model.eval()
        print(f"[CNN] Weights successfully loaded from {filepath}")
