import os
import pickle
import joblib
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from threading import Lock

class MLService:
    _instance = None
    _lock = Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(MLService, cls).__new__(cls)
                cls._instance._load_models()
        return cls._instance

    def _load_models(self):
        print("Loading ML models...")
        base_path = os.path.dirname(__file__)
        artifacts_dir = os.path.join(base_path, "../artifacts")

        # 1. Load ResNet18 (Feature Extractor)
        self.device = torch.device("cpu")
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        resnet = models.resnet18(weights=weights)
        resnet.eval()
        
        # Extract features up to avgpool
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_extractor.to(self.device)
        
        # 2. Load Pipeline (Scaler -> PCA -> RidgeCV)
        # Note: The file is named 'elasticnet_model.pkl' but contains a Pipeline with RidgeCV
        model_path = os.path.join(artifacts_dir, "elasticnet_model.pkl")
        try:
            with open(model_path, "rb") as f:
                self.pipeline = joblib.load(f)
            print(f"Loaded pipeline from {model_path}")
        except FileNotFoundError:
             print(f"Error: Model file not found at {model_path}")
             raise

        # 3. Define Transforms
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        print("ML models loaded successfully.")

    def predict(self, image_file) -> float:
        try:
            image = Image.open(image_file).convert("RGB")
            img_t = self.transform(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                # Shape: [1, 512, 1, 1] -> [1, 512]
                features_tensor = self.feature_extractor(img_t).flatten(1)
                features_np = features_tensor.cpu().numpy()

            # Pipeline handles Scaling -> PCA -> Prediction
            prediction = self.pipeline.predict(features_np)
            
            return float(prediction[0])
        except Exception as e:
            print(f"Error during inference: {e}")
            raise e

# Global instance
ml_service = MLService()
