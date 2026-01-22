import os
import torch
import numpy as np
import joblib
import argparse
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from PIL import Image, ImageFilter

from data_loader import FSWDataset
from features import ImageFeatureExtractor

# --- Constants ---
TRAIN_CSV = "dataset/train/data.csv"
TRAIN_IMG_DIR = "dataset/train/images"
TEST_CSV = "dataset/test/data.csv"
TEST_IMG_DIR = "dataset/test/images"
RESULTS_DIR = "results"
MODEL_PATH = os.path.join(RESULTS_DIR, "elasticnet_model.pkl")

# --- Custom Gaussian Noise Transform ---
class AddGaussianNoise(object):
    def __init__(self, mean=0., std=0.01):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
    
    def __repr__(self):
        return self.__class__.__name__ + f'(mean={self.mean}, std={self.std})'

# --- Physics-Safe Augmentation ---
def get_augment_transform():
    # Rotation +/- 5 deg
    # Translation +/- 5%
    # Gaussian Noise sigma <= 0.01 (applied after tensor conversion)
    # Slight Blur kernel <= 3
    
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomApply([AddGaussianNoise(0., 0.01)], p=0.5)
    ])

def get_base_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# --- Helper: Extract Features ---
def extract_features(dataset, extractor, rounds=1):
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    # extractor assumed to be on correct device and inside torch.no_grad context if needed, 
    # but here we handle no_grad inside loop or caller.
    # We'll handle no_grad inside loop to be safe.
    
    X_list = []
    y_list = []
    
    for _ in range(rounds):
        for batch in loader:
            imgs = batch['image']
            uts = batch['uts']
            
            with torch.no_grad():
                feats = extractor(imgs).numpy()
                
            X_list.append(feats)
            y_list.append(uts.numpy())
            
    return np.vstack(X_list), np.concatenate(y_list)

def run_loocv_validation():
    print("\n" + "="*50)
    print("PHASE 1: LOOCV VALIDATION (24 Folds)")
    print("="*50)
    
    # Load all training data without augmentation initially to get indices
    full_train_dataset = FSWDataset(csv_path=TRAIN_CSV, img_dir=TRAIN_IMG_DIR, transform=None)
    n_samples = len(full_train_dataset)
    indices = np.arange(n_samples)
    
    print(f"Total Training Samples: {n_samples}")
    
    # Initialize Extractor ONCE
    print("Initializing Feature Extractor...")
    extractor = ImageFeatureExtractor()
    extractor.eval()
    
    r2_scores = []
    rmse_scores = []
    
    print("Starting folds...")
    for i in range(n_samples):
        print(f"Running Fold {i+1}/{n_samples}...", end="\r", flush=True)
        
        # Split indices
        val_idx = [indices[i]]
        train_idxs = np.delete(indices, i)
        
        # Create Datasets
        # Train: Augment 5x
        train_subset = Subset(FSWDataset(csv_path=TRAIN_CSV, img_dir=TRAIN_IMG_DIR, transform=get_augment_transform()), train_idxs)
        # Val: No Aug
        val_subset = Subset(FSWDataset(csv_path=TRAIN_CSV, img_dir=TRAIN_IMG_DIR, transform=get_base_transform()), val_idx)
        
        # Extract Features
        # Train: 5 rounds
        X_train, y_train = extract_features(train_subset, extractor, rounds=5)
        # Val: 1 round
        X_val, y_val = extract_features(val_subset, extractor, rounds=1)
        
        # Pipeline: Scaler -> PCA(75) -> RidgeCV
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=75)),
            ('regressor', RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0]))
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)
        
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        rmse_scores.append(rmse)

    avg_rmse = np.mean(rmse_scores)
    print(f"\nCompleted {n_samples} folds.")
    print("\n" + "-"*30)
    print(f"LOOCV Results")
    print("-"*30)
    print(f"Average RMSE: {avg_rmse:.4f}")
    
    return avg_rmse

def train_final_and_test():
    print("\n" + "="*50)
    print("PHASE 2: FINAL TRAINING & TESTING")
    print("="*50)
    
    print("Initializing Feature Extractor...")
    extractor = ImageFeatureExtractor()
    extractor.eval()
    
    # 1. Train on ALL Training Data with Augmentation
    full_train_dataset = FSWDataset(csv_path=TRAIN_CSV, img_dir=TRAIN_IMG_DIR, transform=get_augment_transform())
    print("Augmenting and Training on full dataset (5x per image)...")
    X_train, y_train = extract_features(full_train_dataset, extractor, rounds=5)
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=75)),
        ('regressor', RidgeCV(alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0]))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Save Model
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # 2. Test on Sacred Test Set (No Augmentation)
    test_dataset = FSWDataset(csv_path=TEST_CSV, img_dir=TEST_IMG_DIR, transform=get_base_transform())
    print(f"Testing on {len(test_dataset)} original test images...")
    
    X_test, y_test = extract_features(test_dataset, extractor, rounds=1)
    
    y_pred = pipeline.predict(X_test)
    
    # Metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print("\n" + "-"*30)
    print("Final Test Results (Sacred Set)")
    print("-"*30)
    print(f"R²:       {r2:.4f}")
    print(f"RMSE:     {rmse:.4f} MPa")
    print(f"MAE:      {mae:.4f} MPa")
    
    print("\nDetailed Predictions:")
    print(f"{'Actual':<10} | {'Predicted':<10} | {'Error %':<10}")
    print("-" * 35)
    for act, pre in zip(y_test, y_pred):
        err = abs((act - pre) / act) * 100
        print(f"{act:<10.2f} | {pre:<10.2f} | {err:<10.2f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-loocv", action="store_true", help="Skip LOOCV")
    args = parser.parse_args()
    
    if not args.skip_loocv:
        run_loocv_validation()
    
    train_final_and_test()

if __name__ == "__main__":
    main()
