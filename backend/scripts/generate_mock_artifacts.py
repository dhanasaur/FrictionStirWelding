import pickle
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
import os

def generate_artifacts():
    print("Generating mock artifacts...")
    
    # 1. Create Mock RidgeCV Model
    # Input: 75 PCA components, Output: 1 float (UTS)
    ridge = RidgeCV()
    # Mock fitting
    X = np.random.rand(10, 75)
    y = np.random.rand(10)
    ridge.fit(X, y)
    
    # 2. Create Mock PCA Model
    # Input: 512 ResNet features, Output: 75 components
    pca = PCA(n_components=75)
    # Mock fitting
    X_pca = np.random.rand(100, 512)
    pca.fit(X_pca)
    
    # Ensure artifacts directory exists
    output_dir = os.path.join(os.path.dirname(__file__), "../app/artifacts")
    os.makedirs(output_dir, exist_ok=True)
    
    ridge_path = os.path.join(output_dir, "ridge.pkl")
    pca_path = os.path.join(output_dir, "pca.pkl")
    
    with open(ridge_path, "wb") as f:
        pickle.dump(ridge, f)
    print(f"Saved mock Ridge model to {ridge_path}")
    
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"Saved mock PCA model to {pca_path}")

if __name__ == "__main__":
    generate_artifacts()
