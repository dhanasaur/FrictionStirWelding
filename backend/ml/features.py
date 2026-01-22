import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.preprocessing import StandardScaler
import numpy as np

class ImageFeatureExtractor(nn.Module):
    def __init__(self):
        super(ImageFeatureExtractor, self).__init__()
        # Load pre-trained ResNet18
        original_model = models.resnet18(pretrained=True)
        
        # Remove the final fully connected layer
        # We want the output of the avgpool layer (bs, 512, 1, 1) -> flatten to (bs, 512)
        self.features = nn.Sequential(*list(original_model.children())[:-1])
        
        # Freeze parameters
        for param in self.features.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        with torch.no_grad():
            x = self.features(x) # Output: (bs, 512, 1, 1)
            x = x.view(x.size(0), -1) # Flatten: (bs, 512)
        return x

class TabularPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def fit(self, X):
        """
        Fit scaler on training data.
        X: numpy array of shape (n_samples, n_features)
        """
        self.scaler.fit(X)
        
    def transform(self, X):
        """
        Transform data.
        """
        return self.scaler.transform(X)
    
    def fit_transform(self, X):
        return self.scaler.fit_transform(X)

def combine_features(image_feats, tabular_feats):
    """
    Concatenate image and tabular features.
    image_feats: (n, 512)
    tabular_feats: (n, 4)
    Returns: (n, 516)
    """
    return np.hstack((image_feats, tabular_feats))
