import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torch

class FSWDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None, dataframe=None):
        """
        Args:
            csv_path (string): Path to the csv file with annotations.
            img_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        if dataframe is not None:
            self.data_df = dataframe
        else:
            self.data_df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        
        # Standard ImageNet normalization
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Get Sample ID to find image
        sample_id = self.data_df.iloc[idx]['Sample_ID']
        img_name = os.path.join(self.img_dir, f"{int(sample_id)}.jpg")
        
        # Load Image
        try:
            image = Image.open(img_name).convert('RGB')
        except FileNotFoundError:
            # Fallback or error if image missing
            print(f"Warning: Image {img_name} not found. Using black image.")
            image = Image.new('RGB', (224, 224))
            
        if self.transform:
            image = self.transform(image)

        # Get Tabular Features (N, S, D, Q)
        # Assuming columns 1, 2, 3, 4 are N, S, D, Q (Check indices)
        # Columns: Sample_ID, N, S, D, Q, UTS, Efficiency
        tabular = self.data_df.iloc[idx][['N', 'S', 'D', 'Q']].values.astype('float32')
        
        # Get Targets
        uts = self.data_df.iloc[idx]['UTS']
        efficiency = self.data_df.iloc[idx]['Efficiency']
        
        sample = {
            'image': image, 
            'tabular': torch.tensor(tabular), 
            'uts': torch.tensor(uts, dtype=torch.float32),
            'efficiency': torch.tensor(efficiency, dtype=torch.float32),
            'id': sample_id
        }

        return sample
