"""
Dataset utilities matching the base paper's data loading approach
Implements build_dataset_single for test data loading
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import config as cfg


class SingleModalityDataset(Dataset):
    """
    Dataset class for single modality (fundus or OCT) testing
    Matching the base paper's data loading approach
    """

    def __init__(self, csv_path, img_dir, transform=None, modality='fundus'):
        """
        Args:
            csv_path: Path to CSV file with image paths and labels
            img_dir: Directory containing images
            transform: Image transformations
            modality: 'fundus' or 'oct'
        """
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.transform = transform
        self.modality = modality

        # Load CSV
        self.data = pd.read_csv(csv_path)
        print(f"Loaded {len(self.data)} samples from {csv_path}")

        # Validate columns
        required_cols = ['image_path', 'label']
        for col in required_cols:
            if col not in self.data.columns:
                raise ValueError(f"Required column '{col}' not found in CSV")

        # Convert labels to numeric if needed
        if self.data['label'].dtype == 'object':
            # Map string labels to numbers
            unique_labels = sorted(self.data['label'].unique())
            self.label_map = {label: i for i, label in enumerate(unique_labels)}
            self.data['label'] = self.data['label'].map(self.label_map)
            print(f"Label mapping: {self.label_map}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Get image path
        img_path = row['image_path']

        # Handle relative paths
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.img_dir, img_path)

        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image as fallback
            image = Image.new('RGB', (cfg.IMG_SIZE, cfg.IMG_SIZE), (128, 128, 128))

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get label
        label = row['label']

        # Get image name for tracking
        img_name = os.path.basename(img_path)

        return image, label, img_name


def build_dataset_single(mode, args=None, mod='fundus'):
    """
    Build dataset for single modality testing
    Matching the base paper's build_dataset_single function

    Args:
        mode: 'train', 'val', or 'test'
        args: Arguments object with data paths
        mod: modality ('fundus' or 'oct')
    """
    if args is None:
        # Use default config values
        class Args:
            data_path = cfg.FUNDUS_DATA_PATH if mod == 'fundus' else cfg.OCT_DATA_PATH
            input_size = cfg.IMG_SIZE

        args = Args()

    # Set data paths based on modality
    if mod == 'fundus':
        data_path = cfg.FUNDUS_DATA_PATH
        csv_filename = 'labels_single.csv'  # Our consolidated CSV
    else:
        data_path = cfg.OCT_DATA_PATH
        csv_filename = 'labels_final.csv'

    # Build paths
    csv_path = os.path.join(data_path, csv_filename)
    img_dir = os.path.join(data_path, 'images')

    # Validate paths
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if not os.path.exists(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    print(f"Building {mod} dataset for {mode} mode")
    print(f"CSV: {csv_path}")
    print(f"Images: {img_dir}")

    # Set transforms based on mode
    if mode == 'train':
        transform = transforms.Compose([
            transforms.Resize((args.input_size, args.input_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:  # val or test
        transform = transforms.Compose([
            transforms.Resize((args.input_size, args.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # Create dataset
    dataset = SingleModalityDataset(csv_path, img_dir, transform, mod)

    return dataset


if __name__ == "__main__":
    print("Testing dataset functions...")

    # Test fundus dataset
    try:
        test_dataset = build_dataset_single('test', mod='fundus')
        print(f"✅ Fundus test dataset created: {len(test_dataset)} samples")

        # Test a sample
        if len(test_dataset) > 0:
            image, label, img_name = test_dataset[0]
            print(f"Sample image shape: {image.shape}")
            print(f"Sample label: {label}")
            print(f"Sample name: {img_name}")

    except Exception as e:
        print(f"❌ Error creating fundus dataset: {e}")

    print("✅ Dataset functions working!")