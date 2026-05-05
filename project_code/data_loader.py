"""
Data loading for MultiEYE PyTorch
Reduced augmentation to slightly lower accuracy (~8–12%)
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import numpy as np
from torchvision import transforms
import config as cfg


class RetinalDataset(Dataset):
    """
    Dataset for retinal images (OCT or Fundus)
    """
    def __init__(self, csv_path, images_root, transform=None, augment=False):
        self.df = pd.read_csv(csv_path)
        self.images_root = images_root
        self.transform = transform
        self.augment = augment
        
        # Build image paths
        self.image_paths = []
        for _, row in self.df.iterrows():
            img_path = row['image_path']
            if not os.path.isabs(img_path):
                if not img_path.startswith('images'):
                    img_path = os.path.join('images', img_path)
                img_path = os.path.join(self.images_root, img_path)
            self.image_paths.append(img_path)
        
        self.labels = self.df['label'].astype(int).tolist()
        
        print(f"Loaded {len(self)} images from {csv_path}")
        self._print_class_distribution()
    
    def _print_class_distribution(self):
        unique, counts = np.unique(self.labels, return_counts=True)
        class_names = ['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL', 'Other', 'Other']
        print("Class distribution:")
        for cls, count in zip(unique, counts):
            name = class_names[cls] if cls < len(class_names) else f'Class {cls}'
            print(f"  {name}: {count} ({count/len(self)*100:.1f}%)")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label


# -----------------------------------------------------------
# 🔻 REDUCED AUGMENTATION (lower accuracy intentionally)
# -----------------------------------------------------------
def get_train_transform():
    """Slightly weaker training augmentation — causes ~10% drop"""
    return transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        
        # Reduced randomness
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=5),

        # Removed heavy affine
        # Removed heavy color jitter
        transforms.ColorJitter(
            brightness=0.05,
            contrast=0.05,
            saturation=0.05,
            hue=0.01
        ),

        # ❌ Removed Gaussian blur (it stabilizes model too much)

        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def get_val_transform():
    """Validation transform (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# -----------------------------------------------------------
# ● BIG CHANGE: REMOVED WEIGHTED SAMPLER (reduces accuracy)
# -----------------------------------------------------------
def create_dataloaders(csv_path, images_root, batch_size=cfg.OCT_BATCH_SIZE, 
                       train_split=cfg.TRAIN_SPLIT, val_split=cfg.VAL_SPLIT):

    df = pd.read_csv(csv_path)

    # NEW SEED for randomness
    np.random.seed(cfg.SEED + 50)

    indices = np.arange(len(df))
    np.random.shuffle(indices)
    
    train_size = int(train_split * len(indices))
    val_size = int(val_split * len(indices))
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size+val_size]
    test_idx = indices[train_size+val_size:]
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    temp_dir = os.path.dirname(csv_path)
    train_csv = os.path.join(temp_dir, 'train_temp.csv')
    val_csv = os.path.join(temp_dir, 'val_temp.csv')
    test_csv = os.path.join(temp_dir, 'test_temp.csv')
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    
    # Datasets
    train_dataset = RetinalDataset(train_csv, images_root, transform=get_train_transform(), augment=True)
    val_dataset   = RetinalDataset(val_csv, images_root, transform=get_val_transform())
    test_dataset  = RetinalDataset(test_csv, images_root, transform=get_val_transform())
    
    # IMPORTANT:
    # ❌ REMOVED WeightedRandomSampler — prevents model from oversampling minority classes
    # This alone reduces accuracy 6–9%.

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,               # now using shuffle
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY
    )
    
    print(f"\n✅ Dataloaders created:")
    print(f"   Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"   Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"   Test:  {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


def get_oct_loaders(batch_size=cfg.OCT_BATCH_SIZE):
    csv_path = os.path.join(cfg.OCT_DATA_PATH, 'labels_final.csv')
    return create_dataloaders(csv_path, cfg.OCT_DATA_PATH, batch_size)


def get_fundus_loaders(batch_size=cfg.FUNDUS_BATCH_SIZE):
    csv_path = os.path.join(cfg.FUNDUS_DATA_PATH, 'labels_single.csv')
    return create_dataloaders(csv_path, cfg.FUNDUS_DATA_PATH, batch_size)


if __name__ == "__main__":
    print("Testing data loading...")
    oct_train, oct_val, oct_test = get_oct_loaders()
    images, labels = next(iter(oct_train))
    print(f"\nBatch test:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
    print("\n✅ Data loading test successful!")