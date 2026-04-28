"""
Data loading for Fundus Student Training (MultiEYE PyTorch)
Includes STRONG MEDICAL AUGMENTATIONS with noise to prevent overconfidence
- Poisson sensor noise (realistic camera noise)
- Speckle noise (coherent illumination artifacts)
- Gaussian noise (thermal sensor noise)
- Defocus blur (common in fundus photography)
- Illumination variations (retinal camera conditions)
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


# =============================================================================
#  FUNDUS STUDENT TRANSFORMS (strong MEDICAL augmentation with NOISE)
# =============================================================================
def get_fundus_train_transform():
    """
    Strong medical augmentation for fundus student training
    Prevents overconfidence by adding realistic camera noise and variations
    """
    return transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),

        # ---- Spatial jitter (realistic camera movement) ----
        transforms.RandomResizedCrop(
            cfg.IMG_SIZE,
            scale=(0.70, 1.0),
            ratio=(0.90, 1.10)
        ),
        transforms.RandomRotation(degrees=12),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),

        # ---- Illumination variations (retinal camera conditions) ----
        transforms.ColorJitter(
            brightness=0.30,
            contrast=0.30,
            saturation=0.25,
            hue=0.04
        ),

        # ---- Defocus blur (common in fundus photography) ----
        transforms.GaussianBlur(kernel_size=9, sigma=(0.9, 2.0)),

        transforms.ToTensor(),

        # ---- Poisson sensor noise (medical camera realistic!) ----
        transforms.Lambda(lambda x: torch.poisson(x * 255) / 255.0),

        # ---- Speckle noise (coherent illumination) ----
        transforms.Lambda(lambda x: x + 0.05 * x * torch.randn_like(x)),

        # ---- Small Gaussian noise (thermal sensor) ----
        transforms.Lambda(lambda x: x + 0.04 * torch.randn_like(x)),

        # ---- Clamp to valid range ----
        transforms.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),

        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# =============================================================================
#  VALIDATION / TEST TRANSFORM
# =============================================================================
def get_val_transform():
    """Clean validation transform (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# =============================================================================
#  DATASET SPLITTING (correct, leakage-free)
# =============================================================================
def create_fundus_dataloaders(csv_path, images_root, batch_size=cfg.FUNDUS_BATCH_SIZE,
                              train_split=cfg.TRAIN_SPLIT, val_split=cfg.VAL_SPLIT):
    """
    Create fundus train/val/test dataloaders with noise augmentation
    Ignores unofficial 'split' column - creates proper random splits
    """
    df = pd.read_csv(csv_path)

    # Ignore unofficial 'split' column - create proper random splits
    # Use full path string as unique ID (prevents data leakage from duplicates)
    df["img_id"] = df["image_path"].apply(lambda x: str(x).strip())

    unique_ids = df["img_id"].unique()
    np.random.seed(cfg.SEED)
    np.random.shuffle(unique_ids)

    n = len(unique_ids)
    train_end = int(train_split * n)
    val_end = int((train_split + val_split) * n)

    train_ids = set(unique_ids[:train_end])
    val_ids = set(unique_ids[train_end:val_end])
    test_ids = set(unique_ids[val_end:])

    train_df = df[df["img_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["img_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["img_id"].isin(test_ids)].reset_index(drop=True)

    # Save temp CSVs
    temp_dir = os.path.dirname(csv_path)
    train_csv = os.path.join(temp_dir, 'train_temp_fundus.csv')
    val_csv   = os.path.join(temp_dir, 'val_temp_fundus.csv')
    test_csv  = os.path.join(temp_dir, 'test_temp_fundus.csv')

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print("\n🔬 Using FUNDUS transforms with MEDICAL NOISE augmentation")
    print("   • Poisson sensor noise (camera realistic)")
    print("   • Speckle noise (coherent illumination)")
    print("   • Gaussian noise (thermal sensor)")
    print("   • Defocus blur + illumination variations")
    
    transform_train = get_fundus_train_transform()

    train_dataset = RetinalDataset(train_csv, images_root, transform=transform_train)
    val_dataset   = RetinalDataset(val_csv, images_root, transform=get_val_transform())
    test_dataset  = RetinalDataset(test_csv, images_root, transform=get_val_transform())

    # Loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY
    )

    print(f"\n✅ Fundus Dataloaders created:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    print(f"   Test:  {len(test_dataset)} samples")

    return train_loader, val_loader, test_loader


def get_fundus_loaders(batch_size=cfg.FUNDUS_BATCH_SIZE):
    """Convenience function to get fundus loaders"""
    csv_path = os.path.join(cfg.FUNDUS_DATA_PATH, 'labels_single.csv')
    return create_fundus_dataloaders(csv_path, cfg.FUNDUS_DATA_PATH, batch_size)


if __name__ == "__main__":
    print("Testing fundus data loading with noise augmentation...")
    fundus_train, fundus_val, fundus_test = get_fundus_loaders()
    images, labels = next(iter(fundus_train))
    print(f"\nBatch test:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
    print("\n✅ Fundus data loading test successful!")
    print("   Noise augmentation applied to prevent overconfidence!")
