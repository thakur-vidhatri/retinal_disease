"""
5-Fold Cross-Validation for Fundus Model Evaluation
Matches paper methodology for robust performance assessment
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

import config as cfg
from models_flair import create_fundus_student
from data_loader import RetinalDataset, get_val_transform
from torch.utils.data import DataLoader


def load_fundus_data():
    """Load full fundus dataset"""
    csv_path = os.path.join(cfg.FUNDUS_DATA_PATH, 'labels_single.csv')
    images_root = os.path.join(cfg.FUNDUS_DATA_PATH, 'images')

    df = pd.read_csv(csv_path)
    return df, images_root


def create_folds(df, n_splits=5):
    """Create stratified 5-fold splits"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.SEED)

    folds = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['label'])):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        folds.append((train_df, val_df))
        print(f"Fold {fold+1}: Train={len(train_df)}, Val={len(val_df)}")

    return folds


def train_fold(model, train_loader, val_loader, device, fold_num):
    """Train model for one fold"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.FUNDUS_LEARNING_RATE, weight_decay=cfg.FUNDUS_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(cfg.FUNDUS_EPOCHS):
        # Training
        model.train()
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_acc = 100. * train_correct / train_total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 10:  # Early stopping patience
            break

        scheduler.step(val_acc)

    return best_val_acc


def evaluate_fold(model, val_loader, device):
    """Evaluate model on validation set"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    return accuracy, all_preds, all_labels


def run_5fold_cv():
    """Run 5-fold cross-validation"""
    print("="*70)
    print("🔄 5-FOLD CROSS-VALIDATION FOR FUNDUS MODEL")
    print("="*70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
    print("\n📂 Loading fundus dataset...")
    df, images_root = load_fundus_data()
    print(f"   Total samples: {len(df)}")

    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"   Concepts loaded: {len(concepts)}")

    # Create folds
    print("\n📊 Creating 5-fold splits...")
    folds = create_folds(df, n_splits=5)

    fold_accuracies = []
    all_predictions = []
    all_labels = []

    for fold_num, (train_df, val_df) in enumerate(folds):
        print(f"\n{'='*50}")
        print(f"FOLD {fold_num + 1}/5")
        print(f"{'='*50}")

        # Create datasets - save to temporary CSV files
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            train_df.to_csv(f.name, index=False)
            train_csv_path = f.name
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            val_df.to_csv(f.name, index=False)
            val_csv_path = f.name

        train_dataset = RetinalDataset(
            train_csv_path, images_root,
            transform=get_val_transform(), augment=False
        )
        val_dataset = RetinalDataset(
            val_csv_path, images_root,
            transform=get_val_transform(), augment=False
        )

        # Clean up temp files after dataset creation
        os.unlink(train_csv_path)
        os.unlink(val_csv_path)

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=cfg.FUNDUS_BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=cfg.FUNDUS_BATCH_SIZE, shuffle=False)

        # Create model
        model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
        model = model.to(device)

        # Train fold
        print("🏋️ Training fold...")
        best_val_acc = train_fold(model, train_loader, val_loader, device, fold_num)
        print(".2f")

        # Final evaluation
        accuracy, preds, labels = evaluate_fold(model, val_loader, device)
        fold_accuracies.append(accuracy)
        all_predictions.extend(preds)
        all_labels.extend(labels)

        print(".2f")

    # Overall results
    print(f"\n{'='*70}")
    print("📊 5-FOLD CROSS-VALIDATION RESULTS")
    print(f"{'='*70}")

    mean_acc = np.mean(fold_accuracies) * 100
    std_acc = np.std(fold_accuracies) * 100

    print("Fold Accuracies:")
    for i, acc in enumerate(fold_accuracies):
        print(".2f")

    print(".2f")
    print(".2f")

    # Overall classification report
    print("\n📈 Overall Classification Report:")
    print(classification_report(all_labels, all_predictions,
                              target_names=['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL']))

    # Save results
    results = {
        'fold_accuracies': fold_accuracies,
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'all_predictions': all_predictions,
        'all_labels': all_labels
    }

    torch.save(results, '5fold_cv_results.pth')
    print("💾 Results saved to: 5fold_cv_results.pth")

    return results


if __name__ == "__main__":
    results = run_5fold_cv()