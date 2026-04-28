"""
Evaluate Fundus Model with Calibration Metrics (ECE, Brier Score)
Works for ANY checkpoint - just change the path
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import label_binarize
import os
import argparse

import config as cfg
from models_flair import create_fundus_student
from data_loader_fundus import get_fundus_loaders


def compute_ece(confidences, predictions, labels, num_bins=10):
    """
    Compute Expected Calibration Error (ECE)
    
    Args:
        confidences: max probabilities [N]
        predictions: predicted classes [N]
        labels: true classes [N]
        num_bins: number of bins for calibration
    
    Returns:
        ece: Expected Calibration Error
        bin_stats: dict with per-bin statistics for plotting
    """
    confidences = np.array(confidences)
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    accuracies = (predictions == labels).astype(float)
    
    bins = np.linspace(0, 1, num_bins + 1)
    bin_stats = []
    ece = 0.0
    
    for i in range(num_bins):
        bin_mask = (confidences >= bins[i]) & (confidences < bins[i+1])
        
        if bin_mask.sum() > 0:
            bin_confidence = confidences[bin_mask].mean()
            bin_accuracy = accuracies[bin_mask].mean()
            bin_weight = bin_mask.sum() / len(confidences)
            
            gap = abs(bin_confidence - bin_accuracy)
            ece += bin_weight * gap
            
            bin_stats.append({
                'bin_lower': bins[i],
                'bin_upper': bins[i+1],
                'confidence': bin_confidence,
                'accuracy': bin_accuracy,
                'count': bin_mask.sum(),
                'gap': gap
            })
    
    return ece, bin_stats


def compute_brier_score(probs, labels, num_classes=7):
    """
    Compute Brier Score (multi-class)
    
    Args:
        probs: predicted probabilities [N, num_classes]
        labels: true class labels [N]
        num_classes: number of classes
    
    Returns:
        brier: Brier score
    """
    probs = np.array(probs)
    labels = np.array(labels)
    
    # Convert labels to one-hot
    true_one_hot = label_binarize(labels, classes=range(num_classes))
    
    # Compute squared differences
    squared_diffs = (probs - true_one_hot) ** 2
    
    # Brier score = average squared difference
    brier = squared_diffs.sum(axis=1).mean()
    
    return brier


def evaluate_model(checkpoint_path, device='cuda'):
    """
    Evaluate model with calibration metrics
    """
    print("="*70)
    print(f"EVALUATING: {os.path.basename(checkpoint_path)}")
    print("="*70)
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    
    # Create model
    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded from {checkpoint_path}")
    if 'val_acc' in checkpoint:
        print(f"   Checkpoint val accuracy: {checkpoint['val_acc']:.2f}%")
    if 'val_macro_f1' in checkpoint:
        print(f"   Checkpoint val Macro-F1: {checkpoint['val_macro_f1']:.2f}%")
    
    # Load test data
    _, _, test_loader = get_fundus_loaders(batch_size=cfg.FUNDUS_BATCH_SIZE)
    print(f"   Test set: {len(test_loader.dataset)} samples")
    
    # Collect predictions
    all_probs = []
    all_confidences = []
    all_predictions = []
    all_labels = []
    
    print("\n🧪 Running inference on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            
            confidences, predictions = probs.max(dim=1)
            
            all_probs.append(probs.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_probs = np.vstack(all_probs)
    all_confidences = np.array(all_confidences)
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    print("\n" + "="*70)
    print("📊 COMPUTING METRICS")
    print("="*70)
    
    # Accuracy
    accuracy = accuracy_score(all_labels, all_predictions) * 100
    
    # Macro-F1
    macro_f1 = f1_score(all_labels, all_predictions, average='macro', zero_division=0) * 100
    
    # ECE
    ece, bin_stats = compute_ece(all_confidences, all_predictions, all_labels, num_bins=10)
    
    # Brier Score
    brier = compute_brier_score(all_probs, all_labels, num_classes=cfg.NUM_CLASSES)
    
    # Print results
    print(f"\n{'='*70}")
    print(f"TEST SET RESULTS")
    print(f"{'='*70}")
    print(f"   Accuracy:      {accuracy:>6.2f}%")
    print(f"   Macro-F1:      {macro_f1:>6.2f}%")
    print(f"   ECE (10 bins): {ece:>6.4f}")
    print(f"   Brier Score:   {brier:>6.4f}")
    print(f"{'='*70}")
    
    # Print per-bin calibration stats
    print(f"\n📊 CALIBRATION BIN STATISTICS:")
    print(f"{'Bin':<15} {'Confidence':<12} {'Accuracy':<12} {'Gap':<10} {'Count':<8}")
    print("-"*70)
    for stat in bin_stats:
        bin_range = f"[{stat['bin_lower']:.1f}-{stat['bin_upper']:.1f}]"
        print(f"{bin_range:<15} {stat['confidence']:>10.3f}  {stat['accuracy']:>10.3f}  "
              f"{stat['gap']:>8.3f}  {stat['count']:>6d}")
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'ece': ece,
        'brier': brier,
        'bin_stats': bin_stats,
        'checkpoint': checkpoint_path
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate fundus model with calibration metrics')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth file)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    results = evaluate_model(args.checkpoint, device=device)
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
