"""
Generate Publication-Ready Plots for V2 Model
Creates calibration diagrams, confusion matrix, and performance visualizations
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import label_binarize
import os

import config as cfg
from models_flair import create_fundus_student
from data_loader_fundus import get_fundus_loaders

# Set style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

CLASS_NAMES = ['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL']


def compute_metrics(model, test_loader, device):
    """Compute all metrics and collect predictions"""
    model.eval()
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_confidences = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Computing metrics'):
            images = images.to(device)
            
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confidences, predictions = torch.max(probs, dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.append(probs.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.vstack(all_probabilities)
    all_confidences = np.array(all_confidences)
    
    # Compute metrics
    accuracy = (all_predictions == all_labels).mean() * 100
    macro_f1 = f1_score(all_labels, all_predictions, average='macro') * 100
    
    # Compute ECE
    ece, bin_stats = compute_ece(all_confidences, all_predictions, all_labels)
    
    # Compute Brier Score
    brier = compute_brier_score(all_probabilities, all_labels)
    
    return {
        'labels': all_labels,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'confidences': all_confidences,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'ece': ece,
        'brier': brier,
        'bin_stats': bin_stats
    }


def compute_ece(confidences, predictions, labels, num_bins=10):
    """Compute Expected Calibration Error"""
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_stats = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = (predictions[in_bin] == labels[in_bin]).mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            bin_stats.append({
                'bin_lower': bin_lower,
                'bin_upper': bin_upper,
                'confidence': avg_confidence_in_bin,
                'accuracy': accuracy_in_bin,
                'gap': avg_confidence_in_bin - accuracy_in_bin,
                'count': in_bin.sum()
            })
    
    return ece, bin_stats


def compute_brier_score(probabilities, labels):
    """Compute Brier Score"""
    one_hot = label_binarize(labels, classes=range(cfg.NUM_CLASSES))
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    return brier


def plot_reliability_diagram(bin_stats, save_path='results/v2_reliability_diagram.png'):
    """Plot reliability diagram (calibration curve)"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    confidences = [stat['confidence'] for stat in bin_stats]
    accuracies = [stat['accuracy'] for stat in bin_stats]
    counts = [stat['count'] for stat in bin_stats]
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration', alpha=0.7)
    
    # Plot actual calibration
    ax.scatter(confidences, accuracies, s=np.array(counts)*2, alpha=0.6, 
               c='steelblue', edgecolors='navy', linewidth=1.5, label='V2 Model')
    ax.plot(confidences, accuracies, 'steelblue', linewidth=2, alpha=0.5)
    
    # Add gap bars
    for conf, acc in zip(confidences, accuracies):
        ax.plot([conf, conf], [conf, acc], 'r-', alpha=0.3, linewidth=1)
    
    ax.set_xlabel('Confidence', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Reliability Diagram - V2 Model\n(CB-Focal + GPD + LCD + Macro-F1)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    # Add ECE text
    ece = np.mean([np.abs(stat['gap']) for stat in bin_stats])
    ax.text(0.05, 0.95, f'ECE = {ece:.4f}', 
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Reliability diagram saved to {save_path}")
    plt.close()


def plot_confidence_histogram(confidences, predictions, labels, save_path='results/v2_confidence_histogram.png'):
    """Plot confidence distribution for correct vs incorrect predictions"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    correct = predictions == labels
    correct_conf = confidences[correct]
    incorrect_conf = confidences[~correct]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bins = np.linspace(0, 1, 30)
    ax.hist(correct_conf, bins=bins, alpha=0.7, label=f'Correct ({len(correct_conf)})', 
            color='green', edgecolor='darkgreen', linewidth=1.2)
    ax.hist(incorrect_conf, bins=bins, alpha=0.7, label=f'Incorrect ({len(incorrect_conf)})', 
            color='red', edgecolor='darkred', linewidth=1.2)
    
    ax.axvline(correct_conf.mean(), color='green', linestyle='--', linewidth=2, 
               label=f'Mean (Correct): {correct_conf.mean():.3f}', alpha=0.8)
    ax.axvline(incorrect_conf.mean(), color='red', linestyle='--', linewidth=2, 
               label=f'Mean (Incorrect): {incorrect_conf.mean():.3f}', alpha=0.8)
    
    ax.set_xlabel('Confidence Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count', fontsize=13, fontweight='bold')
    ax.set_title('Confidence Distribution: Correct vs Incorrect Predictions\nV2 Model', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confidence histogram saved to {save_path}")
    plt.close()


def plot_confusion_matrix(labels, predictions, save_path='results/v2_confusion_matrix.png'):
    """Plot confusion matrix"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    cm = confusion_matrix(labels, predictions)
    
    # Normalize by row (true labels)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(cm_normalized, annot=cm, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Normalized Rate'}, ax=ax,
                linewidths=0.5, linecolor='gray')
    
    ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
    ax.set_title('Confusion Matrix - V2 Model\n(Normalized by True Label)', 
                 fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved to {save_path}")
    plt.close()


def plot_per_class_performance(labels, predictions, save_path='results/v2_per_class_performance.png'):
    """Plot per-class F1 scores"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    f1_scores = []
    accuracies = []
    support = []
    
    for class_idx in range(cfg.NUM_CLASSES):
        class_mask = labels == class_idx
        if class_mask.sum() > 0:
            class_preds = predictions[class_mask]
            class_labels = labels[class_mask]
            
            # Per-class accuracy
            acc = (class_preds == class_labels).mean() * 100
            
            # Per-class F1
            f1 = f1_score(labels, predictions, labels=[class_idx], average=None)[0] * 100
            
            f1_scores.append(f1)
            accuracies.append(acc)
            support.append(class_mask.sum())
        else:
            f1_scores.append(0)
            accuracies.append(0)
            support.append(0)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(CLASS_NAMES))
    width = 0.35
    
    # F1 scores
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(CLASS_NAMES)))
    bars1 = ax1.bar(x, f1_scores, width, color=colors, edgecolor='black', linewidth=1.2)
    
    ax1.set_xlabel('Disease Class', fontsize=12, fontweight='bold')
    ax1.set_ylabel('F1 Score (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Per-Class F1 Scores - V2 Model', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 105])
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Sample distribution
    bars2 = ax2.bar(x, support, color=colors, edgecolor='black', linewidth=1.2)
    
    ax2.set_xlabel('Disease Class', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
    ax2.set_title('Test Set Distribution', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Per-class performance saved to {save_path}")
    plt.close()


def plot_calibration_bins(bin_stats, save_path='results/v2_calibration_bins.png'):
    """Plot calibration bin analysis"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    bin_centers = [(stat['bin_lower'] + stat['bin_upper'])/2 for stat in bin_stats]
    confidences = [stat['confidence'] for stat in bin_stats]
    accuracies = [stat['accuracy'] for stat in bin_stats]
    gaps = [stat['gap'] for stat in bin_stats]
    counts = [stat['count'] for stat in bin_stats]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Top: Confidence vs Accuracy
    width = 0.08
    x = np.array(bin_centers)
    
    ax1.bar(x - width/2, confidences, width, label='Confidence', 
            color='steelblue', edgecolor='navy', linewidth=1.2)
    ax1.bar(x + width/2, accuracies, width, label='Accuracy', 
            color='coral', edgecolor='darkred', linewidth=1.2)
    
    ax1.set_xlabel('Confidence Bin', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax1.set_title('Calibration Analysis: Confidence vs Accuracy by Bin - V2 Model', 
                  fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1])
    
    # Bottom: Gap and sample count
    ax2_twin = ax2.twinx()
    
    ax2.bar(bin_centers, gaps, width=0.08, color='red', alpha=0.6, 
            label='Calibration Gap', edgecolor='darkred', linewidth=1.2)
    ax2_twin.plot(bin_centers, counts, 'go-', linewidth=2, markersize=8, 
                  label='Sample Count')
    
    ax2.set_xlabel('Confidence Bin', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Calibration Gap', fontsize=12, fontweight='bold', color='red')
    ax2_twin.set_ylabel('Sample Count', fontsize=12, fontweight='bold', color='green')
    ax2.set_title('Calibration Gap and Sample Distribution', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2_twin.tick_params(axis='y', labelcolor='green')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # Combine legends
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Calibration bins plot saved to {save_path}")
    plt.close()


def main():
    print("="*70)
    print("📊 GENERATING V2 MODEL VISUALIZATIONS")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    
    # Load model
    checkpoint_path = 'checkpoints/fundus_student_best.pth'
    print(f"\n📂 Loading model from: {checkpoint_path}")
    
    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded")
    print(f"   Val Acc: {checkpoint['val_acc']:.2f}%")
    print(f"   Val Macro-F1: {checkpoint['val_macro_f1']:.2f}%")
    
    # Load data
    print("\n📊 Loading test data...")
    _, _, test_loader = get_fundus_loaders(batch_size=32)
    
    # Compute all metrics
    print("\n🧮 Computing metrics...")
    results = compute_metrics(model, test_loader, device)
    
    print(f"\n📈 Test Results:")
    print(f"   Accuracy: {results['accuracy']:.2f}%")
    print(f"   Macro-F1: {results['macro_f1']:.2f}%")
    print(f"   ECE: {results['ece']:.4f}")
    print(f"   Brier Score: {results['brier']:.4f}")
    
    # Generate plots
    print("\n🎨 Generating visualizations...")
    
    plot_reliability_diagram(results['bin_stats'])
    plot_confidence_histogram(results['confidences'], results['predictions'], results['labels'])
    plot_confusion_matrix(results['labels'], results['predictions'])
    plot_per_class_performance(results['labels'], results['predictions'])
    plot_calibration_bins(results['bin_stats'])
    
    print("\n" + "="*70)
    print("✅ ALL VISUALIZATIONS GENERATED!")
    print("="*70)
    print("\n📁 Saved plots in results/ directory:")
    print("   - v2_reliability_diagram.png")
    print("   - v2_confidence_histogram.png")
    print("   - v2_confusion_matrix.png")
    print("   - v2_per_class_performance.png")
    print("   - v2_calibration_bins.png")
    print("="*70)


if __name__ == "__main__":
    # Add safe globals for numpy
    torch.serialization.add_safe_globals([np.core.multiarray.scalar])
    main()
