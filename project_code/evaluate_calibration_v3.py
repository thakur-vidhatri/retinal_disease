"""
Calibration Evaluation for Fundus Student V3 with OSR
Measures: ECE, Brier Score, Reliability Diagram
Evaluates both with and without OSR rejection
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse

import config as cfg
from models_flair import create_fundus_student
from data_loader_fundus import get_fundus_loaders


def compute_ece(confidences, predictions, labels, n_bins=15):
    """
    Compute Expected Calibration Error (ECE)
    
    Args:
        confidences: Max predicted probability for each sample (N,)
        predictions: Predicted class for each sample (N,)
        labels: True labels (N,)
        n_bins: Number of bins for calibration
    
    Returns:
        ece: Expected Calibration Error
        bin_data: Data for reliability diagram
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_data = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this confidence bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = (predictions[in_bin] == labels[in_bin]).mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            bin_data.append({
                'confidence': avg_confidence_in_bin,
                'accuracy': accuracy_in_bin,
                'count': in_bin.sum()
            })
        else:
            bin_data.append({
                'confidence': (bin_lower + bin_upper) / 2,
                'accuracy': 0.0,
                'count': 0
            })
    
    return ece, bin_data


def compute_brier_score(probabilities, labels, num_classes=cfg.NUM_CLASSES):
    """
    Compute Brier Score (multi-class)
    
    Args:
        probabilities: Predicted probabilities (N, num_classes)
        labels: True labels (N,)
        num_classes: Number of classes
    
    Returns:
        brier: Brier score
    """
    # Convert labels to one-hot
    one_hot = np.zeros((len(labels), num_classes))
    one_hot[np.arange(len(labels)), labels] = 1
    
    # Compute Brier score (mean squared error between predicted probs and one-hot labels)
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    
    return brier


def plot_reliability_diagram(bin_data, save_path, title="Reliability Diagram", ece=None):
    """
    Plot reliability diagram (calibration curve)
    
    Args:
        bin_data: List of dicts with 'confidence', 'accuracy', 'count'
        save_path: Path to save figure
        title: Plot title
        ece: ECE value to display
    """
    confidences = [d['confidence'] for d in bin_data if d['count'] > 0]
    accuracies = [d['accuracy'] for d in bin_data if d['count'] > 0]
    counts = [d['count'] for d in bin_data if d['count'] > 0]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reliability diagram
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
    ax1.plot(confidences, accuracies, 'o-', label='Model', linewidth=2, markersize=8, color='blue')
    ax1.fill_between([0, 1], [0, 1], alpha=0.2, color='green', label='Ideal Region')
    
    # Add ECE annotation
    if ece is not None:
        ax1.text(0.05, 0.95, f'ECE = {ece:.4f}', 
                transform=ax1.transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax1.set_xlabel('Confidence', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    
    # Histogram of confidences (weighted by counts)
    all_confs = []
    for conf, count in zip(confidences, counts):
        all_confs.extend([conf] * int(count))
    
    ax2.hist(all_confs, bins=15, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.set_xlabel('Confidence', fontsize=12)
    ax2.set_ylabel('Number of Samples', fontsize=12)
    ax2.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Reliability diagram saved to: {save_path}")
    plt.close()


def evaluate_v3_calibration(checkpoint_path, use_osr=True, save_dir='calibration_results'):
    """
    Evaluate V3 model calibration with optional OSR
    
    Args:
        checkpoint_path: Path to V3 checkpoint
        use_osr: Whether to use OSR threshold (reject low-confidence samples)
        save_dir: Directory to save plots
    """
    print("="*70)
    print("EVALUATING V3 MODEL CALIBRATION")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"Loaded {len(concepts)} concepts")
    
    # Load model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully")
    
    # Get OSR threshold if available
    osr_threshold = checkpoint.get('osr_threshold', None)
    if osr_threshold is not None:
        print(f"   OSR Threshold: {osr_threshold:.4f}")
    else:
        print(f"   No OSR threshold found in checkpoint")
        if use_osr:
            print(f"   ⚠️  OSR evaluation disabled")
            use_osr = False
    
    # Load test data
    print("\nLoading test data...")
    _, _, test_loader = get_fundus_loaders(batch_size=32)
    
    # Collect predictions
    print("\n" + "="*70)
    print("COMPUTING PREDICTIONS")
    print("="*70)
    
    all_probs = []
    all_confidences = []
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Computing predictions"):
            images = images.to(device)
            
            # Forward pass
            logits, _ = model(images, return_concepts=True)
            probs = torch.softmax(logits, dim=1)
            
            confidences, predictions = probs.max(dim=1)
            
            all_probs.append(probs.cpu().numpy())
            all_confidences.append(confidences.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.numpy())
    
    # Concatenate all batches
    all_probs = np.concatenate(all_probs, axis=0)
    all_confidences = np.concatenate(all_confidences, axis=0)
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"\nTotal test samples: {len(all_labels)}")
    print(f"Confidence range: [{all_confidences.min():.4f}, {all_confidences.max():.4f}]")
    print(f"Mean confidence: {all_confidences.mean():.4f}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # ========================================
    # EVALUATION 1: Without OSR (All samples)
    # ========================================
    print("\n" + "="*70)
    print("CALIBRATION METRICS (ALL SAMPLES - NO OSR)")
    print("="*70)
    
    accuracy_all = (all_predictions == all_labels).mean()
    ece_all, bin_data_all = compute_ece(all_confidences, all_predictions, all_labels, n_bins=15)
    brier_all = compute_brier_score(all_probs, all_labels)
    
    print(f"\n📊 Results (All {len(all_labels)} samples):")
    print(f"   Accuracy:        {accuracy_all*100:.2f}%")
    print(f"   ECE:             {ece_all:.4f} {'✅ Excellent' if ece_all < 0.05 else '✅ Good' if ece_all < 0.10 else '⚠️ Poor'}")
    print(f"   Brier Score:     {brier_all:.4f} {'✅ Excellent' if brier_all < 0.10 else '✅ Good' if brier_all < 0.20 else '⚠️ Poor'}")
    print(f"   Avg Confidence:  {all_confidences.mean():.4f}")
    
    # Plot reliability diagram
    plot_reliability_diagram(
        bin_data_all, 
        os.path.join(save_dir, 'v3_calibration_all_samples.png'),
        title="V3 Calibration (All Samples)",
        ece=ece_all
    )
    
    # ========================================
    # EVALUATION 2: With OSR (Accepted only)
    # ========================================
    if use_osr and osr_threshold is not None:
        print("\n" + "="*70)
        print(f"CALIBRATION METRICS (ACCEPTED SAMPLES - OSR THRESHOLD={osr_threshold:.4f})")
        print("="*70)
        
        # Filter accepted samples
        accepted = all_confidences >= osr_threshold
        
        accepted_probs = all_probs[accepted]
        accepted_confidences = all_confidences[accepted]
        accepted_predictions = all_predictions[accepted]
        accepted_labels = all_labels[accepted]
        
        print(f"\n📊 Filtering:")
        print(f"   Accepted:  {accepted.sum()} samples ({accepted.sum()/len(accepted)*100:.2f}%)")
        print(f"   Rejected:  {(~accepted).sum()} samples ({(~accepted).sum()/len(accepted)*100:.2f}%)")
        
        if len(accepted_predictions) > 0:
            accuracy_osr = (accepted_predictions == accepted_labels).mean()
            ece_osr, bin_data_osr = compute_ece(accepted_confidences, accepted_predictions, accepted_labels, n_bins=15)
            brier_osr = compute_brier_score(accepted_probs, accepted_labels)
            
            print(f"\n📊 Results (Accepted {accepted.sum()} samples):")
            print(f"   Accuracy:        {accuracy_osr*100:.2f}%")
            print(f"   ECE:             {ece_osr:.4f} {'✅ Excellent' if ece_osr < 0.05 else '✅ Good' if ece_osr < 0.10 else '⚠️ Poor'}")
            print(f"   Brier Score:     {brier_osr:.4f} {'✅ Excellent' if brier_osr < 0.10 else '✅ Good' if brier_osr < 0.20 else '⚠️ Poor'}")
            print(f"   Avg Confidence:  {accepted_confidences.mean():.4f}")
            
            # Improvement from OSR
            print(f"\n🎯 OSR Impact:")
            print(f"   Accuracy improvement:  {(accuracy_osr - accuracy_all)*100:+.2f}%")
            print(f"   ECE improvement:       {(ece_all - ece_osr):+.4f} {'✅ Better' if ece_osr < ece_all else '⚠️ Worse'}")
            print(f"   Brier improvement:     {(brier_all - brier_osr):+.4f} {'✅ Better' if brier_osr < brier_all else '⚠️ Worse'}")
            
            # Plot reliability diagram
            plot_reliability_diagram(
                bin_data_osr, 
                os.path.join(save_dir, 'v3_calibration_osr_accepted.png'),
                title=f"V3 Calibration (Accepted Samples, threshold={osr_threshold:.3f})",
                ece=ece_osr
            )
        else:
            print("\n⚠️  No samples accepted at this threshold!")
    
    # ========================================
    # INTERPRETATION
    # ========================================
    print("\n" + "="*70)
    print("CALIBRATION INTERPRETATION")
    print("="*70)
    
    print(f"\n💡 ECE (Expected Calibration Error):")
    print(f"   • Measures gap between confidence and actual accuracy")
    print(f"   • Lower is better (0 = perfect calibration)")
    print(f"   • Your ECE: {ece_all:.4f}")
    if ece_all < 0.05:
        print(f"   ✅ EXCELLENT: Model confidences are highly reliable!")
    elif ece_all < 0.10:
        print(f"   ✅ GOOD: Model is well-calibrated")
    elif ece_all < 0.15:
        print(f"   ⚠️  MODERATE: Some miscalibration present")
    else:
        print(f"   ❌ POOR: Model may be over/under-confident")
    
    print(f"\n💡 Brier Score:")
    print(f"   • Measures accuracy of probabilistic predictions")
    print(f"   • Lower is better (0 = perfect predictions)")
    print(f"   • Your Brier: {brier_all:.4f}")
    if brier_all < 0.10:
        print(f"   ✅ EXCELLENT: Predictions are very accurate")
    elif brier_all < 0.20:
        print(f"   ✅ GOOD: Predictions are reliable")
    else:
        print(f"   ⚠️  MODERATE: Room for improvement")
    
    print("\n🎉 Calibration evaluation complete!")
    print(f"📁 Results saved to: {save_dir}/")
    print("="*70)
    
    # Return metrics
    return {
        'all_samples': {
            'accuracy': accuracy_all,
            'ece': ece_all,
            'brier': brier_all,
            'n_samples': len(all_labels)
        },
        'osr_accepted': {
            'accuracy': accuracy_osr if use_osr else None,
            'ece': ece_osr if use_osr else None,
            'brier': brier_osr if use_osr else None,
            'n_samples': accepted.sum() if use_osr else None
        } if use_osr else None
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate V3 model calibration (ECE + Brier Score)')
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/fundus_v3_osr.pth',
                       help='Path to V3 checkpoint')
    parser.add_argument('--no-osr', action='store_true',
                       help='Disable OSR filtering (evaluate all samples)')
    parser.add_argument('--save-dir', type=str, default='calibration_results',
                       help='Directory to save plots')
    
    args = parser.parse_args()
    
    # Run evaluation
    results = evaluate_v3_calibration(
        checkpoint_path=args.checkpoint,
        use_osr=not args.no_osr,
        save_dir=args.save_dir
    )
