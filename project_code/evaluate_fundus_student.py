"""
Comprehensive Fundus Student Model Evaluation
- Test set accuracy and all metrics matching base paper
- Per-class performance (P-R F1, etc.)
- Concept interpretability analysis
- Confusion matrix and detailed report
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import argparse
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, cohen_kappa_score
)
import os
from datetime import datetime

import config as cfg
from models_flair import create_fundus_student
from data_loader_fundus import get_fundus_loaders


# Class names for fundus (adjust to your actual classes)
CLASS_NAMES = ['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL']


def load_model(checkpoint_path, concepts, device):
    """Load trained fundus student model from checkpoint"""
    print(f"\n📂 Loading model from: {checkpoint_path}")
    
    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully!")
    if 'val_acc' in checkpoint:
        print(f"   Checkpoint validation accuracy: {checkpoint['val_acc']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"   Trained for {checkpoint['epoch']+1} epochs")
    
    return model


def calculate_all_metrics(labels, predictions, num_classes):
    """
    Calculate all metrics matching the base paper:
    - Precision, Recall, Specificity
    - P-R F1, S-S F1
    - MAP (Mean Average Precision)
    - Accuracy, Kappa
    """
    # Per-class precision, recall, f1
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    
    # Macro averages
    precision_macro = precision.mean()
    recall_macro = recall.mean()
    f1_macro = f1.mean()
    
    # Specificity (per class)
    specificity = []
    per_class_accuracy = []
    for i in range(num_classes):
        true_negatives = ((labels != i) & (predictions != i)).sum()
        false_positives = ((labels != i) & (predictions == i)).sum()
        if (true_negatives + false_positives) > 0:
            spec = true_negatives / (true_negatives + false_positives)
        else:
            spec = 0.0
        specificity.append(spec)

        # Class-wise accuracy for class i: correct predictions among true class-i samples
        class_total = (labels == i).sum()
        class_correct = ((labels == i) & (predictions == i)).sum()
        if class_total > 0:
            cls_acc = class_correct / class_total
        else:
            cls_acc = 0.0
        per_class_accuracy.append(cls_acc)

    specificity = np.array(specificity)
    per_class_accuracy = np.array(per_class_accuracy)
    specificity_macro = specificity.mean()
    
    # P-R F1 (Precision-Recall F1) - this is the standard F1
    pr_f1 = f1_macro
    
    # S-S F1 (Sensitivity-Specificity F1)
    # Sensitivity = Recall
    sensitivity = recall_macro
    if (sensitivity + specificity_macro) > 0:
        ss_f1 = 2 * (sensitivity * specificity_macro) / (sensitivity + specificity_macro)
    else:
        ss_f1 = 0.0
    
    # MAP (Mean Average Precision) - simplified as macro precision
    map_score = precision_macro
    
    # Overall Accuracy
    accuracy = accuracy_score(labels, predictions)
    
    # Kappa
    kappa = cohen_kappa_score(labels, predictions)
    
    metrics = {
        'precision': precision_macro * 100,
        'recall': recall_macro * 100,
        'specificity': specificity_macro * 100,
        'pr_f1': pr_f1 * 100,
        'ss_f1': ss_f1 * 100,
        'map': map_score * 100,
        'accuracy': accuracy * 100,
        'kappa': kappa * 100,
        # Per-class metrics
        'per_class_precision': precision * 100,
        'per_class_recall': recall * 100,
        'per_class_accuracy': per_class_accuracy * 100,
        'per_class_f1': f1 * 100,
        'per_class_specificity': specificity * 100,
        'support': support
    }
    
    return metrics


def calculate_ece_brier(labels, probs, num_classes, n_bins=10):
    """
    Calculate calibration metrics from class probabilities:
    - ECE (Expected Calibration Error)
    - Multiclass Brier Score
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)

    confidences = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correctness = (predicted == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Include right edge for the last bin.
        if i == n_bins - 1:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences >= lo) & (confidences < hi)

        if in_bin.any():
            bin_acc = correctness[in_bin].mean()
            bin_conf = confidences[in_bin].mean()
            ece += np.abs(bin_acc - bin_conf) * (in_bin.sum() / n)

    one_hot = np.eye(num_classes)[labels]
    brier = np.mean(np.sum((probs - one_hot) ** 2, axis=1))

    return float(ece), float(brier)


def evaluate_test_set(model, test_loader, device):
    """Evaluate model on test set"""
    print("\n" + "="*70)
    print("🧪 EVALUATING ON TEST SET")
    print("="*70)
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_concept_activations = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            # Get predictions and concept activations
            logits, concept_sims = model(images, return_concepts=True)
            probs = torch.softmax(logits, dim=1)
            _, predicted = probs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.append(probs.cpu().numpy())
            all_concept_activations.append(concept_sims.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.vstack(all_probabilities)
    all_concept_activations = np.vstack(all_concept_activations)
    
    # Calculate all metrics
    metrics = calculate_all_metrics(all_labels, all_predictions, cfg.NUM_CLASSES)
    ece, brier = calculate_ece_brier(all_labels, all_probabilities, cfg.NUM_CLASSES, n_bins=10)
    metrics['ece_10'] = ece
    metrics['brier'] = brier
    
    print(f"\n{'='*70}")
    print(f"📊 TEST SET RESULTS (Matching Base Paper Metrics)")
    print(f"{'='*70}")
    print(f"   Precision:    {metrics['precision']:>6.2f}%")
    print(f"   Recall:       {metrics['recall']:>6.2f}%")
    print(f"   Specificity:  {metrics['specificity']:>6.2f}%")
    print(f"   P-R F1:       {metrics['pr_f1']:>6.2f}%")
    print(f"   S-S F1:       {metrics['ss_f1']:>6.2f}%")
    print(f"   MAP:          {metrics['map']:>6.2f}%")
    print(f"   Accuracy:     {metrics['accuracy']:>6.2f}%  ⭐ (Base Paper: 79.34±0.61)")
    print(f"   Kappa:        {metrics['kappa']:>6.2f}%")
    print(f"   ECE (10 bins): {metrics['ece_10']:.4f}")
    print(f"   Brier Score:   {metrics['brier']:.4f}")
    print(f"{'='*70}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Per-class metrics
    print("\n📈 PER-CLASS PERFORMANCE:")
    print("="*70)
    print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'Accuracy':>10} {'F1':>10} {'Specificity':>12} {'Support':>8}")
    print("-"*70)
    for i, class_name in enumerate(CLASS_NAMES):
        if i < len(metrics['support']):
            print(f"{class_name:<10} {metrics['per_class_precision'][i]:>9.2f}% "
                  f"{metrics['per_class_recall'][i]:>9.2f}% "
                  f"{metrics['per_class_accuracy'][i]:>9.2f}% "
                  f"{metrics['per_class_f1'][i]:>9.2f}% "
                  f"{metrics['per_class_specificity'][i]:>11.2f}% "
                  f"{metrics['support'][i]:>8d}")
    
    return {
        'metrics': metrics,
        'labels': all_labels,
        'predictions': all_predictions,
        'confusion_matrix': cm,
        'concept_activations': all_concept_activations
    }


def analyze_concept_interpretability(results, concepts, top_k=10):
    """Analyze which concepts are most activated for each disease"""
    print("\n" + "="*70)
    print("🔍 CONCEPT INTERPRETABILITY ANALYSIS")
    print("="*70)
    
    concept_activations = results['concept_activations']
    labels = results['labels']
    
    print(f"\n📊 Analyzing top {top_k} concepts for each disease class...")
    
    class_concept_analysis = {}
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_mask = labels == class_idx
        
        if class_mask.sum() == 0:
            print(f"\n⚠️  {class_name}: No samples in test set")
            continue
        
        class_activations = concept_activations[class_mask]
        mean_activations = class_activations.mean(axis=0)
        top_indices = np.argsort(mean_activations)[-top_k:][::-1]
        
        print(f"\n🏥 {class_name} ({class_mask.sum()} samples):")
        print("   " + "-"*66)
        print(f"   {'Rank':<6} {'Concept':<45} {'Avg Activation':>12}")
        print("   " + "-"*66)
        
        for rank, idx in enumerate(top_indices, 1):
            concept_text = concepts[idx] if idx < len(concepts) else f"Concept_{idx}"
            activation = mean_activations[idx]
            print(f"   {rank:<6} {concept_text:<45} {activation:>12.3f}")
        
        class_concept_analysis[class_name] = {
            'top_concept_indices': top_indices,
            'top_concept_activations': mean_activations[top_indices],
            'mean_activations': mean_activations
        }
    
    return class_concept_analysis


def plot_confusion_matrix(cm, save_path='fundus_confusion_matrix.png'):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Fundus Student - Test Set Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Confusion matrix saved to: {save_path}")
    plt.close()


def plot_concept_heatmap(class_concept_analysis, concepts, save_path='fundus_concept_heatmap.png'):
    """Plot heatmap of top concepts per class"""
    top_k = 15
    
    all_top_concepts = set()
    for class_name, analysis in class_concept_analysis.items():
        all_top_concepts.update(analysis['top_concept_indices'][:top_k])
    
    all_top_concepts = sorted(all_top_concepts)
    
    matrix = []
    for class_name in CLASS_NAMES:
        if class_name in class_concept_analysis:
            row = []
            mean_acts = class_concept_analysis[class_name]['mean_activations']
            for concept_idx in all_top_concepts:
                row.append(mean_acts[concept_idx])
            matrix.append(row)
        else:
            matrix.append([0] * len(all_top_concepts))
    
    matrix = np.array(matrix)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    concept_labels = []
    for idx in all_top_concepts:
        if idx < len(concepts):
            concept_text = concepts[idx]
            if len(concept_text) > 40:
                concept_text = concept_text[:37] + '...'
            concept_labels.append(concept_text)
        else:
            concept_labels.append(f"Concept_{idx}")
    
    sns.heatmap(
        matrix,
        annot=True,
        fmt='.2f',
        cmap='YlOrRd',
        xticklabels=concept_labels,
        yticklabels=CLASS_NAMES,
        cbar_kws={'label': 'Mean Activation'},
        ax=ax
    )
    
    plt.title('Fundus Student - Concept Activation Heatmap by Disease Class', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Medical Concepts', fontsize=12)
    plt.ylabel('Disease Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"💾 Concept heatmap saved to: {save_path}")
    plt.close()


def save_detailed_report(results, class_concept_analysis, concepts, save_path='fundus_evaluation_report.txt'):
    """Save detailed text report"""
    metrics = results['metrics']
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("FUNDUS STUDENT MODEL - COMPREHENSIVE EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        
        # Overall metrics (matching base paper)
        f.write("📊 OVERALL METRICS (Matching Base Paper Format):\n")
        f.write("-"*70 + "\n")
        f.write(f"   Precision:    {metrics['precision']:>6.2f}%\n")
        f.write(f"   Recall:       {metrics['recall']:>6.2f}%\n")
        f.write(f"   Specificity:  {metrics['specificity']:>6.2f}%\n")
        f.write(f"   P-R F1:       {metrics['pr_f1']:>6.2f}%\n")
        f.write(f"   S-S F1:       {metrics['ss_f1']:>6.2f}%\n")
        f.write(f"   MAP:          {metrics['map']:>6.2f}%\n")
        f.write(f"   Accuracy:     {metrics['accuracy']:>6.2f}%  (Base Paper: 79.34±0.61)\n")
        f.write(f"   Kappa:        {metrics['kappa']:>6.2f}%\n")
        f.write(f"   ECE (10 bins): {metrics['ece_10']:.4f}\n")
        f.write(f"   Brier Score:   {metrics['brier']:.4f}\n")
        f.write("\n")
        
        # Per-class performance
        f.write("📈 PER-CLASS PERFORMANCE:\n")
        f.write("-"*70 + "\n")
        f.write(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'Accuracy':>10} {'F1':>10} {'Specificity':>12} {'Support':>8}\n")
        f.write("-"*70 + "\n")
        
        for i, class_name in enumerate(CLASS_NAMES):
            if i < len(metrics['support']):
                f.write(f"{class_name:<10} {metrics['per_class_precision'][i]:>9.2f}% "
                       f"{metrics['per_class_recall'][i]:>9.2f}% "
                       f"{metrics['per_class_accuracy'][i]:>9.2f}% "
                       f"{metrics['per_class_f1'][i]:>9.2f}% "
                       f"{metrics['per_class_specificity'][i]:>11.2f}% "
                       f"{metrics['support'][i]:>8d}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("🔍 CONCEPT INTERPRETABILITY ANALYSIS\n")
        f.write("="*70 + "\n\n")
        
        # Top concepts per class
        for class_name, analysis in class_concept_analysis.items():
            f.write(f"\n🏥 {class_name}:\n")
            f.write("   " + "-"*66 + "\n")
            
            top_indices = analysis['top_concept_indices'][:10]
            mean_acts = analysis['mean_activations']
            
            for rank, idx in enumerate(top_indices, 1):
                concept_text = concepts[idx] if idx < len(concepts) else f"Concept_{idx}"
                activation = mean_acts[idx]
                f.write(f"   {rank:2d}. {concept_text:<50} {activation:>8.3f}\n")
    
    print(f"💾 Detailed report saved to: {save_path}")


def evaluate_accuracy(model, data_loader, device, desc):
    """Evaluate plain top-1 accuracy for a given loader."""
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100.0 * correct / max(total, 1)


def save_timestamped_results(results, checkpoint_path, output_dir='results', train_acc=None, val_acc=None):
    """Save compact machine-readable evaluation outputs for cloud runs."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    metrics = results['metrics']
    summary = {
        'timestamp': timestamp,
        'checkpoint': checkpoint_path,
        'metrics': {
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'specificity': float(metrics['specificity']),
            'pr_f1': float(metrics['pr_f1']),
            'ss_f1': float(metrics['ss_f1']),
            'map': float(metrics['map']),
            'accuracy': float(metrics['accuracy']),
            'kappa': float(metrics['kappa']),
            'ece_10': float(metrics['ece_10']),
            'brier': float(metrics['brier'])
        },
        'overfitting': {
            'train_acc': None if train_acc is None else float(train_acc),
            'val_acc': None if val_acc is None else float(val_acc),
            'test_acc': float(metrics['accuracy']),
            'train_val_gap': None if (train_acc is None or val_acc is None) else float(train_acc - val_acc),
            'val_test_gap': None if val_acc is None else float(val_acc - metrics['accuracy'])
        }
    }

    json_path = os.path.join(output_dir, f'fundus_eval_summary_{timestamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    per_class_df = pd.DataFrame({
        'class_name': CLASS_NAMES[:len(metrics['support'])],
        'precision': metrics['per_class_precision'][:len(metrics['support'])],
        'recall': metrics['per_class_recall'][:len(metrics['support'])],
        'accuracy': metrics['per_class_accuracy'][:len(metrics['support'])],
        'f1': metrics['per_class_f1'][:len(metrics['support'])],
        'specificity': metrics['per_class_specificity'][:len(metrics['support'])],
        'support': metrics['support'][:len(metrics['support'])]
    })
    csv_path = os.path.join(output_dir, f'fundus_eval_per_class_{timestamp}.csv')
    per_class_df.to_csv(csv_path, index=False)

    print(f"💾 Timestamped JSON summary saved to: {json_path}")
    print(f"💾 Timestamped per-class CSV saved to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate fundus student model (V2)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint (.pth). If omitted, uses fundus_student_best.pth then fundus_student_last.pth')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use: cuda or cpu')
    parser.add_argument('--skip-overfitting', action='store_true',
                        help='Skip train/val overfitting analysis for faster evaluation')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Directory to save timestamped JSON/CSV outputs')
    args = parser.parse_args()

    print("="*70)
    print("🚀 FUNDUS STUDENT MODEL EVALUATION")
    print("="*70)
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load concepts
    print(f"\n📝 Loading concepts from: {cfg.CONCEPTS_PATH}")
    with open(cfg.CONCEPTS_PATH, 'r', encoding='utf-8') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"✅ Loaded {len(concepts)} concepts")
    
    # Resolve checkpoint path.
    # If user provides --checkpoint, use it directly; otherwise try best then last.
    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_student_best.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_student_last.pth')
    
    if not os.path.exists(checkpoint_path):
        if args.checkpoint is not None:
            print(f"\n❌ Checkpoint not found: {checkpoint_path}")
        else:
            print(f"\n❌ No checkpoint found at {cfg.CHECKPOINT_DIR}")
            print("   Please train the model first using: python train_fundus_student.py")
        return

    print(f"\n📌 Using checkpoint: {checkpoint_path}")
    
    model = load_model(checkpoint_path, concepts, device)
    
    # Load data
    print("\n📂 Loading test data...")
    train_loader, val_loader, test_loader = get_fundus_loaders(
        batch_size=cfg.FUNDUS_BATCH_SIZE
    )
    print(f"✅ Test set loaded: {len(test_loader.dataset)} samples")
    
    # Evaluate on test set
    results = evaluate_test_set(model, test_loader, device)
    
    # Analyze concept interpretability
    class_concept_analysis = analyze_concept_interpretability(results, concepts, top_k=10)
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_confusion_matrix(results['confusion_matrix'])
    plot_concept_heatmap(class_concept_analysis, concepts)
    
    # Save detailed report
    save_detailed_report(results, class_concept_analysis, concepts)

    train_acc = None
    val_acc = None
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    print(f"\n📈 Final Test Results:")
    print(f"   Accuracy: {results['metrics']['accuracy']:.2f}%")
    print(f"   P-R F1:   {results['metrics']['pr_f1']:.2f}%")
    print(f"   Kappa:    {results['metrics']['kappa']:.2f}%")
    print("\n📁 Generated files:")
    print("   - fundus_confusion_matrix.png")
    print("   - fundus_concept_heatmap.png")
    print("   - fundus_evaluation_report.txt")
    print("="*70)
    
    # Check for overfitting - Calculate actual accuracies (optional)
    if args.skip_overfitting:
        print("\n⏭️  Skipping overfitting analysis (--skip-overfitting set)")
    else:
        print("\n🔍 Overfitting Analysis:")
        print("   Calculating training accuracy...")
        train_acc = evaluate_accuracy(model, train_loader, device, "Evaluating training set")
        val_acc = evaluate_accuracy(model, val_loader, device, "Evaluating validation set")
        test_acc = results['metrics']['accuracy']

        print(f"   Training Accuracy:   {train_acc:.2f}%")
        print(f"   Validation Accuracy: {val_acc:.2f}%")
        print(f"   Test Accuracy:       {test_acc:.2f}%")
        print(f"   Train-Val Gap:       {train_acc - val_acc:.2f}%")
        print(f"   Val-Test Gap:        {val_acc - test_acc:.2f}%")

        if train_acc - val_acc > 10:
            print("\n⚠️  WARNING: Significant overfitting detected!")
            print("   Train-Val gap > 10%. Model may be memorizing training data.")
        elif train_acc - val_acc > 5:
            print("\n⚠️  Moderate overfitting detected.")
            print("   Train-Val gap > 5%. Consider more regularization.")
        else:
            print("\n✅ No significant overfitting detected.")

    save_timestamped_results(
        results,
        checkpoint_path=checkpoint_path,
        output_dir=args.output_dir,
        train_acc=train_acc,
        val_acc=val_acc
    )


if __name__ == "__main__":
    main()
