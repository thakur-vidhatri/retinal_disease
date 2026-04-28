"""
Comprehensive OCT Teacher Model Evaluation
- Test set accuracy
- Concept interpretability analysis
- Per-class performance
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import os

import config as cfg
from models_flair import create_oct_teacher
from data_loader import get_oct_loaders


# Class names
CLASS_NAMES = ['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL']


def load_model(checkpoint_path, concepts, device):
    """Load trained model from checkpoint"""
    print(f"\n📂 Loading model from: {checkpoint_path}")
    
    model = create_oct_teacher(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully!")
    if 'val_acc' in checkpoint:
        print(f"   Checkpoint validation accuracy: {checkpoint['val_acc']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"   Trained for {checkpoint['epoch']+1} epochs")
    
    return model


def evaluate_test_set(model, test_loader, device):
    """Evaluate model on test set"""
    print("\n" + "="*70)
    print("🧪 EVALUATING ON TEST SET")
    print("="*70)
    
    all_labels = []
    all_predictions = []
    all_concept_activations = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            # Get predictions and concept activations
            logits, concept_sims = model(images, return_concepts=True)
            _, predicted = logits.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_concept_activations.append(concept_sims.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_concept_activations = np.vstack(all_concept_activations)
    
    # Calculate metrics
    test_accuracy = accuracy_score(all_labels, all_predictions) * 100
    
    print(f"\n{'='*70}")
    print(f"🎯 TEST SET ACCURACY: {test_accuracy:.2f}%")
    print(f"{'='*70}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Classification report
    print("\n📊 DETAILED CLASSIFICATION REPORT:")
    print("="*70)
    report = classification_report(
        all_labels, 
        all_predictions, 
        target_names=CLASS_NAMES,
        digits=3
    )
    print(report)
    
    # Per-class accuracy
    print("\n📈 PER-CLASS ACCURACY:")
    print("="*70)
    for i, class_name in enumerate(CLASS_NAMES):
        class_mask = all_labels == i
        if class_mask.sum() > 0:
            class_acc = (all_predictions[class_mask] == i).sum() / class_mask.sum() * 100
            class_count = class_mask.sum()
            print(f"   {class_name:8s}: {class_acc:6.2f}% ({class_count:4d} samples)")
    
    return {
        'accuracy': test_accuracy,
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
    
    concept_activations = results['concept_activations']  # (n_samples, n_concepts)
    labels = results['labels']
    
    print(f"\n📊 Analyzing top {top_k} concepts for each disease class...")
    
    class_concept_analysis = {}
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        # Get samples from this class
        class_mask = labels == class_idx
        
        if class_mask.sum() == 0:
            print(f"\n⚠️  {class_name}: No samples in test set")
            continue
        
        class_activations = concept_activations[class_mask]  # (n_class_samples, n_concepts)
        
        # Average activation for each concept in this class
        mean_activations = class_activations.mean(axis=0)  # (n_concepts,)
        
        # Get top-k concepts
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


def plot_confusion_matrix(cm, save_path='oct_confusion_matrix.png'):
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
    plt.title('OCT Teacher - Test Set Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Confusion matrix saved to: {save_path}")
    plt.close()


def plot_concept_heatmap(class_concept_analysis, concepts, save_path='oct_concept_heatmap.png'):
    """Plot heatmap of top concepts per class"""
    # Create matrix of top concept activations
    top_k = 15  # Show top 15 concepts
    
    # Collect all top concepts across classes
    all_top_concepts = set()
    for class_name, analysis in class_concept_analysis.items():
        all_top_concepts.update(analysis['top_concept_indices'][:top_k])
    
    all_top_concepts = sorted(all_top_concepts)
    
    # Build matrix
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
    
    # Plot
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Truncate long concept names
    concept_labels = []
    for idx in all_top_concepts:
        if idx < len(concepts):
            concept_text = concepts[idx]
            # Truncate if too long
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
    
    plt.title('OCT Teacher - Concept Activation Heatmap by Disease Class', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Medical Concepts', fontsize=12)
    plt.ylabel('Disease Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"💾 Concept heatmap saved to: {save_path}")
    plt.close()


def save_detailed_report(results, class_concept_analysis, concepts, save_path='oct_evaluation_report.txt'):
    """Save detailed text report"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("OCT TEACHER MODEL - COMPREHENSIVE EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        
        # Overall accuracy
        f.write(f"🎯 TEST ACCURACY: {results['accuracy']:.2f}%\n\n")
        
        # Per-class performance
        f.write("📊 PER-CLASS PERFORMANCE:\n")
        f.write("-"*70 + "\n")
        labels = results['labels']
        predictions = results['predictions']
        
        for i, class_name in enumerate(CLASS_NAMES):
            class_mask = labels == i
            if class_mask.sum() > 0:
                class_acc = (predictions[class_mask] == i).sum() / class_mask.sum() * 100
                class_count = class_mask.sum()
                f.write(f"   {class_name:8s}: {class_acc:6.2f}% ({class_count:4d} samples)\n")
        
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


def main():
    print("="*70)
    print("🚀 OCT TEACHER MODEL EVALUATION")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load concepts
    print(f"\n📝 Loading concepts from: {cfg.CONCEPTS_PATH}")
    with open(cfg.CONCEPTS_PATH, 'r', encoding='utf-8') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"✅ Loaded {len(concepts)} concepts")
    
    # Load model (try best, fallback to last)
    checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_best.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_last.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"\n❌ No checkpoint found at {cfg.CHECKPOINT_DIR}")
        print("   Please train the model first using: python train_oct_teacher.py")
        return
    
    model = load_model(checkpoint_path, concepts, device)
    
    # Load data
    print("\n📂 Loading test data...")
    train_loader, val_loader, test_loader = get_oct_loaders(batch_size=cfg.OCT_BATCH_SIZE)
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
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    print(f"\n📈 Final Test Accuracy: {results['accuracy']:.2f}%")
    print("\n📁 Generated files:")
    print("   - oct_confusion_matrix.png")
    print("   - oct_concept_heatmap.png")
    print("   - oct_evaluation_report.txt")
    print("="*70)


if __name__ == "__main__":
    main()
