"""
Evaluate V3 Model on Combined OOD Test Set
Tests OSR capability on mixed known + unknown classes

Dataset: unseen/combined_ood_test.csv
- Known classes (ood_label=0): AMD, CSC, DR, ERM, RVO, NORMAL, GCL
- Unknown classes (ood_label=1): Disc Edema, Macular Scar, Retinal Detachment, Retinitis Pigmentosa
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse
from datetime import datetime
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from scipy.stats import mannwhitneyu

import config as cfg
from models_flair import create_fundus_student


KNOWN_CLASS_NAMES = ['AMD', 'CSC', 'DR', 'ERM', 'RVO', 'NORMAL', 'GCL']


class CombinedOODDataset(Dataset):
    """Dataset for combined known + unknown classes"""
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label = row['label']
        ood_label = row['ood_label']
        
        # Fix path for known images (only filename) vs unseen images (full path)
        if not os.path.isabs(img_path) and not img_path.startswith('unseen'):
            # Known images - need to prepend the fundus images directory
            img_path = os.path.join('merged_datasets', 'fundus', 'images', img_path)
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label, ood_label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), label, ood_label


def compute_scores(model, data_loader, device):
    """Compute confidence scores, predictions, and entropy."""
    model.eval()
    
    all_confidences = []
    all_predictions = []
    all_true_labels = []
    all_ood_labels = []
    all_entropies = []
    
    with torch.no_grad():
        for images, labels, ood_labels in tqdm(data_loader, desc='Computing scores'):
            images = images.to(device)
            
            # Forward pass
            logits, _ = model(images, return_concepts=True)
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = torch.max(probs, dim=1)
            entropies = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            
            all_confidences.append(max_probs.cpu().numpy())
            all_predictions.append(preds.cpu().numpy())
            all_true_labels.append(labels.cpu().numpy())
            all_ood_labels.append(ood_labels.cpu().numpy())
            all_entropies.append(entropies.cpu().numpy())
    
    return (np.concatenate(all_confidences), 
            np.concatenate(all_predictions),
            np.concatenate(all_true_labels),
            np.concatenate(all_ood_labels),
            np.concatenate(all_entropies))


def calibrate_entropy_threshold(known_entropies, target_keep=0.90):
    """Choose entropy threshold so target_keep fraction of known samples are accepted."""
    if len(known_entropies) == 0:
        return np.inf
    q = min(max(target_keep, 0.0), 1.0)
    return float(np.quantile(known_entropies, q))


def evaluate_combined_ood(
    checkpoint_path,
    csv_path='unseen/combined_ood_test.csv',
    save_dir='ood_results',
    override_threshold=None,
    use_entropy_rejection=False,
    entropy_threshold=None,
    entropy_keep=0.90,
    report_file=None
):
    """Main evaluation function"""
    
    print("="*70)
    print("EVALUATING V3 MODEL ON COMBINED OOD TEST SET")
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
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Get OSR threshold
    checkpoint_threshold = checkpoint.get('osr_threshold', 0.90)
    osr_threshold = float(override_threshold) if override_threshold is not None else float(checkpoint_threshold)
    print(f"✅ Model loaded successfully")
    print(f"   OSR Threshold (checkpoint): {checkpoint_threshold:.4f}")
    if override_threshold is not None:
        print(f"   OSR Threshold (override):  {osr_threshold:.4f}")
    
    # Load combined dataset
    print(f"\n" + "="*70)
    print("LOADING COMBINED OOD DATASET")
    print("="*70)
    
    if not os.path.exists(csv_path):
        print(f"\n❌ Combined dataset not found: {csv_path}")
        print(f"   Run: python prepare_combined_ood_test.py")
        return
    
    df = pd.read_csv(csv_path)
    print(f"\nDataset: {csv_path}")
    print(f"  Total samples: {len(df)}")
    print(f"  Known (ood_label=0): {(df['ood_label']==0).sum()}")
    print(f"  Unknown (ood_label=1): {(df['ood_label']==1).sum()}")
    
    # Create dataloader
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = CombinedOODDataset(csv_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Compute scores
    print(f"\n" + "="*70)
    print("COMPUTING CONFIDENCE SCORES")
    print("="*70)
    
    confidences, predictions, true_labels, ood_labels, entropies = compute_scores(model, dataloader, device)
    
    # Separate known and unknown
    known_mask = (ood_labels == 0)
    unknown_mask = (ood_labels == 1)
    
    known_confidences = confidences[known_mask]
    known_predictions = predictions[known_mask]
    known_labels = true_labels[known_mask]
    
    unknown_confidences = confidences[unknown_mask]
    known_entropies = entropies[known_mask]
    unknown_entropies = entropies[unknown_mask]
    
    print(f"\nKnown samples: {known_mask.sum()}")
    print(f"  Confidence: {known_confidences.mean():.4f} ± {known_confidences.std():.4f}")
    print(f"  Range: [{known_confidences.min():.4f}, {known_confidences.max():.4f}]")
    
    print(f"\nUnknown samples: {unknown_mask.sum()}")
    print(f"  Confidence: {unknown_confidences.mean():.4f} ± {unknown_confidences.std():.4f}")
    print(f"  Range: [{unknown_confidences.min():.4f}, {unknown_confidences.max():.4f}]")

    print(f"\nKnown entropy: {known_entropies.mean():.4f} ± {known_entropies.std():.4f}")
    print(f"Unknown entropy: {unknown_entropies.mean():.4f} ± {unknown_entropies.std():.4f}")

    if use_entropy_rejection:
        if entropy_threshold is None:
            entropy_threshold = calibrate_entropy_threshold(known_entropies, target_keep=entropy_keep)
            print(f"Entropy threshold (calibrated from known, keep={entropy_keep:.2f}): {entropy_threshold:.4f}")
        else:
            entropy_threshold = float(entropy_threshold)
            print(f"Entropy threshold (override): {entropy_threshold:.4f}")
    
    # ========================================
    # EVALUATE OOD DETECTION
    # ========================================
    print(f"\n" + "="*70)
    print("OOD DETECTION METRICS")
    print("="*70)
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(ood_labels, confidences, pos_label=0)  # pos_label=0 means known is positive
    roc_auc = auc(fpr, tpr)
    
    # FPR@95TPR
    target_tpr = 0.95
    idx_95 = np.argmin(np.abs(tpr - target_tpr))
    fpr_at_95_tpr = fpr[idx_95]
    
    print(f"\n📊 OOD Detection Performance:")
    print(f"   AUROC: {roc_auc:.4f} {'✅ Excellent' if roc_auc > 0.90 else '✅ Good' if roc_auc > 0.80 else '⚠️ Moderate'}")
    print(f"   FPR@95%TPR: {fpr_at_95_tpr*100:.2f}% {'✅' if fpr_at_95_tpr < 0.10 else '⚠️'}")
    
    # At calibrated threshold
    known_accept_mask = known_confidences >= osr_threshold
    unknown_accept_mask = unknown_confidences >= osr_threshold

    if use_entropy_rejection:
        known_accept_mask = known_accept_mask & (known_entropies <= entropy_threshold)
        unknown_accept_mask = unknown_accept_mask & (unknown_entropies <= entropy_threshold)

    known_accepted = known_accept_mask.sum()
    known_rejected = (~known_accept_mask).sum()
    unknown_accepted = unknown_accept_mask.sum()
    unknown_rejected = (~unknown_accept_mask).sum()
    
    tpr_at_threshold = known_accepted / len(known_confidences)
    tnr_at_threshold = unknown_rejected / len(unknown_confidences)
    fpr_at_threshold = unknown_accepted / len(unknown_confidences)
    
    mode_desc = f"confidence >= {osr_threshold:.4f}"
    if use_entropy_rejection:
        mode_desc += f" and entropy <= {entropy_threshold:.4f}"
    print(f"\n📊 Acceptance Rule: {mode_desc}")
    print(f"📊 At Threshold = {osr_threshold:.4f}:")
    print(f"   Known accepted:  {known_accepted}/{len(known_confidences)} ({tpr_at_threshold*100:.2f}%) ✅")
    print(f"   Known rejected:  {known_rejected}/{len(known_confidences)} ({(1-tpr_at_threshold)*100:.2f}%)")
    print(f"   Unknown accepted: {unknown_accepted}/{len(unknown_confidences)} ({fpr_at_threshold*100:.2f}%) ❌")
    print(f"   Unknown rejected: {unknown_rejected}/{len(unknown_confidences)} ({tnr_at_threshold*100:.2f}%) ✅")

    # Per-class known accuracy (overall known and accepted-known)
    per_class_stats = []
    print("\n📊 Per-Class Known Accuracy:")
    print(f"{'Class':<10} {'Known Acc':>12} {'Accepted Acc':>14} {'Known N':>10} {'Accepted N':>12}")
    print("-" * 70)
    for cls in range(cfg.NUM_CLASSES):
        class_mask = (known_labels == cls)
        class_total = int(class_mask.sum())
        if class_total == 0:
            continue

        class_correct = int((known_predictions[class_mask] == known_labels[class_mask]).sum())
        class_acc = 100.0 * class_correct / class_total

        class_accept_mask = class_mask & known_accept_mask
        class_accepted = int(class_accept_mask.sum())
        if class_accepted > 0:
            class_accepted_correct = int((known_predictions[class_accept_mask] == known_labels[class_accept_mask]).sum())
            class_accepted_acc = 100.0 * class_accepted_correct / class_accepted
            accepted_str = f"{class_accepted_acc:.2f}%"
        else:
            class_accepted_acc = None
            accepted_str = "N/A"

        class_name = KNOWN_CLASS_NAMES[cls] if cls < len(KNOWN_CLASS_NAMES) else f"Class_{cls}"
        print(f"{class_name:<10} {class_acc:>11.2f}% {accepted_str:>14} {class_total:>10d} {class_accepted:>12d}")

        per_class_stats.append({
            'class_id': cls,
            'class_name': class_name,
            'known_total': class_total,
            'known_accuracy': class_acc,
            'accepted_total': class_accepted,
            'accepted_accuracy': class_accepted_acc
        })
    
    # Accuracy on accepted known samples
    if known_accept_mask.sum() > 0:
        known_accepted_correct = (known_predictions[known_accept_mask] == known_labels[known_accept_mask]).sum()
        accuracy_on_accepted = known_accepted_correct / known_accept_mask.sum() * 100
        print(f"\n📊 Known Classes Performance:")
        print(f"   Accuracy on accepted: {accuracy_on_accepted:.2f}%")
    
    # Statistical significance
    statistic, p_value = mannwhitneyu(known_confidences, unknown_confidences, alternative='greater')
    print(f"\n📊 Statistical Test (Mann-Whitney U):")
    print(f"   p-value: {p_value:.2e}")
    if p_value < 0.001:
        print(f"   ✅ HIGHLY SIGNIFICANT: Distributions clearly separable!")
    elif p_value < 0.05:
        print(f"   ✅ SIGNIFICANT: Distributions differ")
    else:
        print(f"   ⚠️ NOT SIGNIFICANT")
    
    # Confidence gap
    conf_gap = known_confidences.mean() - unknown_confidences.mean()
    print(f"\n📊 Confidence Gap:")
    print(f"   Known mean - Unknown mean: {conf_gap:.4f} {'✅' if conf_gap > 0.10 else '⚠️'}")
    
    # ========================================
    # VISUALIZATIONS
    # ========================================
    print(f"\n" + "="*70)
    print("GENERATING PLOTS")
    print("="*70)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot 1: Confidence distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    ax1.hist(known_confidences, bins=50, alpha=0.6, label=f'Known (n={len(known_confidences)})', 
             color='green', edgecolor='black', density=True)
    ax1.hist(unknown_confidences, bins=50, alpha=0.6, label=f'Unknown (n={len(unknown_confidences)})', 
             color='red', edgecolor='black', density=True)
    ax1.axvline(osr_threshold, color='blue', linestyle='--', linewidth=2, label=f'Threshold={osr_threshold:.3f}')
    ax1.set_xlabel('Confidence', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Confidence Distribution: Known vs Unknown', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Box plots
    ax2 = axes[1]
    bp = ax2.boxplot([known_confidences, unknown_confidences], labels=['Known', 'Unknown'], patch_artist=True)
    bp['boxes'][0].set_facecolor('green')
    bp['boxes'][1].set_facecolor('red')
    ax2.axhline(osr_threshold, color='blue', linestyle='--', linewidth=2, label=f'Threshold={osr_threshold:.3f}')
    ax2.set_ylabel('Confidence', fontsize=12)
    ax2.set_title('Confidence Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'combined_ood_confidence_distribution.png'), dpi=300, bbox_inches='tight')
    print(f"✅ Confidence distribution saved")
    plt.close()
    
    # Plot 2: ROC curve
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUROC = {roc_auc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.scatter([fpr_at_95_tpr], [0.95], color='red', s=100, zorder=5, label=f'FPR@95%TPR = {fpr_at_95_tpr:.4f}')
    ax.set_xlabel('False Positive Rate (Unknown Accepted)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Known Accepted)', fontsize=12)
    ax.set_title('ROC Curve: Known vs Unknown Detection', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'combined_ood_roc_curve.png'), dpi=300, bbox_inches='tight')
    print(f"✅ ROC curve saved")
    plt.close()
    
    print(f"\n🎉 Evaluation complete!")
    print(f"📁 Results saved to: {save_dir}/")
    print("="*70)

    if report_file is not None:
        report_dir = os.path.dirname(report_file)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(report_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "="*70 + "\n")
            f.write(f"V3 COMBINED OOD EVALUATION - {timestamp}\n")
            f.write("="*70 + "\n")
            f.write(f"checkpoint: {checkpoint_path}\n")
            f.write(f"dataset: {csv_path}\n")
            f.write(f"samples_total: {len(df)}\n")
            f.write(f"known_samples: {(df['ood_label']==0).sum()}\n")
            f.write(f"unknown_samples: {(df['ood_label']==1).sum()}\n")
            f.write(f"threshold_checkpoint: {checkpoint_threshold:.4f}\n")
            f.write(f"threshold_used: {osr_threshold:.4f}\n")
            if use_entropy_rejection:
                f.write(f"entropy_threshold_used: {float(entropy_threshold):.4f}\n")
                f.write(f"entropy_keep: {entropy_keep:.2f}\n")
            else:
                f.write("entropy_threshold_used: disabled\n")
            f.write(f"auroc: {roc_auc:.4f}\n")
            f.write(f"fpr_at_95_tpr: {fpr_at_95_tpr*100:.2f}%\n")
            f.write(f"known_accepted: {known_accepted}/{len(known_confidences)} ({tpr_at_threshold*100:.2f}%)\n")
            f.write(f"known_rejected: {known_rejected}/{len(known_confidences)} ({(1-tpr_at_threshold)*100:.2f}%)\n")
            f.write(f"unknown_accepted: {unknown_accepted}/{len(unknown_confidences)} ({fpr_at_threshold*100:.2f}%)\n")
            f.write(f"unknown_rejected: {unknown_rejected}/{len(unknown_confidences)} ({tnr_at_threshold*100:.2f}%)\n")
            if known_accept_mask.sum() > 0:
                f.write(f"known_accuracy_on_accepted: {accuracy_on_accepted:.2f}%\n")
            else:
                f.write("known_accuracy_on_accepted: N/A\n")

            f.write("\nper_class_known_accuracy:\n")
            f.write(f"{'class_name':<12} {'known_acc':>10} {'accepted_acc':>14} {'known_n':>10} {'accepted_n':>12}\n")
            for row in per_class_stats:
                accepted_acc_str = f"{row['accepted_accuracy']:.2f}%" if row['accepted_accuracy'] is not None else "N/A"
                f.write(
                    f"{row['class_name']:<12} "
                    f"{row['known_accuracy']:>9.2f}% "
                    f"{accepted_acc_str:>14} "
                    f"{row['known_total']:>10d} "
                    f"{row['accepted_total']:>12d}\n"
                )

        print(f"📝 Summary saved to: {report_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate V3 on combined known+unknown test set')
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/fundus_v3_osr.pth',
                       help='Path to V3 checkpoint')
    parser.add_argument('--csv', type=str,
                       default='unseen/combined_ood_test.csv',
                       help='Path to combined OOD CSV')
    parser.add_argument('--save-dir', type=str, default='ood_results',
                       help='Directory to save results')
    parser.add_argument('--override-threshold', type=float, default=None,
                       help='Override checkpoint OSR threshold for acceptance')
    parser.add_argument('--use-entropy-rejection', action='store_true',
                       help='Enable dual rule: confidence threshold + entropy threshold')
    parser.add_argument('--entropy-threshold', type=float, default=None,
                       help='Manual entropy threshold. Lower is stricter. If omitted, auto-calibrated from known samples')
    parser.add_argument('--entropy-keep', type=float, default=0.90,
                       help='When auto-calibrating entropy threshold, keep this fraction of known samples')
    parser.add_argument('--report-file', type=str, default=None,
                       help='Optional txt file path to append evaluation summary')
    
    args = parser.parse_args()
    
    evaluate_combined_ood(
        checkpoint_path=args.checkpoint,
        csv_path=args.csv,
        save_dir=args.save_dir,
        override_threshold=args.override_threshold,
        use_entropy_rejection=args.use_entropy_rejection,
        entropy_threshold=args.entropy_threshold,
        entropy_keep=args.entropy_keep,
        report_file=args.report_file
    )
