"""
Train Fundus Student Model V3 with OSR (Open-Set Recognition)
V3 = V2 (CB-Focal + GPD + LCD + Macro-F1) + OSR capability
Training is IDENTICAL to V2, but adds OSR threshold calibration
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import wandb
import os
from datetime import datetime
import numpy as np
import argparse
from sklearn.metrics import f1_score

import config as cfg
from models_flair import create_oct_teacher, create_fundus_student, create_distillation_model
from data_loader_fundus import get_fundus_loaders  # NOISE-AUGMENTED training
from losses import MultiEyeLoss
import pandas as pd


def unpack_batch_with_ood(batch, device):
    """Support both (images, labels) and (images, labels, ood_labels) loaders."""
    if len(batch) == 3:
        images, labels, ood_labels = batch
    else:
        images, labels = batch
        ood_labels = torch.zeros_like(labels)

    return images.to(device), labels.to(device), ood_labels.to(device)


def unknown_confidence_penalty(student_logits, unknown_mask):
    """Penalize high confidence on unknown samples."""
    if unknown_mask.sum() == 0:
        return student_logits.new_zeros(())

    probs_unknown = torch.softmax(student_logits[unknown_mask], dim=1)
    max_probs_unknown = probs_unknown.max(dim=1).values
    return max_probs_unknown.mean()


def compute_osr_scores(model, data_loader, device):
    """
    Compute OSR confidence scores for threshold calibration
    Uses maximum softmax probability as confidence
    
    Args:
        model: trained model
        data_loader: validation or test loader
        device: cuda or cpu
    
    Returns:
        confidences: (N,) - max softmax probabilities
        predictions: (N,) - predicted classes
        labels: (N,) - ground truth labels
        concept_entropies: (N,) - entropy of concept activations
    """
    model.eval()
    
    all_confidences = []
    all_predictions = []
    all_labels = []
    all_concept_entropies = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Computing OSR scores'):
            images, labels, _ = unpack_batch_with_ood(batch, device)
            
            # Forward pass with concepts
            logits, concept_similarities = model(images, return_concepts=True)
            
            # Softmax probabilities
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = torch.max(probs, dim=1)
            
            # Concept activation entropy (alternative confidence measure)
            concept_probs = torch.softmax(concept_similarities, dim=1)
            concept_entropy = -torch.sum(concept_probs * torch.log(concept_probs + 1e-8), dim=1)
            
            all_confidences.append(max_probs.cpu().numpy())
            all_predictions.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_concept_entropies.append(concept_entropy.cpu().numpy())
    
    confidences = np.concatenate(all_confidences)
    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)
    concept_entropies = np.concatenate(all_concept_entropies)
    
    return confidences, predictions, labels, concept_entropies


def calibrate_osr_threshold(confidences, predictions, labels, target_tpr=0.95, min_threshold=0.70):
    """
    Find optimal OSR threshold that maintains target TPR (True Positive Rate)
    on known classes
    
    Args:
        confidences: (N,) - confidence scores (max softmax prob)
        predictions: (N,) - predicted classes
        labels: (N,) - ground truth labels
        target_tpr: desired true positive rate on known classes (default 95%)
    
    Returns:
        threshold: confidence threshold for OSR
        metrics: dict with TPR, accuracy at threshold
    """
    # Find correct predictions
    correct = (predictions == labels)
    
    # Sort confidences of correct predictions
    correct_confidences = confidences[correct]
    correct_confidences_sorted = np.sort(correct_confidences)

    if len(correct_confidences_sorted) == 0:
        threshold = max(1.0, min_threshold)
        metrics = {
            'threshold': threshold,
            'tpr': 0.0,
            'accuracy_on_accepted': 0.0,
            'rejection_rate': 1.0,
            'num_accepted': 0,
            'num_rejected': len(confidences)
        }
        return threshold, metrics
    
    # Find threshold at target TPR
    threshold_idx = int((1 - target_tpr) * len(correct_confidences_sorted))
    threshold_idx = min(max(threshold_idx, 0), len(correct_confidences_sorted) - 1)
    threshold = correct_confidences_sorted[threshold_idx]
    threshold = max(float(threshold), float(min_threshold))
    
    # Compute metrics at this threshold
    accepted = confidences >= threshold
    accepted_correct = correct & accepted
    
    tpr = accepted_correct.sum() / max(correct.sum(), 1)
    accuracy_on_accepted = accepted_correct.sum() / accepted.sum() if accepted.sum() > 0 else 0
    rejection_rate = (~accepted).sum() / len(accepted)
    
    metrics = {
        'threshold': threshold,
        'tpr': tpr,
        'accuracy_on_accepted': accuracy_on_accepted,
        'rejection_rate': rejection_rate,
        'num_accepted': accepted.sum(),
        'num_rejected': (~accepted).sum()
    }
    
    return threshold, metrics


def evaluate_with_osr(model, data_loader, threshold, device):
    """
    Evaluate model with OSR (reject samples below threshold)
    
    Args:
        model: trained model
        data_loader: test loader
        threshold: confidence threshold
        device: cuda or cpu
    
    Returns:
        metrics: dict with accuracy, F1, rejection rate
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_confidences = []
    all_accepted = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating with OSR'):
            images, labels, _ = unpack_batch_with_ood(batch, device)
            
            # Forward pass
            logits, _ = model(images, return_concepts=True)
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = torch.max(probs, dim=1)
            
            # Accept/reject based on threshold
            accepted = max_probs >= threshold
            
            all_predictions.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_confidences.append(max_probs.cpu().numpy())
            all_accepted.append(accepted.cpu().numpy())
    
    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)
    confidences = np.concatenate(all_confidences)
    accepted = np.concatenate(all_accepted)
    
    # Metrics on accepted samples only
    accepted_preds = predictions[accepted]
    accepted_labels = labels[accepted]
    
    if len(accepted_preds) > 0:
        accuracy = (accepted_preds == accepted_labels).mean() * 100
        macro_f1 = f1_score(accepted_labels, accepted_preds, average='macro') * 100
    else:
        accuracy = 0
        macro_f1 = 0
    
    # Overall metrics
    rejection_rate = (~accepted).sum() / len(accepted) * 100
    
    metrics = {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'rejection_rate': rejection_rate,
        'num_accepted': accepted.sum(),
        'num_rejected': (~accepted).sum(),
        'mean_confidence': confidences.mean(),
        'mean_confidence_accepted': confidences[accepted].mean() if accepted.sum() > 0 else 0,
        'mean_confidence_rejected': confidences[~accepted].mean() if (~accepted).sum() > 0 else 0
    }
    
    return metrics


def train_fundus_student_v3(target_tpr=0.85, unknown_loss_weight=0.20, min_threshold=0.70):
    """
    Train V3: Identical to V2 training, then add OSR threshold calibration
    """
    print("="*70)
    print("🎓 TRAINING FUNDUS STUDENT V3 (V2 + OSR)")
    print("="*70)
    print(f"V3 = V2 (CB-Focal + GPD + LCD + Macro-F1) + OSR capability")
    print(f"Training phase identical to V2, adds OSR calibration at end")
    print(f"OSR calibration target TPR: {target_tpr:.2f}")
    print(f"Unknown confidence penalty weight: {unknown_loss_weight:.3f}")
    print(f"Minimum OSR threshold floor: {min_threshold:.2f}")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"Loaded {len(concepts)} concepts")
    
    # Load OCT teacher
    print("\n" + "="*70)
    print("LOADING OCT TEACHER MODEL")
    print("="*70)
    teacher_checkpoint = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_best.pth')
    
    if not os.path.exists(teacher_checkpoint):
        print(f"❌ ERROR: OCT teacher checkpoint not found!")
        print(f"   Expected: {teacher_checkpoint}")
        return
    
    teacher = create_oct_teacher(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    checkpoint = torch.load(teacher_checkpoint, map_location=device, weights_only=False)
    teacher.load_state_dict(checkpoint['model_state_dict'], strict=False)
    teacher = teacher.to(device)
    teacher.eval()
    
    print(f"✅ OCT teacher loaded from: {teacher_checkpoint}")
    print(f"   Teacher validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Create fundus student
    print("\n" + "="*70)
    print("CREATING FUNDUS STUDENT V3 MODEL")
    print("="*70)
    student = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    student = student.to(device)
    
    # Create distillation model
    distill_model = create_distillation_model(student, teacher)
    distill_model = distill_model.to(device)
    
    # Data loaders
    print("\n" + "="*70)
    print("LOADING FUNDUS DATA")
    print("="*70)
    
    fundus_csv = os.path.join(cfg.FUNDUS_DATA_PATH, 'labels_single.csv')
    if not os.path.exists(fundus_csv):
        print(f"❌ ERROR: Fundus data not found!")
        return
    
    train_loader, val_loader, test_loader = get_fundus_loaders(batch_size=cfg.FUNDUS_BATCH_SIZE)
    
    # Compute class distribution for CB-Focal Loss
    print("\n" + "="*70)
    print("COMPUTING CLASS DISTRIBUTION FOR CB-FOCAL LOSS")
    print("="*70)
    df = pd.read_csv(fundus_csv)
    samples_per_class = df['label'].value_counts().sort_index().values
    print(f"Samples per class: {samples_per_class}")
    
    # Loss function with CB-Focal
    criterion = MultiEyeLoss(
        samples_per_class=samples_per_class,
        alpha_cls=cfg.ALPHA_CLS,
        alpha_gpd=cfg.ALPHA_GPD,
        alpha_lcd=cfg.ALPHA_LCD,
        temperature=cfg.TEMPERATURE,
        use_cb_focal=True,  # Enable Class-Balanced Focal Loss
        cb_beta=cfg.CB_BETA,
        focal_gamma=cfg.FOCAL_GAMMA
    ).to(device)
    
    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, student.parameters()),
        lr=cfg.FUNDUS_LEARNING_RATE,
        weight_decay=cfg.FUNDUS_WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    # Mixed precision training (only enabled if CUDA is available)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    
    # Check for existing checkpoint to resume training (prefer last, fallback to best)
    last_checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_last.pth')
    resume_checkpoint_path = last_checkpoint_path if os.path.exists(last_checkpoint_path) else os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_best.pth')
    start_epoch = 0
    best_val_f1 = 0
    patience_counter = 0
    patience_limit = 15
    best_osr_threshold = 0.90
    
    if os.path.exists(resume_checkpoint_path):
        print("\n" + "="*70)
        print("RESUMING FROM CHECKPOINT")
        print("="*70)
        resume_ckpt = torch.load(resume_checkpoint_path, map_location=device, weights_only=False)
        student.load_state_dict(resume_ckpt['model_state_dict'])
        optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
        start_epoch = resume_ckpt['epoch']
        best_val_f1 = resume_ckpt.get('best_val_f1', resume_ckpt.get('val_macro_f1', 0))
        
        print(f"✅ Resumed from epoch {start_epoch}")
        print(f"   Best validation Macro-F1: {best_val_f1:.2f}%")
        print(f"   Continuing training from epoch {start_epoch + 1}")
        print("="*70)
    
    # Initialize wandb
    wandb.init(
        project='multieye-fundus-v3-osr',
        config={
            'model': 'fundus_student_v3',
            'epochs': cfg.FUNDUS_EPOCHS,
            'batch_size': cfg.FUNDUS_BATCH_SIZE,
            'lr': cfg.FUNDUS_LEARNING_RATE,
            'weight_decay': cfg.FUNDUS_WEIGHT_DECAY,
            'loss_weights': f'CLS={cfg.ALPHA_CLS}, GPD={cfg.ALPHA_GPD}, LCD={cfg.ALPHA_LCD}',
            'cb_beta': cfg.CB_BETA,
            'focal_gamma': cfg.FOCAL_GAMMA,
            'early_stopping': 'Macro-F1',
            'osr_enabled': True,
            'target_tpr': target_tpr,
            'unknown_loss_weight': unknown_loss_weight,
            'min_threshold': min_threshold,
            'resumed': start_epoch > 0
        }
    )
    
    # Training loop with OSR monitoring
    print("\n" + "="*70)
    print("STARTING TRAINING (V3 = V2 + OSR-AWARE)")
    print("="*70)
    print("💡 OSR metrics will be monitored during validation")
    print("💡 This helps model learn better feature separation")
    print("💡 Unknown samples (if provided by loader) are trained with confidence suppression")
    print("="*70)
    
    for epoch in range(start_epoch, cfg.FUNDUS_EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{cfg.FUNDUS_EPOCHS}")
        print(f"{'='*70}")
        
        # Training phase
        student.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        train_bar = tqdm(train_loader, desc='Training')
        for batch_idx, batch in enumerate(train_bar):
            images, labels, ood_labels = unpack_batch_with_ood(batch, device)
            known_mask = (ood_labels == 0)
            unknown_mask = (ood_labels == 1)
            
            optimizer.zero_grad()
            
            with autocast(device_type='cuda', enabled=torch.cuda.is_available()):
                # Forward pass with distillation
                outputs = distill_model(images, images)  # Using same images for both modalities
                
                # Unpack distillation outputs
                (student_logits, student_concepts, student_multi_concepts,
                 teacher_logits, teacher_concepts, teacher_multi_concepts) = outputs
                
                # Distillation/classification is defined for known samples only.
                if known_mask.sum() > 0:
                    loss_known, _ = criterion(
                        student_logits[known_mask],
                        student_concepts[known_mask],
                        student_multi_concepts[known_mask],
                        teacher_logits[known_mask],
                        teacher_concepts[known_mask],
                        teacher_multi_concepts[known_mask],
                        labels[known_mask]
                    )
                else:
                    loss_known = student_logits.new_zeros(())

                loss_unknown = unknown_confidence_penalty(student_logits, unknown_mask)
                loss = loss_known + unknown_loss_weight * loss_unknown
            
            # Backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            # Metrics (student_logits already extracted above)
            _, predicted = torch.max(student_logits, 1)
            if known_mask.sum() > 0:
                train_total += known_mask.sum().item()
                train_correct += (predicted[known_mask] == labels[known_mask]).sum().item()
            train_loss += loss.item()
            
            # Update progress bar
            train_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc_known': f"{100.*train_correct/max(train_total,1):.2f}%",
                'unk_pen': f"{loss_unknown.item():.4f}"
            })
        
        train_acc = 100. * train_correct / max(train_total, 1)
        train_loss_avg = train_loss / len(train_loader)
        
        # Validation phase with Macro-F1 + OSR monitoring
        student.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        all_confidences = []  # Track confidences for OSR
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                images, labels, ood_labels = unpack_batch_with_ood(batch, device)
                known_mask = (ood_labels == 0)
                unknown_mask = (ood_labels == 1)
                
                with autocast(device_type='cuda', enabled=torch.cuda.is_available()):
                    outputs = distill_model(images, images)
                    
                    # Unpack distillation outputs
                    (student_logits, student_concepts, student_multi_concepts,
                     teacher_logits, teacher_concepts, teacher_multi_concepts) = outputs
                    
                    if known_mask.sum() > 0:
                        loss_known, _ = criterion(
                            student_logits[known_mask],
                            student_concepts[known_mask],
                            student_multi_concepts[known_mask],
                            teacher_logits[known_mask],
                            teacher_concepts[known_mask],
                            teacher_multi_concepts[known_mask],
                            labels[known_mask]
                        )
                    else:
                        loss_known = student_logits.new_zeros(())

                    loss_unknown = unknown_confidence_penalty(student_logits, unknown_mask)
                    loss = loss_known + unknown_loss_weight * loss_unknown
                
                # Extract student logits (already unpacked above)
                probs = torch.softmax(student_logits, dim=1)
                max_probs, predicted = torch.max(probs, 1)
                
                if known_mask.sum() > 0:
                    val_total += known_mask.sum().item()
                    val_correct += (predicted[known_mask] == labels[known_mask]).sum().item()
                val_loss += loss.item()
                
                if known_mask.sum() > 0:
                    all_preds.extend(predicted[known_mask].cpu().numpy())
                    all_labels.extend(labels[known_mask].cpu().numpy())
                    all_confidences.extend(max_probs[known_mask].cpu().numpy())
        
        val_acc = 100. * val_correct / max(val_total, 1)
        val_loss_avg = val_loss / len(val_loader)
        
        # Compute Macro-F1
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_confidences = np.array(all_confidences)
        val_macro_f1 = f1_score(all_labels, all_preds, average='macro') * 100 if len(all_labels) > 0 else 0.0
        
        # Compute OSR metrics at dynamic threshold on known validation samples.
        if len(all_confidences) > 0:
            osr_threshold, osr_metrics = calibrate_osr_threshold(
                all_confidences, all_preds, all_labels, target_tpr=target_tpr, min_threshold=min_threshold
            )
        else:
            osr_threshold = best_osr_threshold
            osr_metrics = {
                'threshold': osr_threshold,
                'tpr': 0.0,
                'accuracy_on_accepted': 0.0,
                'rejection_rate': 0.0,
                'num_accepted': 0,
                'num_rejected': 0
            }
        
        # Evaluate with OSR (accepted samples only)
        accepted = all_confidences >= osr_threshold
        if accepted.sum() > 0:
            accepted_preds = all_preds[accepted]
            accepted_labels = all_labels[accepted]
            osr_acc = (accepted_preds == accepted_labels).mean() * 100
            osr_f1 = f1_score(accepted_labels, accepted_preds, average='macro') * 100
        else:
            osr_acc = 0
            osr_f1 = 0
        
        # Learning rate scheduling
        scheduler.step(val_macro_f1)
        
        # Logging
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss_avg:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  Val Macro-F1: {val_macro_f1:.2f}%")
        print(f"  OSR Threshold: {osr_threshold:.4f} | Rejection Rate: {osr_metrics['rejection_rate']*100:.2f}%")
        print(f"  OSR Acc (accepted): {osr_acc:.2f}% | OSR F1: {osr_f1:.2f}%")
        
        wandb.log({
            'epoch': epoch + 1,
            'train_loss': train_loss_avg,
            'train_acc': train_acc,
            'val_loss': val_loss_avg,
            'val_acc': val_acc,
            'val_macro_f1': val_macro_f1,
            'lr': optimizer.param_groups[0]['lr'],
            'osr_threshold': osr_threshold,
            'osr_rejection_rate': osr_metrics['rejection_rate'] * 100,
            'osr_acc': osr_acc,
            'osr_f1': osr_f1,
            'mean_confidence': all_confidences.mean()
        })
        
        # Early stopping based on Macro-F1
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_osr_threshold = osr_threshold  # Track best threshold
            patience_counter = 0
            
            # Save checkpoint with OSR info
            checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': student.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_macro_f1': val_macro_f1,
                'best_val_f1': best_val_f1,
                'osr_threshold': osr_threshold,  # Save current OSR threshold
                'osr_acc': osr_acc,
                'osr_f1': osr_f1,
                'osr_rejection_rate': osr_metrics['rejection_rate'] * 100
            }, checkpoint_path)
            print(f"✅ Best model saved (Macro-F1: {val_macro_f1:.2f}%, OSR-Acc: {osr_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"⏳ No improvement ({patience_counter}/{patience_limit})")
            
            if patience_counter >= patience_limit:
                print(f"\n⏹️  Early stopping triggered (no improvement for {patience_limit} epochs)")
                break
        
        # Always save last checkpoint for resuming
        last_checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_last.pth')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': student.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'val_macro_f1': val_macro_f1,
            'best_val_f1': best_val_f1,
            'osr_threshold': osr_threshold,
            'osr_acc': osr_acc,
            'osr_f1': osr_f1,
            'osr_rejection_rate': osr_metrics['rejection_rate'] * 100
        }, last_checkpoint_path)
    
    # ========================================
    # OSR THRESHOLD CALIBRATION (V3 SPECIFIC)
    # ========================================
    print("\n" + "="*70)
    print("OSR THRESHOLD CALIBRATION")
    print("="*70)
    
    # Load best checkpoint
    checkpoint = torch.load(os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_best.pth'), weights_only=False)
    student.load_state_dict(checkpoint['model_state_dict'])
    student.eval()
    
    # Compute OSR scores on validation set
    print("\n📊 Computing OSR scores on validation set...")
    val_confidences, val_predictions, val_labels, val_concept_entropies = compute_osr_scores(
        student, val_loader, device
    )
    
    # Calibrate threshold on known classes using user-selected operating point.
    print(f"\n🎯 Calibrating OSR threshold (target TPR={target_tpr*100:.0f}%)...")
    threshold, cal_metrics = calibrate_osr_threshold(
        val_confidences, val_predictions, val_labels, target_tpr=target_tpr, min_threshold=min_threshold
    )
    
    print(f"\n✅ OSR Threshold Calibrated:")
    print(f"   Threshold: {threshold:.4f}")
    print(f"   TPR on known: {cal_metrics['tpr']*100:.2f}%")
    print(f"   Accuracy on accepted: {cal_metrics['accuracy_on_accepted']*100:.2f}%")
    print(f"   Rejection rate: {cal_metrics['rejection_rate']*100:.2f}%")
    
    # Evaluate on test set with OSR
    print("\n" + "="*70)
    print("FINAL EVALUATION WITH OSR")
    print("="*70)
    
    test_metrics = evaluate_with_osr(student, test_loader, threshold, device)
    
    print(f"\n📊 Test Results (with OSR threshold={threshold:.4f}):")
    print(f"   Accuracy (on accepted): {test_metrics['accuracy']:.2f}%")
    print(f"   Macro-F1 (on accepted): {test_metrics['macro_f1']:.2f}%")
    print(f"   Rejection rate: {test_metrics['rejection_rate']:.2f}%")
    print(f"   Samples accepted: {test_metrics['num_accepted']}")
    print(f"   Samples rejected: {test_metrics['num_rejected']}")
    print(f"   Mean confidence (accepted): {test_metrics['mean_confidence_accepted']:.4f}")
    print(f"   Mean confidence (rejected): {test_metrics['mean_confidence_rejected']:.4f}")
    
    # Save final checkpoint with OSR threshold
    final_checkpoint = {
        'epoch': checkpoint['epoch'],
        'model_state_dict': student.state_dict(),
        'optimizer_state_dict': checkpoint['optimizer_state_dict'],
        'val_acc': checkpoint['val_acc'],
        'val_macro_f1': checkpoint['val_macro_f1'],
        'best_val_f1': checkpoint['best_val_f1'],
        'osr_threshold': threshold,
        'osr_cal_metrics': cal_metrics,
        'osr_test_metrics': test_metrics
    }
    
    final_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_v3_osr.pth')
    torch.save(final_checkpoint, final_path)
    print(f"\n✅ Final V3 checkpoint saved with OSR threshold: {final_path}")
    
    wandb.log({
        'osr_threshold': threshold,
        'osr_test_accuracy': test_metrics['accuracy'],
        'osr_test_macro_f1': test_metrics['macro_f1'],
        'osr_rejection_rate': test_metrics['rejection_rate']
    })
    
    wandb.finish()
    print("\n🎉 Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Fundus Student V3 with optional unknown-exposure loss')
    parser.add_argument(
        '--target-tpr',
        type=float,
        default=0.85,
        help='OSR calibration target TPR on known classes (lower => stricter unknown rejection)'
    )
    parser.add_argument(
        '--unknown-loss-weight',
        type=float,
        default=0.20,
        help='Weight for unknown confidence penalty when loader returns ood_labels'
    )
    parser.add_argument(
        '--min-threshold',
        type=float,
        default=0.70,
        help='Minimum allowed OSR threshold floor to avoid overly permissive acceptance'
    )
    args = parser.parse_args()

    train_fundus_student_v3(
        target_tpr=args.target_tpr,
        unknown_loss_weight=args.unknown_loss_weight,
        min_threshold=args.min_threshold
    )
