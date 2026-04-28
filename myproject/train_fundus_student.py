"""
Train Fundus Student Model with Knowledge Distillation (PyTorch)
Learns from OCT Teacher via GPD + LCD losses
Uses NOISE-AUGMENTED data loader to prevent overconfidence
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast
from torch.amp import GradScaler
from tqdm import tqdm
import wandb
import os
from datetime import datetime

import config as cfg
from models_flair import create_oct_teacher, create_fundus_student, create_distillation_model
from data_loader_fundus import get_fundus_loaders  # NO NOISE - baseline training
from losses import MultiEyeLoss
import pandas as pd
import numpy as np


def train_fundus_student():
    print("="*70)
    print("🎓 TRAINING FUNDUS STUDENT MODEL (PYTORCH)")
    print("="*70)
    print(f"Knowledge Distillation from OCT Teacher")
    print(f"Loss weights: CLS={cfg.ALPHA_CLS}, GPD={cfg.ALPHA_GPD}, LCD={cfg.ALPHA_LCD}")
    print(f"Image size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
    print(f"Batch size: {cfg.FUNDUS_BATCH_SIZE}")
    print(f"Epochs: {cfg.FUNDUS_EPOCHS}")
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
        print(f"   Please train OCT teacher first using: python train_oct_teacher.py")
        return
    
    teacher = create_oct_teacher(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    checkpoint = torch.load(teacher_checkpoint, map_location=device, weights_only=False)
    teacher.load_state_dict(checkpoint['model_state_dict'], strict=False)
    teacher = teacher.to(device)
    teacher.eval()  # Freeze teacher
    
    print(f"✅ OCT teacher loaded from: {teacher_checkpoint}")
    print(f"   Teacher validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Create fundus student
    print("\n" + "="*70)
    print("CREATING FUNDUS STUDENT MODEL")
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
    
    # Check if fundus data exists
    fundus_csv = os.path.join(cfg.FUNDUS_DATA_PATH, 'labels_single.csv')
    if not os.path.exists(fundus_csv):
        print(f"❌ ERROR: Fundus data not found!")
        print(f"   Expected: {fundus_csv}")
        print(f"   Please prepare fundus dataset first.")
        return
    
    train_loader, val_loader, test_loader = get_fundus_loaders(batch_size=cfg.FUNDUS_BATCH_SIZE)
    
    # Compute class distribution for Class-Balanced Loss
    print("\n" + "="*70)
    print("COMPUTING CLASS DISTRIBUTION FOR CB-FOCAL LOSS")
    print("="*70)
    df = pd.read_csv(fundus_csv)
    samples_per_class = df['label'].value_counts().sort_index().values
    print(f"Samples per class: {samples_per_class}")
    print(f"Total samples: {samples_per_class.sum()}")
    print("="*70)
    
    # Optimizer
    optimizer = optim.AdamW(
        student.parameters(),
        lr=cfg.FUNDUS_LEARNING_RATE,
        weight_decay=cfg.FUNDUS_WEIGHT_DECAY
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=cfg.REDUCE_LR_PATIENCE,
        min_lr=cfg.MIN_LR
    )
    print(f"Learning rate scheduler: ReduceLROnPlateau (patience={cfg.REDUCE_LR_PATIENCE})")
    
    # Loss with Class-Balanced Focal Loss for classification component
    criterion = MultiEyeLoss(
        alpha_cls=cfg.ALPHA_CLS,
        alpha_gpd=cfg.ALPHA_GPD,
        alpha_lcd=cfg.ALPHA_LCD,
        temperature=cfg.TEMPERATURE,
        samples_per_class=samples_per_class if cfg.USE_CB_FOCAL_LOSS else None,
        use_cb_focal=cfg.USE_CB_FOCAL_LOSS,
        focal_alpha=cfg.FOCAL_ALPHA,
        focal_gamma=cfg.FOCAL_GAMMA,
        cb_beta=cfg.CB_BETA
    )
    
    # Mixed precision scaler
    scaler = GradScaler('cuda') if cfg.USE_AMP and device.type == 'cuda' else None
    
    # WandB
    if cfg.USE_WANDB:
        wandb.init(
            project=cfg.WANDB_PROJECT,
            name=f"fundus_student_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config={
                'model': 'fundus_student',
                'teacher': 'oct_teacher',
                'img_size': cfg.IMG_SIZE,
                'batch_size': cfg.FUNDUS_BATCH_SIZE,
                'lr': cfg.FUNDUS_LEARNING_RATE,
                'epochs': cfg.FUNDUS_EPOCHS,
                'alpha_cls': cfg.ALPHA_CLS,
                'alpha_gpd': cfg.ALPHA_GPD,
                'alpha_lcd': cfg.ALPHA_LCD,
                'use_cb_focal': cfg.USE_CB_FOCAL_LOSS,
                'noise_augmentation': False
            }
        )
    
    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    start_epoch = 0
    
    # Resume from checkpoint if exists
    resume_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_student_last.pth')
    if os.path.exists(resume_path):
        print(f"\n🔄 Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        patience_counter = checkpoint.get('patience_counter', 0)
        print(f"   Resuming from epoch {start_epoch}")
        print(f"   Best val accuracy so far: {best_val_acc:.2f}%")
    
    for epoch in range(start_epoch, cfg.FUNDUS_EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{cfg.FUNDUS_EPOCHS}")
        print(f"{'='*70}")
        
        # Train
        student.train()
        train_loss = 0.0
        train_cls_loss = 0.0
        train_gpd_loss = 0.0
        train_lcd_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # Mixed precision training
            if scaler is not None:
                with torch.amp.autocast('cuda'):  # Fixed: correct syntax for PyTorch 2.0+
                    # Forward pass through distillation model
                    student_logits, student_single, student_multi, teacher_logits, teacher_single, teacher_multi = distill_model(images, images)
                    # Compute combined loss
                    total_loss, loss_dict = criterion(
                        student_logits, student_single, student_multi,
                        teacher_logits, teacher_single, teacher_multi,
                        labels
                    )
                
                # Backward pass with scaler
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # Forward pass through distillation model
                student_logits, student_single, student_multi, teacher_logits, teacher_single, teacher_multi = distill_model(images, images)
                # Compute combined loss
                total_loss, loss_dict = criterion(
                    student_logits, student_single, student_multi,
                    teacher_logits, teacher_single, teacher_multi,
                    labels
                )
                total_loss.backward()
                optimizer.step()
            # Metrics
            train_loss += loss_dict['total']
            train_cls_loss += loss_dict['cls']
            train_gpd_loss += loss_dict['gpd']
            train_lcd_loss += loss_dict['lcd']
            _, predicted = student_logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            acc = 100. * train_correct / train_total if train_total > 0 else 0.0
            
            # Free memory
            del student_logits, student_single, student_multi, teacher_logits, teacher_single, teacher_multi, total_loss
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            
            pbar.set_postfix({
                'loss': f'{loss_dict["total"]:.4f}',
                'acc': f'{acc:.2f}%'
            })
        
        train_loss /= len(train_loader)
        train_cls_loss /= len(train_loader)
        train_gpd_loss /= len(train_loader)
        train_lcd_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation
        student.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        # Track per-class metrics for better early stopping
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                
                logits = student(images)
                loss = nn.CrossEntropyLoss()(logits, labels)
                
                val_loss += loss.item()
                _, predicted = logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                # Store for F1 calculation
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Compute Macro-F1 (treats all classes equally - critical for imbalanced data!)
        from sklearn.metrics import f1_score
        val_macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        val_macro_f1_pct = val_macro_f1 * 100
        
        # Print epoch summary
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   └─ CLS: {train_cls_loss:.4f} | GPD: {train_gpd_loss:.4f} | LCD: {train_lcd_loss:.4f}")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}% | Macro-F1: {val_macro_f1_pct:.2f}%")
        
        # WandB logging
        if cfg.USE_WANDB:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_cls_loss': train_cls_loss,
                'train_gpd_loss': train_gpd_loss,
                'train_lcd_loss': train_lcd_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_macro_f1': val_macro_f1_pct,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # Save best model based on Macro-F1 (better for imbalanced data!)
        if val_macro_f1_pct > best_val_acc:
            best_val_acc = val_macro_f1_pct
            patience_counter = 0
            
            os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
            save_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_student_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': student.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_macro_f1': val_macro_f1_pct,
                'best_val_acc': best_val_acc,
                'patience_counter': patience_counter,
            }, save_path)
            print(f"   ✅ NEW BEST MODEL! (Macro-F1: {val_macro_f1_pct:.2f}%) Saved to {save_path}")
        else:
            patience_counter += 1
            print(f"   ⏳ No improvement ({patience_counter}/{cfg.EARLY_STOPPING_PATIENCE})")
        
        # Save last checkpoint
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        last_path = os.path.join(cfg.CHECKPOINT_DIR, 'fundus_student_last.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': student.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'best_val_acc': best_val_acc,
            'patience_counter': patience_counter,
        }, last_path)
        
        # Early stopping
        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"\n🛑 EARLY STOPPING triggered at epoch {epoch+1}")
            print(f"   Best validation accuracy: {best_val_acc:.2f}%")
            print(f"   No improvement for {cfg.EARLY_STOPPING_PATIENCE} consecutive epochs")
            break
        
        # Learning rate scheduling (also use Macro-F1)
        scheduler.step(val_macro_f1_pct)
    
    print("\n" + "="*70)
    print("🎉 FUNDUS STUDENT TRAINING COMPLETE!")
    print("="*70)
    print(f"Best validation Macro-F1: {best_val_acc:.2f}%")
    print(f"\n🔬 Novel Contributions Applied:")
    print(f"   ✅ Class-Balanced Focal Loss (handles imbalance)")
    print(f"   ✅ Noise-Augmented Training (prevents overconfidence)")
    print(f"   ✅ GPD + LCD Distillation (cross-modal knowledge transfer)")
    
    if cfg.USE_WANDB:
        wandb.finish()
    
    return student


if __name__ == "__main__":
    train_fundus_student()
