"""
Train OCT Teacher Model (PyTorch)
Paper-compliant with FLAIR and Bio-ClinicalBERT
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import wandb
import os
from datetime import datetime

import config as cfg
from models_flair import create_oct_teacher
from data_loader import get_oct_loaders
from losses import MultiEyeLoss
import pandas as pd
import numpy as np


def train_oct_teacher():
    print("="*70)
    print("🚀 TRAINING OCT TEACHER MODEL (PYTORCH)")
    print("="*70)
    print(f"FLAIR enabled: {cfg.USE_FLAIR}")
    print(f"Concept encoder: {cfg.CONCEPT_ENCODER}")
    print(f"Image size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
    print(f"Batch size: {cfg.OCT_BATCH_SIZE}")
    print(f"Epochs: {cfg.OCT_EPOCHS}")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()][:cfg.NUM_CONCEPTS]
    print(f"Loaded {len(concepts)} concepts")
    
    # Create model
    model = create_oct_teacher(concepts, num_classes=cfg.NUM_CLASSES, device='cpu')
    model = model.to(device)
    
    # Data loaders
    train_loader, val_loader, test_loader = get_oct_loaders(batch_size=cfg.OCT_BATCH_SIZE)
    
    # Compute class distribution for Class-Balanced Loss
    print("\n" + "="*70)
    print("COMPUTING CLASS DISTRIBUTION FOR CB-FOCAL LOSS")
    print("="*70)
    oct_csv = os.path.join(cfg.OCT_DATA_PATH, 'labels_final.csv')
    df = pd.read_csv(oct_csv)
    samples_per_class = df['label'].value_counts().sort_index().values
    print(f"Samples per class: {samples_per_class}")
    print(f"Total samples: {samples_per_class.sum()}")
    print("="*70)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.OCT_LEARNING_RATE,
        weight_decay=cfg.OCT_WEIGHT_DECAY
    )
    
    # Use ReduceLROnPlateau for better optimization
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Monitor validation accuracy (maximize)
        factor=0.5,  # Reduce LR by half
        patience=cfg.REDUCE_LR_PATIENCE,  # Wait 5 epochs before reducing
        min_lr=cfg.MIN_LR
    )
    print(f"Learning rate scheduler: ReduceLROnPlateau (patience={cfg.REDUCE_LR_PATIENCE})")
    
    # Loss - Use Class-Balanced Focal Loss if enabled
    if cfg.USE_CB_FOCAL_LOSS:
        from losses import ClassBalancedLoss
        criterion = ClassBalancedLoss(
            samples_per_class=samples_per_class,
            beta=cfg.CB_BETA,
            loss_type='focal',
            focal_alpha=cfg.FOCAL_ALPHA,
            focal_gamma=cfg.FOCAL_GAMMA
        )
        print(f"\n🎯 Using Class-Balanced Focal Loss (NOVEL)")
    else:
        criterion = nn.CrossEntropyLoss()
        print(f"\n📊 Using Standard Cross-Entropy Loss")
    
    # Mixed precision
    scaler = GradScaler() if cfg.USE_AMP else None
    
    # WandB
    if cfg.USE_WANDB:
        wandb.init(
            project=cfg.WANDB_PROJECT,
            name=f"oct_teacher_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config={
                'model': 'oct_teacher',
                'backbone': 'resnet50_flair' if cfg.USE_FLAIR else 'resnet50_imagenet',
                'img_size': cfg.IMG_SIZE,
                'batch_size': cfg.OCT_BATCH_SIZE,
                'lr': cfg.OCT_LEARNING_RATE,
                'epochs': cfg.OCT_EPOCHS
            }
        )
    
    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    start_epoch = 0
    
    # Resume from checkpoint if exists
    resume_path = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_last.pth')
    if os.path.exists(resume_path):
        print(f"\n🔄 Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        patience_counter = checkpoint.get('patience_counter', 0)
        print(f"   Resuming from epoch {start_epoch}")
        print(f"   Best val accuracy so far: {best_val_acc:.2f}%")
    
    for epoch in range(start_epoch, cfg.OCT_EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{cfg.OCT_EPOCHS}")
        print(f"{'='*70}")
        
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            if cfg.USE_AMP:
                with autocast():
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            
            # Metrics
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        # Track per-class metrics for Macro-F1
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                
                logits = model(images)
                loss = criterion(logits, labels)
                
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
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}% | Macro-F1: {val_macro_f1_pct:.2f}%")
        
        # WandB logging
        if cfg.USE_WANDB:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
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
            save_path = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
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
        
        # Save last checkpoint (for resuming)
        os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
        last_path = os.path.join(cfg.CHECKPOINT_DIR, 'oct_teacher_last.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'best_val_acc': best_val_acc,
            'patience_counter': patience_counter,
        }, last_path)
        
        # Early stopping check
        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"\n🛑 EARLY STOPPING triggered at epoch {epoch+1}")
            print(f"   Best validation accuracy: {best_val_acc:.2f}%")
            print(f"   No improvement for {cfg.EARLY_STOPPING_PATIENCE} consecutive epochs")
            break
        
        # Learning rate scheduling (also use Macro-F1)
        scheduler.step(val_macro_f1_pct)
    
    print("\n" + "="*70)
    print("🎉 OCT TEACHER TRAINING COMPLETE!")
    print("="*70)
    print(f"Best validation Macro-F1: {best_val_acc:.2f}%")
    
    if cfg.USE_WANDB:
        wandb.finish()
    
    return model


if __name__ == "__main__":
    train_oct_teacher()
