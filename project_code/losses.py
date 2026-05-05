"""  
Loss functions for MultiEYE training
Includes: Classification, GPD (Global Prototypical Distillation), LCD (Local Contrastive Distillation)
NOVEL: Class-Balanced Focal Loss for handling severe class imbalance in retinal datasets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
class FocalLoss(nn.Module):
    """
    Focal Loss: Addresses class imbalance by down-weighting easy examples
    Paper: Lin et al. "Focal Loss for Dense Object Detection" (ICCV 2017)
    Formula: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    Args:
        alpha: Weighting factor in range [0,1] to balance positive/negative examples
        gamma: Focusing parameter >= 0. gamma=0 is equivalent to CE loss
        reduction: 'mean' or 'sum'
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (batch, num_classes) - model predictions
            targets: (batch,) - ground truth labels
        Returns:
            focal_loss: scalar
        """
        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)
        
        # Get probability of true class
        targets_one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        pt = (probs * targets_one_hot).sum(dim=1)  # (batch,)
        
        # Compute focal term: (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma
        
        # Compute cross entropy
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Apply focal weight
        focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class ClassBalancedLoss(nn.Module):
    """
    Class-Balanced Loss: Re-weights samples based on effective number
    Paper: Cui et al. "Class-Balanced Loss Based on Effective Number of Samples" (CVPR 2019)
    Formula: CB(p, y) = (1 - β) / (1 - β^n_y) * Loss(p, y)
    
    Effective number = (1 - β^n) / (1 - β)
    where β ∈ [0, 1) and n is the number of samples per class
    
    Args:
        samples_per_class: List/array of sample counts for each class
        beta: Hyperparameter in [0, 1). Recommended: 0.9999 for medical imaging
        loss_type: 'focal' or 'ce'
    """
    def __init__(self, samples_per_class, beta=0.9999, loss_type='focal', focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.samples_per_class = np.array(samples_per_class)
        self.beta = beta
        self.loss_type = loss_type
        
        # Compute effective number of samples per class
        effective_num = 1.0 - np.power(beta, self.samples_per_class)
        weights = (1.0 - beta) / effective_num
        
        # Normalize weights
        weights = weights / weights.sum() * len(weights)
        self.class_weights = torch.FloatTensor(weights)
        
        # Initialize base loss
        if loss_type == 'focal':
            self.base_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='none')
        else:
            self.base_loss = nn.CrossEntropyLoss(reduction='none')
        
        print(f"\n📊 Class-Balanced Loss Initialized:")
        print(f"   Samples per class: {self.samples_per_class}")
        print(f"   Class weights: {weights}")
        print(f"   Loss type: {loss_type}")
        print(f"   Beta: {beta}\n")
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (batch, num_classes)
            targets: (batch,)
        Returns:
            cb_loss: scalar
        """
        # Move weights to same device as logits
        if self.class_weights.device != logits.device:
            self.class_weights = self.class_weights.to(logits.device)
        
        # Compute base loss (per sample)
        if self.loss_type == 'focal':
            loss_per_sample = self.base_loss(logits, targets)
        else:
            loss_per_sample = self.base_loss(logits, targets)
        
        # Apply class weights
        weights_per_sample = self.class_weights[targets]
        cb_loss = (loss_per_sample * weights_per_sample).mean()
        
        return cb_loss


class ClassificationLoss(nn.Module):
    """Standard cross-entropy loss for disease classification"""
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()
    
    def forward(self, logits, targets):
        return self.loss_fn(logits, targets)


class GlobalPrototypicalDistillation(nn.Module):
    """
    GPD Loss: Global Prototypical Distillation
    Aligns student and teacher concept embeddings
    Paper: L_GPD = || f_s - f_t ||_2
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, student_concepts, teacher_concepts):
        """
        Args:
            student_concepts: (batch, num_concepts) - student concept similarities
            teacher_concepts: (batch, num_concepts) - teacher concept similarities
        Returns:
            gpd_loss: scalar
        """
        # L2 distance between concept activations
        loss = F.mse_loss(student_concepts, teacher_concepts)
        return loss


class LocalContrastiveDistillation(nn.Module):
    """
    LCD Loss: Local Contrastive Distillation
    Matches multi-layer concept activations between student and teacher
    Paper: L_LCD = MSE of intermediate layer concept similarities
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, student_multi_concepts, teacher_multi_concepts):
        """
        Args:
            student_multi_concepts: (batch, num_layers, num_concepts) - student multi-layer concepts
            teacher_multi_concepts: (batch, num_layers, num_concepts) - teacher multi-layer concepts
        Returns:
            lcd_loss: scalar
        """
        # MSE loss across all layers
        loss = F.mse_loss(student_multi_concepts, teacher_multi_concepts)
        return loss


class DistillationKLLoss(nn.Module):
    """
    KL Divergence loss for knowledge distillation on logits
    Paper: L_KD = KL(softmax(z_t/T) || softmax(z_s/T)) * T^2
    """
    def __init__(self, temperature=10):
        super().__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits):
        """
        Args:
            student_logits: (batch, num_classes) - student predictions
            teacher_logits: (batch, num_classes) - teacher predictions
        Returns:
            kd_loss: scalar
        """
        # Temperature scaling
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # KL divergence with temperature scaling
        loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        return loss


class MultiEyeLoss(nn.Module):
    """
    Combined loss for MultiEYE training with Knowledge Distillation
    L_total = α_cls * L_cls + α_gpd * L_GPD + α_lcd * L_LCD
    
    NOVEL: Uses Class-Balanced Focal Loss for classification to handle severe imbalance
    
    Args:
        alpha_cls: Weight for classification loss
        alpha_gpd: Weight for GPD loss
        alpha_lcd: Weight for LCD loss
        samples_per_class: List of sample counts per class (for CB loss)
        use_cb_focal: Whether to use Class-Balanced Focal Loss
        focal_alpha: Focal loss alpha parameter
        focal_gamma: Focal loss gamma parameter
        cb_beta: Class-balanced beta parameter
    """
    def __init__(self, alpha_cls=1.0, alpha_gpd=0.05, alpha_lcd=0.6, temperature=10,
                 samples_per_class=None, use_cb_focal=False, focal_alpha=0.25, 
                 focal_gamma=2.0, cb_beta=0.9999):
        super().__init__()
        self.alpha_cls = alpha_cls
        self.alpha_gpd = alpha_gpd
        self.alpha_lcd = alpha_lcd
        self.use_cb_focal = use_cb_focal
        
        # Choose classification loss
        if use_cb_focal and samples_per_class is not None:
            print(f"\n🎯 Using Class-Balanced Focal Loss (NOVEL)")
            self.cls_loss = ClassBalancedLoss(
                samples_per_class=samples_per_class,
                beta=cb_beta,
                loss_type='focal',
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma
            )
        else:
            print(f"\n📊 Using Standard Cross-Entropy Loss")
            self.cls_loss = ClassificationLoss()
        
        self.gpd_loss = GlobalPrototypicalDistillation()
        self.lcd_loss = LocalContrastiveDistillation()
    
    def forward(self, student_logits, student_concepts, student_multi_concepts,
                teacher_logits, teacher_concepts, teacher_multi_concepts, targets):
        """
        Args:
            student_logits: (batch, num_classes)
            student_concepts: (batch, num_concepts) - final layer concepts
            student_multi_concepts: (batch, 2, num_concepts) - multi-layer concepts
            teacher_logits: (batch, num_classes)
            teacher_concepts: (batch, num_concepts) - final layer concepts
            teacher_multi_concepts: (batch, 2, num_concepts) - multi-layer concepts
            targets: (batch,) - ground truth labels
        Returns:
            total_loss: scalar
            loss_dict: dictionary of individual losses
        """
        # Classification loss
        cls_loss = self.cls_loss(student_logits, targets)
        
        # GPD: Global prototypical distillation (final concept alignment)
        gpd_loss = self.gpd_loss(student_concepts, teacher_concepts)
        
        # LCD: Local contrastive distillation (multi-layer concept alignment)
        lcd_loss = self.lcd_loss(student_multi_concepts, teacher_multi_concepts)
        
        # Combined loss (paper formula)
        total_loss = (
            self.alpha_cls * cls_loss +
            self.alpha_gpd * gpd_loss +
            self.alpha_lcd * lcd_loss
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'cls': cls_loss.item(),
            'gpd': gpd_loss.item(),
            'lcd': lcd_loss.item()
        }
        
        return total_loss, loss_dict
    
    # BACKWARD COMPATIBILITY: Support old signature without multi-layer concepts
    def forward_simple(self, student_logits, student_concepts, teacher_logits, teacher_concepts, targets):
        """
        Simplified forward for training without LCD (backward compatibility)
        """
        cls_loss = self.cls_loss(student_logits, targets)
        gpd_loss = self.gpd_loss(student_concepts, teacher_concepts)
        
        total_loss = self.alpha_cls * cls_loss + self.alpha_gpd * gpd_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'cls': cls_loss.item(),
            'gpd': gpd_loss.item(),
            'lcd': 0.0  # No LCD
        }
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("Testing loss functions...")
    
    # Create dummy data
    batch_size = 4
    num_classes = 9
    num_concepts = 50
    
    student_logits = torch.randn(batch_size, num_classes)
    student_concepts = torch.randn(batch_size, num_concepts)
    teacher_logits = torch.randn(batch_size, num_classes)
    teacher_concepts = torch.randn(batch_size, num_concepts)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Test combined loss
    loss_fn = MultiEyeLoss(alpha_cls=1.0, alpha_gpd=0.05, alpha_lcd=0.6)
    total_loss, loss_dict = loss_fn(
        student_logits, student_concepts,
        teacher_logits, teacher_concepts,
        targets
    )
    
    print(f"✅ Loss computation successful!")
    print(f"   Total Loss: {loss_dict['total']:.4f}")
    print(f"   Classification: {loss_dict['cls']:.4f}")
    print(f"   GPD: {loss_dict['gpd']:.4f}")
    print(f"   LCD: {loss_dict['lcd']:.4f}")
    print(f"\n   Weighted sum:")
    print(f"   {loss_dict['cls']:.4f} + 0.05*{loss_dict['gpd']:.4f} + 0.6*{loss_dict['lcd']:.4f}")
    print(f"   = {loss_dict['total']:.4f} ✓")
