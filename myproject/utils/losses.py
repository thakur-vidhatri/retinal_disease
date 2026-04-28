"""
Loss functions for MultiEYE
Paper-compliant GPD and LCD losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPDLoss(nn.Module):
    """
    Global Prototypical Distillation Loss
    Aligns class-level prototypes between student and teacher
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, student_concepts, teacher_concepts, labels):
        """
        Args:
            student_concepts: (batch, num_concepts)
            teacher_concepts: (batch, num_concepts)
            labels: (batch,)
        Returns:
            loss: scalar
        """
        num_classes = labels.max().item() + 1
        gpd_loss = 0.0
        count = 0
        
        # For each class, compute prototype distance
        for c in range(num_classes):
            mask = (labels == c)
            if mask.sum() == 0:
                continue
            
            # Class prototypes (mean of concepts)
            student_proto = student_concepts[mask].mean(dim=0)  # (num_concepts,)
            teacher_proto = teacher_concepts[mask].mean(dim=0)  # (num_concepts,)
            
            # L2 distance between prototypes
            proto_dist = F.mse_loss(student_proto, teacher_proto)
            gpd_loss += proto_dist
            count += 1
        
        if count > 0:
            gpd_loss = gpd_loss / count
        
        return gpd_loss


class LCDLoss(nn.Module):
    """
    Local Contrastive Distillation Loss
    Aligns instance-level features using contrastive learning
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, student_concepts, teacher_concepts):
        """
        Args:
            student_concepts: (batch, num_concepts)
            teacher_concepts: (batch, num_concepts)
        Returns:
            loss: scalar
        """
        batch_size = student_concepts.size(0)
        
        # Normalize
        student_concepts = F.normalize(student_concepts, p=2, dim=1)
        teacher_concepts = F.normalize(teacher_concepts, p=2, dim=1)
        
        # Compute similarity matrices
        # Student-teacher similarity: (batch, batch)
        sim_st = torch.matmul(student_concepts, teacher_concepts.t()) / self.temperature
        
        # Contrastive loss: maximize diagonal (positive pairs)
        # Minimize off-diagonal (negative pairs)
        labels = torch.arange(batch_size).to(student_concepts.device)
        loss = F.cross_entropy(sim_st, labels)
        
        return loss


class CombinedDistillationLoss(nn.Module):
    """
    Combined loss for fundus student training
    L = ALPHA_CLS * L_cls + ALPHA_GPD * L_GPD + ALPHA_LCD * L_LCD
    """
    def __init__(self, alpha_cls=1.0, alpha_gpd=0.05, alpha_lcd=0.6, temperature=10):
        super().__init__()
        self.alpha_cls = alpha_cls
        self.alpha_gpd = alpha_gpd
        self.alpha_lcd = alpha_lcd
        self.temperature = temperature
        
        self.cls_loss = nn.CrossEntropyLoss()
        self.gpd_loss = GPDLoss()
        self.lcd_loss = LCDLoss(temperature=0.07)
        
        print(f"\n📊 Combined Distillation Loss (Paper-Compliant):")
        print(f"   α_cls = {self.alpha_cls} (classification)")
        print(f"   α_gpd = {self.alpha_gpd} (global prototypical)")
        print(f"   α_lcd = {self.alpha_lcd} (local contrastive)")
        print(f"   Temperature = {self.temperature}")
    
    def forward(self, student_logits, student_concepts, teacher_logits, teacher_concepts, labels):
        """
        Args:
            student_logits: (batch, num_classes)
            student_concepts: (batch, num_concepts)
            teacher_logits: (batch, num_classes)
            teacher_concepts: (batch, num_concepts)
            labels: (batch,)
        Returns:
            total_loss: scalar
            loss_dict: dictionary of individual losses
        """
        # 1. Classification loss
        cls_loss = self.cls_loss(student_logits, labels)
        
        # 2. GPD loss
        gpd_loss = self.gpd_loss(student_concepts, teacher_concepts, labels)
        
        # 3. LCD loss
        lcd_loss = self.lcd_loss(student_concepts, teacher_concepts)
        
        # Combined loss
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


if __name__ == "__main__":
    # Test losses
    print("Testing loss functions...")
    
    batch_size = 8
    num_concepts = 50
    num_classes = 9
    
    # Dummy data
    student_logits = torch.randn(batch_size, num_classes)
    student_concepts = torch.randn(batch_size, num_concepts)
    teacher_logits = torch.randn(batch_size, num_classes)
    teacher_concepts = torch.randn(batch_size, num_concepts)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    # Test combined loss
    criterion = CombinedDistillationLoss(alpha_cls=1.0, alpha_gpd=0.05, alpha_lcd=0.6)
    loss, loss_dict = criterion(
        student_logits, student_concepts,
        teacher_logits, teacher_concepts,
        labels
    )
    
    print(f"\nLoss test:")
    print(f"  Total loss: {loss.item():.4f}")
    print(f"  CLS loss: {loss_dict['cls']:.4f}")
    print(f"  GPD loss: {loss_dict['gpd']:.4f}")
    print(f"  LCD loss: {loss_dict['lcd']:.4f}")
    
    print("\n✅ Loss functions test successful!")
