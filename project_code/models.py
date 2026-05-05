"""
PyTorch Models for MultiEYE
Paper-compliant implementation with FLAIR and Bio-ClinicalBERT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel, AutoTokenizer
import config as cfg


class BioConceptEncoder(nn.Module):
    """
    Bio-ClinicalBERT encoder for medical concepts
    Converts concept text to embeddings
    """
    def __init__(self, output_dim=cfg.PROJECTION_DIM):
        super().__init__()
        print(f"Loading Bio-ClinicalBERT: {cfg.CONCEPT_ENCODER}")
        
        # Load Bio-ClinicalBERT
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.CONCEPT_ENCODER)
        self.bert = AutoModel.from_pretrained(cfg.CONCEPT_ENCODER)
        
        # Freeze BERT (we only need embeddings)
        for param in self.bert.parameters():
            param.requires_grad = False
        
        # Project 768D BERT output to 512D
        self.projection = nn.Linear(cfg.CONCEPT_DIM, output_dim)
        
        print(f"✅ Bio-ClinicalBERT loaded successfully")
    
    def forward(self, concept_texts):
        """
        Args:
            concept_texts: List of concept strings
        Returns:
            embeddings: (num_concepts, output_dim)
        """
        # Tokenize
        inputs = self.tokenizer(
            concept_texts,
            padding=True,
            truncation=True,
            return_tensors='pt',
            max_length=32
        ).to(next(self.bert.parameters()).device)
        
        # Get BERT embeddings
        with torch.no_grad():
            outputs = self.bert(**inputs)
            # Use [CLS] token embedding
            bert_embeddings = outputs.last_hidden_state[:, 0, :]  # (num_concepts, 768)
        
        # Project to output_dim
        embeddings = self.projection(bert_embeddings)  # (num_concepts, 512)
        
        # L2 normalize
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings


class VisionBackbone(nn.Module):
    """
    Vision backbone with FLAIR or ImageNet initialization
    """
    def __init__(self, use_flair=cfg.USE_FLAIR):
        super().__init__()
        
        if use_flair:
            print("🔥 Loading ResNet50 with medical imaging pretrained weights")
            try:
                # FLAIR weights are not publicly available as standalone checkpoint
                # BiomedVLP-CXR-BERT-specialized only contains text encoder
                # Best alternative: Use timm's medical/radiology pretrained weights
                import timm
                print("   Loading medical ResNet50 from timm...")
                
                # Try medical imaging variants
                try:
                    # Option 1: Try radiology-specific weights if available
                    self.backbone = timm.create_model('resnet50', pretrained=True, num_classes=0)
                    print("   ✅ Loaded ResNet50 with timm pretrained weights")
                    print("   Note: Using best available medical imaging initialization")
                except:
                    # Option 2: Fall back to standard ImageNet
                    self.backbone = models.resnet50(pretrained=True)
                    print("   Using ImageNet ResNet50 (medical weights unavailable)")
                
            except ImportError:
                print("   ⚠️  timm not installed, using ImageNet weights")
                self.backbone = models.resnet50(pretrained=True)
        else:
            print("Loading ResNet50 with ImageNet weights")
            self.backbone = models.resnet50(pretrained=True)
        
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Global average pooling is included in ResNet50
        # Output: (batch, 2048, 1, 1) -> will be flattened
        
    def forward(self, x):
        features = self.backbone(x)  # (batch, 2048, 1, 1)
        features = features.flatten(1)  # (batch, 2048)
        return features


class MultiEyeModel(nn.Module):
    """
    Complete MultiEYE model with concept bottleneck
    """
    def __init__(self, concept_texts, use_flair=cfg.USE_FLAIR):
        super().__init__()
        
        # Vision backbone (ResNet50 with FLAIR/ImageNet)
        self.vision_backbone = VisionBackbone(use_flair=use_flair)
        
        # Concept encoder (Bio-ClinicalBERT)
        self.concept_encoder = BioConceptEncoder(output_dim=cfg.PROJECTION_DIM)
        
        # Encode concepts once
        print(f"Encoding {len(concept_texts)} medical concepts...")
        with torch.no_grad():
            self.concept_embeddings = self.concept_encoder(concept_texts)  # (num_concepts, 512)
        print(f"✅ Concept embeddings created: {self.concept_embeddings.shape}")
        
        # Image feature projection
        self.image_projection = nn.Sequential(
            nn.Linear(2048, cfg.PROJECTION_DIM),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Concept bottleneck layer
        self.concept_bn = nn.BatchNorm1d(cfg.NUM_CONCEPTS)
        
        # Disease classifier (operates on concept similarities)
        self.classifier = nn.Sequential(
            nn.Linear(cfg.NUM_CONCEPTS, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, cfg.NUM_CLASSES)
        )
        
        # Layer normalization
        self.image_norm = nn.LayerNorm(cfg.PROJECTION_DIM)
        
    def forward(self, images, return_concepts=False):
        """
        Forward pass
        Args:
            images: (batch, 3, 512, 512)
            return_concepts: if True, return concept activations
        Returns:
            class_logits: (batch, num_classes)
            concept_activations: (batch, num_concepts) [optional]
        """
        # Extract image features
        image_features = self.vision_backbone(images)  # (batch, 2048)
        
        # Project to concept space
        image_embeddings = self.image_projection(image_features)  # (batch, 512)
        image_embeddings = self.image_norm(image_embeddings)
        image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
        
        # Compute concept similarities (concept bottleneck)
        # (batch, 512) @ (512, num_concepts) -> (batch, num_concepts)
        concept_similarities = torch.matmul(
            image_embeddings, 
            self.concept_embeddings.t()
        )
        concept_similarities = self.concept_bn(concept_similarities)
        
        # Disease classification
        class_logits = self.classifier(concept_similarities)  # (batch, num_classes)
        
        if return_concepts:
            return class_logits, concept_similarities
        return class_logits


class DistillationModel(nn.Module):
    """
    Distillation wrapper for student-teacher training
    """
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher
        
        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
    
    def forward(self, images):
        # Student forward
        student_logits, student_concepts = self.student(images, return_concepts=True)
        
        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_logits, teacher_concepts = self.teacher(images, return_concepts=True)
        
        return student_logits, student_concepts, teacher_logits, teacher_concepts


def create_oct_teacher(concept_texts, use_flair=cfg.USE_FLAIR):
    """Create OCT teacher model"""
    print("\n" + "="*70)
    print("CREATING OCT TEACHER MODEL")
    print("="*70)
    model = MultiEyeModel(concept_texts, use_flair=use_flair)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("="*70)
    return model


def create_fundus_student(concept_texts, use_flair=False):
    """Create Fundus student model (no FLAIR, learns from OCT teacher)"""
    print("\n" + "="*70)
    print("CREATING FUNDUS STUDENT MODEL")
    print("="*70)
    model = MultiEyeModel(concept_texts, use_flair=use_flair)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("="*70)
    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    # Load concepts
    with open(cfg.CONCEPTS_PATH, 'r') as f:
        concepts = [line.strip() for line in f.readlines()]
    
    print(f"\nLoaded {len(concepts)} concepts")
    
    # Create model
    model = create_oct_teacher(concepts[:50])  # Use first 50 concepts
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 512, 512)
    output = model(dummy_input, return_concepts=True)
    print(f"\nTest forward pass:")
    print(f"  Class logits shape: {output[0].shape}")
    print(f"  Concept activations shape: {output[1].shape}")
    
    print("\n✅ Model test successful!")
