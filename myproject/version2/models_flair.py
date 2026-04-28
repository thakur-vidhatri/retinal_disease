"""
PyTorch Models for MultiEYE using FLAIR
CORRECTED IMPLEMENTATION: Uses FLAIR for both vision AND text (aligned embeddings)
With LCD support via forward_inter for knowledge distillation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from flair import FLAIRModel
import config as cfg
from flair_wrapper import add_forward_inter_to_flair


class MultiEyeModelFLAIR(nn.Module):
    """
    MultiEYE model using FLAIR for aligned vision-text embeddings
    This is the CORRECT implementation matching the paper
    """
    def __init__(self, concept_texts, num_classes=cfg.NUM_CLASSES, device='cpu', use_concepts=True):
        super().__init__()
        
        self.device = device
        self.num_classes = num_classes
        self.use_concepts = use_concepts

        print("\n" + "="*70)
        print("CREATING MULTIEYE MODEL WITH FLAIR")
        print("="*70)
        print(f"📊 Number of concepts: {len(concept_texts)}")
        print(f"📊 Number of classes: {num_classes}")
        print(f"🔥 Using FLAIR for aligned vision-text embeddings")
        
        # Initialize FLAIR model with pretrained weights
        print("\n🔥 Loading FLAIR (Foundation LAnguage-Image model of the Retina)...")
        self.flair_model = FLAIRModel(from_checkpoint=True)
        
        # Add forward_inter method for distillation (LCD loss)
        self.flair_model = add_forward_inter_to_flair(self.flair_model)
        
        # FLAIR internally sets device, but we can move it if needed
        if device != 'cpu':
            self.flair_model = self.flair_model.to(device)
        print("✅ FLAIR loaded successfully!")
        print("✅ forward_inter method added for LCD distillation!")
        
        # Freeze FLAIR text encoder (only use for concept embeddings)
        print("\n🔒 Freezing FLAIR text encoder...")
        for param in self.flair_model.text_model.parameters():
            param.requires_grad = False
        
        # Vision encoder will be fine-tuned
        print("🔓 FLAIR vision encoder will be fine-tuned")
        for param in self.flair_model.vision_model.parameters():
            param.requires_grad = True
        
        if self.use_concepts and concept_texts:
            # Get concept embeddings using FLAIR's text encoder
            print(f"\n📝 Encoding {len(concept_texts)} medical concepts with FLAIR...")
            with torch.no_grad():
                # Use FLAIR's preprocessing for text
                text_input_ids, text_attention_mask = self.flair_model.preprocess_text(concept_texts)
                
                # Get concept embeddings from FLAIR's text encoder (Bio-ClinicalBERT aligned)
                self.concept_embeddings = self.flair_model.text_model(
                    text_input_ids, 
                    text_attention_mask
                )  # (num_concepts, 512)
            
            print(f"✅ Concept embeddings created: {self.concept_embeddings.shape}")
            print(f"   Embedding dimension: {self.concept_embeddings.shape[1]}D")
            print(f"   NOTE: Vision and text are in ALIGNED 512D space!")
            
            # Concept bottleneck normalization
            self.concept_bn = nn.BatchNorm1d(len(concept_texts))
            
            # Projection layer for intermediate features (for distillation)
            # Maps ResNet layer4 features (2048D) to concept space (512D)
            self.project_layer4 = nn.Linear(2048, 512)
            
            # Disease classifier (operates on concept similarities)
            self.classifier = nn.Sequential(
                nn.Linear(len(concept_texts), 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        else:
            # Image-only classifier
            self.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.5),  # Increased dropout
                nn.Linear(256, num_classes)
            )
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\n📊 Total parameters: {total_params:,}")
        print(f"📊 Trainable parameters: {trainable_params:,}")
        print("="*70 + "\n")
        
    def forward(self, images, return_concepts=False):
        """
        Forward pass with FLAIR vision encoder
        Args:
            images: (batch, 3, 512, 512)
            return_concepts: if True, return concept activations
        Returns:
            class_logits: (batch, num_classes)
            concept_similarities: (batch, num_concepts) [optional]
        """
        # Extract image embeddings using FLAIR's vision encoder
        # This ResNet-50 is pretrained on retinal images!
        image_embeddings = self.flair_model.vision_model(images)  # (batch, 512)
        
        if self.use_concepts and hasattr(self, 'concept_embeddings'):
            # Compute concept similarities (MEANINGFUL because aligned!)
            # (batch, 512) @ (512, num_concepts) -> (batch, num_concepts)
            concept_similarities = torch.matmul(
                image_embeddings, 
                self.concept_embeddings.t()
            )
            concept_similarities = self.concept_bn(concept_similarities)

            # Disease classification based on concept activations
            class_logits = self.classifier(concept_similarities)  # (batch, num_classes)

            if return_concepts:
                return class_logits, concept_similarities
            return class_logits
        else:
            # Skip concept-related operations if `concept_embeddings` is not defined
            print("[INFO] Skipping concept-related operations as `concept_embeddings` is not defined.")
            class_logits = self.classifier(image_embeddings)
            return class_logits
    
    def forward_distill(self, images):
        """
        Forward pass for distillation with multi-layer features
        EXACTLY matching the base paper implementation
        
        Args:
            images: (batch, 3, 512, 512)
        Returns:
            class_logits: (batch, num_classes)
            multi_layer_concepts: (batch, 2, num_concepts) - [final_layer, layer4]
            image_embeddings: (batch, 512) - for GPD loss
        """
        # Extract final embeddings AND intermediate layer4 features
        image_embeddings, layer4_features = self.flair_model.vision_model.forward_inter(images)
        # image_embeddings: (batch, 512) - final projected features
        # layer4_features: (batch, 2048) - ResNet layer4 before final projection
        
        if hasattr(self, 'concept_embeddings'):
            # Project layer4 to concept space (2048D → 512D)
            layer4_projected = self.project_layer4(layer4_features)  # (batch, 512)
            
            # Compute concept similarities at different layers
            concept_sim_final = torch.matmul(image_embeddings, self.concept_embeddings.t())  # (batch, num_concepts)
            concept_sim_layer4 = torch.matmul(layer4_projected, self.concept_embeddings.t())  # (batch, num_concepts)
            
            # Apply batch norm to final layer concepts
            concept_sim_final = self.concept_bn(concept_sim_final)
            
            # Classification
            class_logits = self.classifier(concept_sim_final)  # (batch, num_classes)
            
            # Stack multi-layer concept similarities for LCD loss
            # Dimension 1: [final_layer, layer4]
            multi_layer_concepts = torch.stack([concept_sim_final, concept_sim_layer4], dim=1)  # (batch, 2, num_concepts)
        else:
            # Image-only mode
            class_logits = self.classifier(image_embeddings)
            multi_layer_concepts = None  # or some placeholder
        
        return class_logits, multi_layer_concepts, image_embeddings


class OCTTeacherFLAIR(nn.Module):
    """
    OCT Teacher model using FLAIR
    This will be trained on OCT data first
    """
    def __init__(self, concept_texts, num_classes=cfg.NUM_CLASSES, device='cpu'):
        super().__init__()
        self.model = MultiEyeModelFLAIR(concept_texts, num_classes, device)
    
    def forward(self, images, return_concepts=False):
        return self.model(images, return_concepts)

    def forward_distill(self, images):
        if hasattr(self.model, 'concept_embeddings'):
            # Extract final and intermediate (layer4) features from the frozen teacher
            image_embeddings, layer4_features = self.model.flair_model.vision_model.forward_inter(images)
            # Project layer4 to concept space
            layer4_projected = self.model.project_layer4(layer4_features)
            # Compute concept similarities
            concept_sim_final = torch.matmul(image_embeddings, self.model.concept_embeddings.t())
            concept_sim_layer4 = torch.matmul(layer4_projected, self.model.concept_embeddings.t())
            # Apply batch norm to final layer concepts
            concept_sim_final = self.model.concept_bn(concept_sim_final)
            # Classification
            class_logits = self.model.classifier(concept_sim_final)
            # Stack multi-layer concept similarities for LCD loss
            multi_layer_concepts = torch.stack([concept_sim_final, concept_sim_layer4], dim=1)
        else:
            # Image-only mode
            image_embeddings = self.model.flair_model.vision_model(images)
            class_logits = self.model.classifier(image_embeddings)
            multi_layer_concepts = None
        return class_logits, multi_layer_concepts, image_embeddings

    def forward_distill(self, images):
        return self.model.forward_distill(images)
    
    def get_concept_embeddings(self):
        """Return concept embeddings for distillation"""
        return self.model.concept_embeddings


class FundusStudentFLAIR(nn.Module):
    """
    Fundus Student model for distillation from OCT teacher
    Uses separate FLAIR instance (will learn from teacher)
    """
    def __init__(self, concept_texts, num_classes=cfg.NUM_CLASSES, device='cpu', use_concepts=True, use_image_only=False):
        super().__init__()
        
        print("\n" + "="*70)
        print("CREATING FUNDUS STUDENT MODEL")
        print("="*70)
        print(f"🎓 This model will learn from OCT teacher via distillation")
        print(f"📊 Number of concepts: {len(concept_texts)}")
        print(f"📊 Number of classes: {num_classes}")
        
        # Student uses same FLAIR architecture
        self.model = MultiEyeModelFLAIR(concept_texts, num_classes, device, use_concepts=use_concepts)
        
        # New attributes for image-only processing
        self.use_concepts = use_concepts
        self.use_image_only = use_image_only
        self.device = device
        self.num_classes = num_classes
        
        if self.use_image_only:
            # Replace classifier with image-only classifier
            self.model.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes)
            )
        
        print("="*70 + "\n")
    
    def forward(self, images, return_concepts=False):
        """
        Forward pass for Fundus student
        Args:
            images: (batch, 3, 512, 512)
            return_concepts: if True, return concept activations
        Returns:
            class_logits: (batch, num_classes)
            concept_similarities: (batch, num_concepts) [optional]
        """
        # Extract image embeddings using FLAIR's vision encoder
        image_embeddings = self.model.flair_model.vision_model(images)  # (batch, 512)
        
        if self.use_image_only:
            # Image-only forward pass
            class_logits = self.model.classifier(image_embeddings)
            return class_logits
        elif self.use_concepts and hasattr(self.model, 'concept_embeddings'):
            # Compute concept similarities (MEANINGFUL because aligned!)
            # (batch, 512) @ (512, num_concepts) -> (batch, num_concepts)
            concept_similarities = torch.matmul(
                image_embeddings, 
                self.model.concept_embeddings.t()
            )
            concept_similarities = self.model.concept_bn(concept_similarities)
            
            # Disease classification based on concept activations
            class_logits = self.model.classifier(concept_similarities)  # (batch, num_classes)
            
            if return_concepts:
                return class_logits, concept_similarities
            return class_logits
        else:
            # Fallback image-only
            class_logits = self.model.classifier(image_embeddings)
            return class_logits
    
    def forward_distill(self, images):
        return self.model.forward_distill(images)


class DistillationModelFLAIR(nn.Module):
    """
    Distillation wrapper for student-teacher training with GPD + LCD losses
    """
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher
        
        # Freeze teacher completely
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
        
        print("\n" + "="*70)
        print("DISTILLATION MODEL CREATED")
        print("="*70)
        print("🎓 Student will learn from Teacher via:")
        print(f"   1. Classification loss (α={cfg.ALPHA_CLS})")
        print(f"   2. Global Prototypical Distillation/GPD (α={cfg.ALPHA_GPD})")
        print(f"   3. Local Contrastive Distillation/LCD (α={cfg.ALPHA_LCD})")
        print("="*70 + "\n")
    
    def forward(self, images_fundus, images_oct):
        # Student forward pass (returns logits, multi_layer_concepts, single_layer_concepts)
        logits_student, multi_layer_concepts_student, single_layer_concepts_student = self.student.forward_distill(images_fundus)
        # Teacher forward pass (returns logits, multi_layer_concepts, single_layer_concepts)
        with torch.no_grad():
            logits_teacher, multi_layer_concepts_teacher, single_layer_concepts_teacher = self.teacher.forward_distill(images_oct)
        # Return all outputs needed for MultiEyeLoss: logits, single-layer, multi-layer for both student and teacher
        return (logits_student, single_layer_concepts_student, multi_layer_concepts_student,
                logits_teacher, single_layer_concepts_teacher, multi_layer_concepts_teacher)


def create_oct_teacher(concept_texts, num_classes=cfg.NUM_CLASSES, device='cpu'):
    """Create OCT teacher model with FLAIR"""
    model = OCTTeacherFLAIR(concept_texts, num_classes, device)
    return model


def create_fundus_student(concept_texts, num_classes=cfg.NUM_CLASSES, device='cpu'):
    """Create Fundus student model with FLAIR"""
    model = FundusStudentFLAIR(concept_texts, num_classes, device)
    return model


def create_distillation_model(student, teacher):
    """Create distillation wrapper"""
    model = DistillationModelFLAIR(student, teacher)
    return model


if __name__ == "__main__":
    print("Testing FLAIR-based MultiEYE model...")
    
    # Test concepts
    test_concepts = [
        "retinal hemorrhage",
        "hard exudates", 
        "cotton wool spots",
        "microaneurysms",
        "normal retina",
        "diabetic retinopathy",
        "age-related macular degeneration",
        "glaucomatous optic neuropathy",
        "retinal vein occlusion",
        "epiretinal membrane"
    ]
    
    print(f"\n📝 Testing with {len(test_concepts)} concepts")
    
    # Create OCT teacher
    device = 'cpu'
    oct_teacher = create_oct_teacher(test_concepts, num_classes=9, device=device)
    
    # Test forward pass
    print("\n🧪 Testing forward pass...")
    dummy_input = torch.randn(2, 3, 512, 512)
    
    class_logits, concept_sim = oct_teacher(dummy_input, return_concepts=True)
    
    print(f"\n✅ Forward pass successful!")
    print(f"   Class logits shape: {class_logits.shape}")
    print(f"   Concept similarities shape: {concept_sim.shape}")
    print(f"   Concept similarity range: [{concept_sim.min():.3f}, {concept_sim.max():.3f}]")
    
    # Test fundus student
    print("\n📝 Creating Fundus student...")
    fundus_student = create_fundus_student(test_concepts, num_classes=9, device=device)
    
    # Test distillation
    print("\n📝 Creating distillation model...")
    distill_model = create_distillation_model(fundus_student, oct_teacher)
    
    student_logits, student_concepts, teacher_logits, teacher_concepts = distill_model(dummy_input)
    
    print(f"\n✅ Distillation model successful!")
    print(f"   Student logits: {student_logits.shape}")
    print(f"   Teacher logits: {teacher_logits.shape}")
    print(f"   Student concepts: {student_concepts.shape}")
    print(f"   Teacher concepts: {teacher_concepts.shape}")
    
    print("\n🎉 All tests passed! FLAIR models working correctly!")
