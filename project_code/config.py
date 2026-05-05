"""
Configuration for MultiEYE PyTorch Implementation
Paper-compliant settings
"""

import os

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = os.path.dirname(__file__)
DATA_DIR = os.path.join(PROJECT_ROOT, 'merged_datasets')
OCT_DATA_PATH = os.path.join(DATA_DIR, 'oct')
FUNDUS_DATA_PATH = os.path.join(DATA_DIR, 'fundus')
CONCEPTS_PATH = os.path.join(PROJECT_ROOT, 'concepts', 'concepts.txt')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')

# ============================================================
# MODEL ARCHITECTURE (PAPER-COMPLIANT)
# ============================================================
NUM_CLASSES = 7  # AMD, CSC, DR, ERM, RVO, Normal, Glaucoma
NUM_CONCEPTS = 57  # Medical concepts for concept bottleneck
IMG_SIZE = 512  # Reduced for balanced accuracy
PROJECTION_DIM = 512  # Feature projection dimension

# Vision Backbone
BACKBONE = 'resnet50'  # Paper uses ResNet50
USE_FLAIR = True  # Use FLAIR pretrained weights (medical imaging)
FLAIR_CHECKPOINT = 'microsoft/BiomedVLP-CXR-BERT-specialized'  # FLAIR model

# Text Encoder for Concepts
CONCEPT_ENCODER = 'emilyalsentzer/Bio_ClinicalBERT'  # Bio-ClinicalBERT
CONCEPT_DIM = 768  # Bio-ClinicalBERT output dimension

# ============================================================
# TRAINING HYPERPARAMETERS (PAPER-COMPLIANT)
# ============================================================
# OCT Teacher Training
OCT_EPOCHS = 100
OCT_BATCH_SIZE = 32  # 🚀 4x faster! (729 → 183 batches)
OCT_LEARNING_RATE = 1e-4
OCT_WEIGHT_DECAY = 1e-4

# Fundus Student Training with GPD + LCD
FUNDUS_EPOCHS = 100  # Increased from 100
FUNDUS_BATCH_SIZE = 32  # Reduced from 32 to prevent OOM
FUNDUS_LEARNING_RATE = 1e-4  # Reduced back down for stability
FUNDUS_WEIGHT_DECAY = 5e-4  # Reduced from 5e-4 to allow better learning

# Loss Weights (MINIMAL DISTILLATION FOR KNOWLEDGE TRANSFER)    
ALPHA_CLS = 0.98   # High classification weight
ALPHA_GPD = 0.4  # Minimal GPD distillation
ALPHA_LCD = 0.05  # Minimal LCD distillation
TEMPERATURE = 10  # Temperature for knowledge distillation

# Class-Balanced Focal Loss Parameters (Novel Contribution)
USE_CB_FOCAL_LOSS = True  # Enable Class-Balanced Focal Loss
FOCAL_ALPHA = 0.25  # Focal loss alpha (weight for positive class)
FOCAL_GAMMA = 2.0  # Focal loss gamma (focusing parameter, higher = more focus on hard examples)
CB_BETA = 0.9999  # Class-balanced loss beta (effective number, 0.9999 for medical imaging)

# ============================================================
# DATA AUGMENTATION
# ============================================================
# Training augmentation
TRAIN_AUGMENT = True
HORIZONTAL_FLIP = 0.5
VERTICAL_FLIP = 0.5
ROTATION_LIMIT = 15  # degrees
BRIGHTNESS_LIMIT = 0.2
CONTRAST_LIMIT = 0.2

# Data split
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ============================================================
# OPTIMIZATION
# ============================================================
OPTIMIZER = 'adamw'  # AdamW optimizer
SCHEDULER = 'cosine'  # Cosine annealing
WARMUP_EPOCHS = 5
MIN_LR = 1e-6

# Early stopping
EARLY_STOPPING_PATIENCE = 15  # Early stopping patience set to 15 epochs
REDUCE_LR_PATIENCE = 5

# ============================================================
# DEVICE AND PRECISION
# ============================================================
DEVICE = 'cpu'  # CPU training (no GPU available)
USE_AMP = True  # Enable mixed precision for GPU memory efficiency
NUM_WORKERS = 4  # 🚀 Increased for faster data loading
PIN_MEMORY = True  # Enable for GPU training

# ============================================================
# LOGGING
# ============================================================
USE_WANDB = False  # WandB logging disabled to avoid authentication issues
WANDB_PROJECT = 'multieye-pytorch'
LOG_INTERVAL = 10  # Log every N batches
SAVE_BEST_ONLY = True

# ============================================================
# REPRODUCIBILITY
# ============================================================
SEED = 42
DETERMINISTIC = True

# ============================================================
# PATHS FOR PRETRAINED MODELS
# ============================================================
# FLAIR weights will be auto-downloaded from HuggingFace
# Bio-ClinicalBERT will be auto-downloaded from HuggingFace

print("✅ Configuration loaded - Paper-compliant settings")
print(f"   Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"   Loss weights: CLS={ALPHA_CLS}, GPD={ALPHA_GPD}, LCD={ALPHA_LCD}")
print(f"   FLAIR enabled: {USE_FLAIR}")
print(f"   Concept encoder: {CONCEPT_ENCODER}")
