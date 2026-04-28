# MyProject Implementation Guide

This guide provides a standard, reproducible workflow to run the project end-to-end.

## 1. Project Objective

Train an OCT teacher model, distill its knowledge into a fundus student model, and then enable Open-Set Recognition (OSR) for safer deployment.

Pipeline order:

1. OCT teacher training
2. Fundus student training 
3. OSR-enabled calibration and evaluation
4. Optional Streamlit demo

## 2. Environment Setup

From the workspace root:

PowerShell commands:

1. conda create -n multieye python=3.10 -y
2. conda activate multieye
3. pip install -r requirements.txt
4. cd myproject

Important import-path setup for this repository layout:

The training scripts import a few modules as top-level packages.
If your shell cannot resolve these imports, add the local model/loss/data module folders to `PYTHONPATH` for the current session.

## 3. Expected Data Layout

The configuration expects data under myproject/merged_datasets.

Required files and folders:

- merged_datasets/oct/labels_final.csv
- merged_datasets/oct/images/...
- merged_datasets/fundus/labels_single.csv
- merged_datasets/fundus/images/...

For combined known+unknown OSR evaluation:

- unseen/combined_ood_test.csv

CSV requirements:

- image_path column
- label column
- For OOD evaluation CSV: ood_label column (0 for known, 1 for unknown)

## 4. Concepts and Class Setup

Concept file path:

- concepts/concepts.txt

Current class set (NUM_CLASSES = 7 in config.py):

1. AMD
2. CSC
3. DR
4. ERM
5. RVO
6. NORMAL
7. GCL

## 5. Configuration

Main configuration file:

- config.py

Common settings to review before running:

- DATA_DIR, OCT_DATA_PATH, FUNDUS_DATA_PATH
- NUM_CLASSES, NUM_CONCEPTS, IMG_SIZE
- CHECKPOINT_DIR
- Batch sizes, epochs, and optimizer settings
- OSR-related settings

## 6. Training Workflow

Run all commands from myproject folder.

### Step A: Train OCT Teacher

python train_oct_teacher.py

Outputs:

- checkpoints/oct_teacher_best.pth
- checkpoints/oct_teacher_last.pth

### Step B: Train Final Fundus Model with OSR

python <final_fundus_training_script>.py --target-tpr 0.85 --unknown-loss-weight 0.20 --min-threshold 0.70

Prerequisite:

- checkpoints/oct_teacher_best.pth must exist

Outputs:

- checkpoints/final_fundus_best.pth
- checkpoints/final_fundus_last.pth
- checkpoints/final_fundus_osr.pth

Notes:

- Training calibrates an OSR threshold and stores it in the checkpoint.
- If OOD labels are present in loader batches, unknown-confidence penalty is applied.

## 7. Evaluation Workflow

### OCT Teacher Evaluation

python evaluate_oct_teacher.py

### Calibration Metrics (ECE and Brier)

python <final_calibration_script>.py --checkpoint checkpoints/final_fundus_osr.pth --save-dir calibration_results

### Combined Known/Unknown (OSR) Evaluation

python <final_combined_ood_eval_script>.py --checkpoint checkpoints/final_fundus_osr.pth --csv unseen/combined_ood_test.csv --save-dir ood_results --use-entropy-rejection --entropy-keep 0.90 --report-file ood_results/summary.txt

## 8. Demo UI (Optional)

Start Streamlit app:

streamlit run fundus_ui.py

UI behavior:

- Loads a fundus checkpoint
- Predicts class and confidence
- Optionally applies OSR confidence rejection

## 9. Output Artifacts

Typical output folders/files:

- checkpoints/ (all training checkpoints)
- results/ (fundus evaluation outputs)
- calibration_results/ (ECE/Brier and plots)
- ood_results/ (combined OOD metrics and figures)

## 10. Reproducibility Checklist

Before each run:

1. Activate the same conda environment
2. Set PYTHONPATH when imports are not resolved
3. Confirm data CSV paths in config.py
4. Confirm class count and label mapping consistency
5. Keep fixed random seed in config.py for comparable results

## 11. Troubleshooting

Issue: ModuleNotFoundError for models_flair, losses, or data_loader_fundus

- Cause: local module paths are not visible to Python
- Fix: add local module folders to `PYTHONPATH` for the current shell session

Issue: OCT teacher checkpoint not found during fundus training

- Cause: train_fundus_student.py requires oct_teacher_best.pth
- Fix: run train_oct_teacher.py first

Issue: Dataset not found errors

- Cause: expected CSV files or image folders missing
- Fix: verify merged_datasets structure and csv image_path values

Issue: CUDA not available

- Cause: no compatible GPU environment
- Fix: run with CPU device options and reduce batch size if needed

## 12. Recommended Standard Run Sequence

1. Set environment and PYTHONPATH
2. Train OCT teacher
3. Train final fundus OSR model
4. Evaluate final model
5. Launch Streamlit demo for qualitative checks
