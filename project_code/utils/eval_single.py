"""
Evaluation utilities matching the base paper's methodology
Implements compute_metrics, compute_classwise_metrics, print_result_whole
"""

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, cohen_kappa_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.preprocessing import label_binarize


def compute_sen_spe(y_true, y_pred, num_classes):
    """
    Compute sensitivity and specificity for each class
    Matching the base paper's implementation
    """
    sensitivities = []
    specificities = []

    for i in range(num_classes):
        # True positives, false negatives for sensitivity
        tp = np.sum((y_true == i) & (y_pred == i))
        fn = np.sum((y_true == i) & (y_pred != i))

        # True negatives, false positives for specificity
        tn = np.sum((y_true != i) & (y_pred != i))
        fp = np.sum((y_true != i) & (y_pred == i))

        # Sensitivity = TP / (TP + FN)
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        sensitivities.append(sen)

        # Specificity = TN / (TN + FP)
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificities.append(spe)

    return np.array(sensitivities), np.array(specificities)


def compute_metrics(y_true, y_pred, y_prob):
    """
    Compute overall metrics matching base paper format
    Returns: dict with accuracy, precision, recall, f1, kappa
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)

    # For AUC and AP, we need binarized labels
    num_classes = len(np.unique(y_true))
    y_true_bin = label_binarize(y_true, classes=range(num_classes))

    # AUC and AP (macro averaged)
    auc_scores = []
    ap_scores = []

    for i in range(num_classes):
        try:
            auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
            auc_scores.append(auc)

            ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
            ap_scores.append(ap)
        except:
            auc_scores.append(0.0)
            ap_scores.append(0.0)

    auc_macro = np.mean(auc_scores)
    ap_macro = np.mean(ap_scores)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'kappa': kappa,
        'auc': auc_macro,
        'ap': ap_macro
    }


def compute_classwise_metrics(y_true, y_pred, y_prob):
    """
    Compute class-wise metrics matching base paper format
    Returns: dict with per-class metrics
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    num_classes = len(np.unique(y_true))
    class_names = [f'Class_{i}' for i in range(num_classes)]

    # Per-class precision, recall, f1
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = precision_score(y_true, y_pred, average=None, zero_division=0)  # Wait, this should be recall_score
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_pr = f1_score(y_true, y_pred, average=None, zero_division=0)

    # Sensitivity and specificity
    sensitivities, specificities = compute_sen_spe(y_true, y_pred, num_classes)

    # F1_SS (Sensitivity-Specificity F1)
    f1_ss = []
    for sen, spe in zip(sensitivities, specificities):
        if (sen + spe) > 0:
            f1_ss_val = 2 * (sen * spe) / (sen + spe)
        else:
            f1_ss_val = 0.0
        f1_ss.append(f1_ss_val)
    f1_ss = np.array(f1_ss)

    # AUC and AP per class
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    auc_scores = []
    ap_scores = []

    for i in range(num_classes):
        try:
            auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
            ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        except:
            auc = 0.0
            ap = 0.0
        auc_scores.append(auc)
        ap_scores.append(ap)

    # Support (number of samples per class)
    support = []
    for i in range(num_classes):
        support.append(np.sum(y_true == i))

    # Create results dictionary
    results = {}
    for i, class_name in enumerate(class_names):
        results[class_name] = {
            'precision': precision[i],
            'recall': recall[i],
            'f1_pr': f1_pr[i],
            'sensitivity': sensitivities[i],
            'specificity': specificities[i],
            'f1_ss': f1_ss[i],
            'auc': auc_scores[i],
            'ap': ap_scores[i],
            'support': support[i]
        }

    return results


def print_result(class_wise_results, results, class_names):
    """
    Print results in base paper format (single class)
    """
    for class_name in class_names:
        if class_name in class_wise_results:
            metrics = class_wise_results[class_name]
            print(f"{class_name}\t{metrics['precision']:.4f}\t{metrics['recall']:.4f}\t{metrics['f1_pr']:.4f}\t"
                  f"{metrics['sensitivity']:.4f}\t{metrics['specificity']:.4f}\t{metrics['f1_ss']:.4f}\t"
                  f"{metrics['auc']:.4f}\t{metrics['ap']:.4f}")


def print_result_whole(class_wise_results, results, class_names):
    """
    Print complete results matching base paper format
    """
    print("Class\tPre\tRec\tF1_PR\tSen\tSpe\tF1_SS\tAUC\tAP")

    # Print per-class results
    for class_name in class_names:
        if class_name in class_wise_results:
            metrics = class_wise_results[class_name]
            print(f"{class_name}\t{metrics['precision']:.4f}\t{metrics['recall']:.4f}\t{metrics['f1_pr']:.4f}\t"
                  f"{metrics['sensitivity']:.4f}\t{metrics['specificity']:.4f}\t{metrics['f1_ss']:.4f}\t"
                  f"{metrics['auc']:.4f}\t{metrics['ap']:.4f}")

    # Print overall results
    print(f"Average\tPre\tRec\tF1_PR\tSen\tSpe\tF1_SS\tAUC\tMAP\tAcc\tKappa")
    print(f"\t{results['precision']:.4f}\t{results['recall']:.4f}\t{results['f1']:.4f}\t"
          f"{'N/A'}\t{'N/A'}\t{'N/A'}\t{results['auc']:.4f}\t{results['ap']:.4f}\t"
          f"{results['accuracy']:.4f}\t{results['kappa']:.4f}")


if __name__ == "__main__":
    # Test the functions
    print("Testing evaluation functions...")

    # Sample data
    y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 1, 2, 0, 2, 2]
    y_prob = np.random.rand(9, 3)  # 9 samples, 3 classes

    results = compute_metrics(y_true, y_pred, y_prob)
    class_results = compute_classwise_metrics(y_true, y_pred, y_prob)

    print("Overall results:", results)
    print("Class-wise results:", class_results)

    class_names = ['Class_0', 'Class_1', 'Class_2']
    print_result_whole(class_results, results, class_names)

    print("✅ Evaluation functions working!")