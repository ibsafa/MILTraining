import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    matthews_corrcoef
)
from sklearn.preprocessing import label_binarize


def calculate_binary_metrics(y_true, y_pred, y_proba, class_names):
    """Calculate comprehensive metrics for binary classification."""

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_proba)
    except:
        roc_auc = float('nan')

    try:
        avg_precision = average_precision_score(y_true, y_proba)
    except:
        avg_precision = float('nan')

    try:
        mcc = matthews_corrcoef(y_true, y_pred)
    except:
        mcc = float('nan')

    cm = confusion_matrix(y_true, y_pred)

    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    try:
        roc_auc_per_class = [float('nan'), roc_auc]
    except:
        roc_auc_per_class = [float('nan')] * 2

    accuracy_per_class = []
    for i in range(len(class_names)):
        class_total = cm[i].sum()
        if class_total > 0:
            accuracy_per_class.append(cm[i, i] / class_total)
        else:
            accuracy_per_class.append(float('nan'))

    per_class_metrics = pd.DataFrame({
        'class': class_names,
        'precision': precision_per_class,
        'recall': recall_per_class,
        'f1': f1_per_class,
        'roc_auc': roc_auc_per_class,
        'accuracy': accuracy_per_class
    })

    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'roc_auc': roc_auc,
        'avg_precision': avg_precision,
        'mcc': mcc,
        'confusion_matrix': cm,
        'per_class_metrics': per_class_metrics,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp
    }

    return metrics


def calculate_comprehensive_metrics(y_true, y_pred, y_proba, class_names):
    """Calculate comprehensive metrics for both binary and multi-class classification."""

    num_classes = len(class_names)
    is_binary = num_classes == 2

    if is_binary:
        if y_proba.ndim > 1:
            y_proba_binary = y_proba[:, 1]
        else:
            y_proba_binary = y_proba

        metrics = calculate_binary_metrics(y_true, y_pred, y_proba_binary, class_names)

        metrics['precision_macro'] = metrics['precision']
        metrics['recall_macro'] = metrics['recall']
        metrics['f1_macro'] = metrics['f1']
        metrics['roc_auc_macro'] = metrics['roc_auc']
        metrics['avg_precision_macro'] = metrics['avg_precision']
        metrics['precision_micro'] = metrics['precision']
        metrics['recall_micro'] = metrics['recall']
        metrics['f1_micro'] = metrics['f1']
        metrics['roc_auc_micro'] = metrics['roc_auc']
        metrics['avg_precision_micro'] = metrics['avg_precision']

        return metrics

    else:
        accuracy = accuracy_score(y_true, y_pred)

        all_labels = list(range(num_classes))
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0, labels=all_labels)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0, labels=all_labels)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0, labels=all_labels)

        precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

        precision_micro = precision_score(y_true, y_pred, average='micro', zero_division=0)
        recall_micro = recall_score(y_true, y_pred, average='micro', zero_division=0)
        f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)

        try:
            roc_auc_macro = roc_auc_score(y_true, y_proba, average='macro', multi_class='ovr')
            roc_auc_micro = roc_auc_score(y_true, y_proba, average='micro', multi_class='ovr')
        except:
            roc_auc_macro = float('nan')
            roc_auc_micro = float('nan')

        try:
            y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
        except:
            y_true_bin = None

        try:
            avg_precision_macro = average_precision_score(y_true_bin, y_proba, average='macro')
            avg_precision_micro = average_precision_score(y_true_bin, y_proba, average='micro')
        except:
            avg_precision_macro = float('nan')
            avg_precision_micro = float('nan')

        try:
            roc_auc_per_class = []
            for i in range(len(class_names)):
                if y_true_bin[:, i].sum() > 0:
                    roc_auc_per_class.append(roc_auc_score(y_true_bin[:, i], y_proba[:, i]))
                else:
                    roc_auc_per_class.append(float('nan'))
        except:
            roc_auc_per_class = [float('nan')] * len(class_names)

        cm_temp = confusion_matrix(y_true, y_pred, labels=all_labels)
        accuracy_per_class = []
        for i in range(len(class_names)):
            class_total = cm_temp[i].sum()
            if class_total > 0:
                accuracy_per_class.append(cm_temp[i, i] / class_total)
            else:
                accuracy_per_class.append(float('nan'))

        try:
            mcc = matthews_corrcoef(y_true, y_pred)
        except:
            mcc = float('nan')

        cm = confusion_matrix(y_true, y_pred, labels=all_labels)

        per_class_metrics = pd.DataFrame({
            'class': class_names,
            'precision': precision_per_class,
            'recall': recall_per_class,
            'f1': f1_per_class,
            'roc_auc': roc_auc_per_class,
            'accuracy': accuracy_per_class
        })

        metrics = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_micro': precision_micro,
            'recall_micro': recall_micro,
            'f1_micro': f1_micro,
            'roc_auc_macro': roc_auc_macro,
            'roc_auc_micro': roc_auc_micro,
            'avg_precision_macro': avg_precision_macro,
            'avg_precision_micro': avg_precision_micro,
            'mcc': mcc,
            'confusion_matrix': cm,
            'per_class_metrics': per_class_metrics
        }

        return metrics


def calculate_topk_accuracy(y_true, y_proba, k=2):
    """
    Calculate top-k accuracy.

    Args:
        y_true: Array of true labels (shape: [n_samples])
        y_proba: Array of predicted probabilities (shape: [n_samples, n_classes])
        k: Number of top predictions to consider

    Returns:
        Top-k accuracy as float
    """
    topk_preds = np.argsort(y_proba, axis=1)[:, -k:]

    correct = np.array([y_true[i] in topk_preds[i] for i in range(len(y_true))])

    return float(np.mean(correct))


def calculate_expected_calibration_error(y_true, y_proba, n_bins=10):
    """
    Calculate Expected Calibration Error (ECE).

    ECE measures the difference between predicted confidence and actual accuracy.
    Lower is better (0 = perfectly calibrated).

    Args:
        y_true: Array of true labels (shape: [n_samples])
        y_proba: Array of predicted probabilities (shape: [n_samples, n_classes])
        n_bins: Number of bins for calibration calculation

    Returns:
        ECE as float
    """
    y_pred = np.argmax(y_proba, axis=1)
    confidences = np.max(y_proba, axis=1)
    accuracies = (y_pred == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def calculate_brier_score(y_true, y_proba):
    """
    Calculate Brier score (multi-class).

    Brier score measures the mean squared difference between predicted
    probabilities and actual outcomes. Lower is better.

    Args:
        y_true: Array of true labels (shape: [n_samples])
        y_proba: Array of predicted probabilities (shape: [n_samples, n_classes])

    Returns:
        Brier score as float
    """
    n_samples, n_classes = y_proba.shape

    y_true_one_hot = np.zeros((n_samples, n_classes))
    y_true_one_hot[np.arange(n_samples), y_true] = 1

    brier = np.mean(np.sum((y_proba - y_true_one_hot) ** 2, axis=1))

    return float(brier)

