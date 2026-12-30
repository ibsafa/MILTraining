
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
from sklearn.metrics import accuracy_score

from .gated_attn_pool import GatedMILClassifier
from .feature_dataset_phase_2 import collate_fn
from .metrics import (calculate_comprehensive_metrics, calculate_topk_accuracy,
                     calculate_expected_calibration_error, calculate_brier_score)
from .balanced_training import BalancedTrainingConfig, analyze_class_distribution


def train_model(train_loader, val_loader, class_names, num_epochs=50, learning_rate=0.001,
                weight_decay=0.01, model_save_dir='models', device=None,
                balanced_config=None, best_metric='val_loss', metric_mode='min',
                feature_dim=1024, latent_dim=128, dropout=0.0, attention_dropout=0.0, use_layer_norm=False,
                use_batch_norm=False, use_skip_connection=False, early_stopping_patience=None,
                gradient_clip_value=None, enable_full_slide_validation=False):
    """
    Train the GatedMILClassifier for multi-class classification.

    Args:
        train_loader (DataLoader): Training dataloader
        val_loader (DataLoader): Validation dataloader
        class_names (list): List of class names
        num_epochs (int): Number of training epochs
        learning_rate (float): Learning rate for optimizer
        weight_decay (float): L2 regularization strength (weight decay)
        model_save_dir (str): Directory to save trained models
        device (torch.device): Device to use for training
        balanced_config (BalancedTrainingConfig): Configuration for balanced training (optional)
        best_metric (str): Metric to use for best model selection
            Options: 'val_loss', 'val_acc', 'val_f1_macro', 'val_f1_micro', 'val_roc_auc_macro',
                    'val_auprc_macro', 'val_mcc', 'val_sensitivity', 'val_specificity'
        metric_mode (str): 'min' for metrics to minimize (loss), 'max' for metrics to maximize (accuracy, f1, etc.)
        feature_dim (int): Feature dimension from foundation model (e.g., UNI=1024, CONCH=512, CTransPath=768)
        latent_dim (int): Latent dimension for attention mechanism (smaller = less overfitting)
        dropout (float): Dropout rate for regularization (0.0-0.5 recommended)
        attention_dropout (float): Dropout rate specifically for attention scores
        use_layer_norm (bool): Whether to use layer normalization for training stability
        use_batch_norm (bool): Whether to use batch normalization (stronger regularization than layer norm)
        use_skip_connection (bool): Whether to use skip connections in attention
        early_stopping_patience (int): Early stopping patience (None = disabled)
        gradient_clip_value (float): Gradient clipping value (None = disabled)
        enable_full_slide_validation (bool): Whether to also evaluate on full slides during validation

    Returns:
        tuple: Trained model, training metrics, and class names
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(model_save_dir, exist_ok=True)
    
    num_classes = len(class_names)
    
    is_binary = num_classes == 2
    classification_type = "Binary" if is_binary else "Multi-class"
    
    print(f"{classification_type} classification setup:")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {class_names}")
    
    if is_binary:
        print(f"Binary classification detected - will generate ROC curve and additional binary metrics")
    
    if balanced_config is None:
        balanced_config = BalancedTrainingConfig(enable_balancing=False)
    
    balanced_config.print_config()
    
    print("Using pre-created dataloaders...")
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    print("\nAnalyzing training set class distribution...")
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.tolist())
    
    class_distribution = analyze_class_distribution(train_labels, class_names)
    
    unique_classes, class_counts = np.unique(train_labels, return_counts=True)
    class_count_dict = {cls: count for cls, count in zip(unique_classes, class_counts)}
    
    model = GatedMILClassifier(
        d_model=feature_dim,
        num_classes=num_classes,
        latent_dim=latent_dim,
        dropout=dropout,
        attention_dropout=attention_dropout,
        use_layer_norm=use_layer_norm,
        use_batch_norm=use_batch_norm,
        use_skip_connection=use_skip_connection
    )
    model = model.to(device)
    
    print(f"\nModel Configuration:")
    print(f"  Architecture: GatedMILClassifier")
    print(f"  Input dimension: {feature_dim}")
    print(f"  Latent dimension: {latent_dim}")
    print(f"  Output classes: {num_classes}")
    print(f"  Dropout: {dropout}")
    print(f"  Attention dropout: {attention_dropout}")
    print(f"  Layer normalization: {use_layer_norm}")
    print(f"  Batch normalization: {use_batch_norm}")
    print(f"  Skip connections: {use_skip_connection}")
    if use_batch_norm and use_layer_norm:
        print(f"  ⚠️  Warning: Both LayerNorm and BatchNorm enabled - using LayerNorm")
    elif use_batch_norm:
        print(f"  ✅ BatchNorm can provide strong regularization for overfitting")
        print(f"  📋 Note: Using drop_last=True to prevent single-sample batches")
        print(f"  💡 If you have very small datasets, consider LayerNorm instead")
    if dropout > 0.3:
        print(f"  -> Using deeper classifier due to high dropout")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    criterion = balanced_config.get_loss_function(class_count_dict, num_classes, device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    print(f"Loss function: {type(criterion).__name__}")
    if hasattr(criterion, 'weight') and criterion.weight is not None:
        print(f"Class weights: {criterion.weight.cpu().numpy()}")
        if is_binary:
            print(f"  -> For binary: negative_weight={criterion.weight[0]:.4f}, positive_weight={criterion.weight[1]:.4f}")
    elif hasattr(criterion, 'pos_weight') and criterion.pos_weight is not None:
        print(f"Positive class weight: {criterion.pos_weight.cpu().numpy()}")
    else:
        print("No class weighting applied")
    
    print(f"Optimizer: Adam with learning rate {learning_rate} and weight decay (L2) {weight_decay}")
    
    metrics = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'val_precision_macro': [],
        'val_recall_macro': [],
        'val_f1_macro': [],
        'val_f1_micro': [],
        'val_roc_auc_macro': [],
        'val_roc_auc_micro': [],
        'val_auprc_macro': [],
        'val_auprc_micro': [],
        'val_mcc': [],
        'val_topk_acc_k2': [],
        'val_topk_acc_k3': [],
        'val_ece': [],
        'val_brier': []
    }

    if enable_full_slide_validation:
        metrics.update({
            'val_full_acc': [],
            'val_full_f1_macro': [],
            'val_full_precision_macro': [],
            'val_full_recall_macro': [],
            'val_full_roc_auc_macro': [],
            'val_full_auprc_macro': [],
            'val_full_mcc': []
        })
    
    if is_binary:
        metrics.update({
            'val_sensitivity': [],
            'val_specificity': []
        })
        if enable_full_slide_validation:
            metrics.update({
                'val_full_sensitivity': [],
                'val_full_specificity': []
            })
    
    valid_metrics = list(metrics.keys())
    if best_metric not in valid_metrics:
        raise ValueError(f"best_metric '{best_metric}' not valid. Choose from: {valid_metrics}")
    
    if metric_mode == 'min':
        best_metric_value = float('inf')
        is_better = lambda new_val, best_val: new_val < best_val
    elif metric_mode == 'max':
        best_metric_value = float('-inf')
        is_better = lambda new_val, best_val: new_val > best_val
    else:
        raise ValueError("metric_mode must be 'min' or 'max'")
    
    print(f"Best model selection: {best_metric} ({metric_mode}imize)")
    print(f"Binary classification: {is_binary}")
    
    if early_stopping_patience is not None:
        print(f"Early stopping: {early_stopping_patience} epochs patience")
        early_stopping_counter = 0
        early_stopping_best = best_metric_value
    else:
        print("Early stopping: Disabled")
    
    if gradient_clip_value is not None:
        print(f"Gradient clipping: {gradient_clip_value}")
    else:
        print("Gradient clipping: Disabled")
    
    best_model_path = os.path.join(model_save_dir, 'best_model.pt')
    
    for epoch in range(num_epochs):
        start_time = time.time()

        if hasattr(train_loader.dataset, 'set_epoch'):
            train_loader.dataset.set_epoch(epoch)

        if hasattr(train_loader, 'batch_sampler') and hasattr(train_loader.batch_sampler, 'set_epoch'):
            train_loader.batch_sampler.set_epoch(epoch)

        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []
        
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device).long()
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            
            if gradient_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)
            
            optimizer.step()
            
            train_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_labels.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        val_probs = []
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device).long()
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                
                val_probs.extend(probs)
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_probs = np.array(val_probs)
        
        val_metrics = calculate_comprehensive_metrics(val_labels, val_preds, val_probs, class_names)

        val_topk_acc_k2 = calculate_topk_accuracy(np.array(val_labels), val_probs, k=2)
        val_topk_acc_k3 = calculate_topk_accuracy(np.array(val_labels), val_probs, k=3)
        val_ece = calculate_expected_calibration_error(np.array(val_labels), val_probs, n_bins=10)
        val_brier = calculate_brier_score(np.array(val_labels), val_probs)

        val_full_metrics = None
        if enable_full_slide_validation:
            val_loader.dataset.set_full_slide_mode(True)

            val_full_preds = []
            val_full_labels = []
            val_full_probs = []

            with torch.no_grad():
                for features, labels in val_loader:
                    features = features.to(device)
                    labels = labels.to(device).long()

                    outputs = model(features)

                    probs = torch.softmax(outputs, dim=1).cpu().numpy()
                    preds = torch.argmax(outputs, dim=1).cpu().numpy()

                    val_full_probs.extend(probs)
                    val_full_preds.extend(preds)
                    val_full_labels.extend(labels.cpu().numpy())

            val_full_probs = np.array(val_full_probs)
            val_full_metrics = calculate_comprehensive_metrics(val_full_labels, val_full_preds, val_full_probs, class_names)

            val_loader.dataset.set_full_slide_mode(False)
        
        metrics['train_loss'].append(train_loss)
        metrics['val_loss'].append(val_loss)
        metrics['train_acc'].append(train_acc)
        metrics['val_acc'].append(val_metrics['accuracy'])
        metrics['val_precision_macro'].append(val_metrics['precision_macro'])
        metrics['val_recall_macro'].append(val_metrics['recall_macro'])
        metrics['val_f1_macro'].append(val_metrics['f1_macro'])
        metrics['val_roc_auc_macro'].append(val_metrics['roc_auc_macro'])
        metrics['val_auprc_macro'].append(val_metrics['avg_precision_macro'])
        metrics['val_mcc'].append(val_metrics['mcc'])
        metrics['val_topk_acc_k2'].append(val_topk_acc_k2)
        metrics['val_topk_acc_k3'].append(val_topk_acc_k3)
        metrics['val_ece'].append(val_ece)
        metrics['val_brier'].append(val_brier)

        if not is_binary:
            metrics['val_f1_micro'].append(val_metrics['f1_micro'])
            metrics['val_roc_auc_micro'].append(val_metrics['roc_auc_micro'])
            metrics['val_auprc_micro'].append(val_metrics['avg_precision_micro'])
        else:
            metrics['val_f1_micro'].append(val_metrics['f1_macro'])
            metrics['val_roc_auc_micro'].append(val_metrics['roc_auc_macro'])
            metrics['val_auprc_micro'].append(val_metrics['avg_precision_macro'])
            
            metrics['val_sensitivity'].append(val_metrics.get('sensitivity', val_metrics['recall_macro']))
            metrics['val_specificity'].append(val_metrics.get('specificity', 0.0))

        if enable_full_slide_validation and val_full_metrics is not None:
            metrics['val_full_acc'].append(val_full_metrics['accuracy'])
            metrics['val_full_f1_macro'].append(val_full_metrics['f1_macro'])
            metrics['val_full_precision_macro'].append(val_full_metrics['precision_macro'])
            metrics['val_full_recall_macro'].append(val_full_metrics['recall_macro'])
            metrics['val_full_roc_auc_macro'].append(val_full_metrics['roc_auc_macro'])
            metrics['val_full_auprc_macro'].append(val_full_metrics['avg_precision_macro'])
            metrics['val_full_mcc'].append(val_full_metrics['mcc'])

            if is_binary:
                metrics['val_full_sensitivity'].append(val_full_metrics.get('sensitivity', val_full_metrics['recall_macro']))
                metrics['val_full_specificity'].append(val_full_metrics.get('specificity', 0.0))
        
        current_metric_value = metrics[best_metric][-1]
        model_improved = is_better(current_metric_value, best_metric_value)
        
        if model_improved:
            best_metric_value = current_metric_value
            if early_stopping_patience is not None:
                early_stopping_counter = 0
                early_stopping_best = current_metric_value
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'best_metric': best_metric,
                'best_metric_value': best_metric_value,
                'metric_mode': metric_mode,
                'metrics': metrics,
                'class_names': class_names,
                'num_classes': num_classes,
                'model_config': {
                    'd_model': feature_dim,
                    'latent_dim': latent_dim,
                    'dropout': dropout,
                    'attention_dropout': attention_dropout,
                    'use_layer_norm': use_layer_norm,
                    'use_batch_norm': use_batch_norm,
                    'use_skip_connection': use_skip_connection
                }
            }
            
            if num_classes == 2:
                save_dict['best_val_labels'] = val_labels
                save_dict['best_val_preds'] = val_preds
                save_dict['best_val_probs'] = val_probs
                save_dict['is_binary'] = True
            else:
                save_dict['is_binary'] = False
            
            torch.save(save_dict, best_model_path)
            print(f"🎯 New best {best_metric}: {best_metric_value:.4f} - Model saved!")
        else:
            if early_stopping_patience is not None:
                early_stopping_counter += 1
                print(f"No improvement for {early_stopping_counter}/{early_stopping_patience} epochs")
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{num_epochs} | Time: {epoch_time:.2f}s")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
        print(f"Val Precision (Macro): {val_metrics['precision_macro']:.4f}")
        print(f"Val Recall (Macro): {val_metrics['recall_macro']:.4f}")
        print(f"Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
        print(f"Val ROC AUC (Macro): {val_metrics['roc_auc_macro']:.4f}")
        print(f"Val AUPRC (Macro): {val_metrics['avg_precision_macro']:.4f}")
        print(f"Val MCC: {val_metrics['mcc']:.4f}")
        print(f"Val Top-2 Acc: {val_topk_acc_k2:.4f}")
        print(f"Val Top-3 Acc: {val_topk_acc_k3:.4f}")
        print(f"Val ECE: {val_ece:.4f}")
        print(f"Val Brier: {val_brier:.4f}")

        if not is_binary:
            print(f"Val F1 (Micro): {val_metrics['f1_micro']:.4f}")
            print(f"Val ROC AUC (Micro): {val_metrics['roc_auc_micro']:.4f}")
            print(f"Val AUPRC (Micro): {val_metrics['avg_precision_micro']:.4f}")
        
        if is_binary:
            print(f"Val Sensitivity (Recall): {val_metrics.get('sensitivity', val_metrics['recall_macro']):.4f}")
            print(f"Val Specificity: {val_metrics.get('specificity', 'N/A')}")

        if enable_full_slide_validation and val_full_metrics is not None:
            print(f"Val Full Acc: {val_full_metrics['accuracy']:.4f}")
            print(f"Val Full F1 (Macro): {val_full_metrics['f1_macro']:.4f}")
            print(f"Val Full ROC AUC (Macro): {val_full_metrics['roc_auc_macro']:.4f}")
            print(f"Val Full AUPRC (Macro): {val_full_metrics['avg_precision_macro']:.4f}")
            if is_binary:
                print(f"Val Full Sensitivity: {val_full_metrics.get('sensitivity', val_full_metrics['recall_macro']):.4f}")
                print(f"Val Full Specificity: {val_full_metrics.get('specificity', 'N/A')}")
        
        print(f"📊 {best_metric.upper()}: {current_metric_value:.4f} {'📈' if metric_mode == 'max' else '📉'}")
        
        print("Confusion Matrix (Validation):")
        print(val_metrics['confusion_matrix'])
        print("-" * 80)
        
        if early_stopping_patience is not None and early_stopping_counter >= early_stopping_patience:
            print(f"\n🛑 Early stopping triggered after {early_stopping_patience} epochs without improvement")
            print(f"Best {best_metric}: {early_stopping_best:.4f}")
            break
    
    final_model_path = os.path.join(model_save_dir, 'final_model.pt')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'class_names': class_names,
        'num_classes': num_classes
    }, final_model_path)
    print(f"Saved final model to {final_model_path}")
    
    return model, metrics, class_names, device


def evaluate_model(model, dataloader, class_names, device=None, criterion=None,
                   use_attention_mask=False):
    """
    Evaluate the trained model on a dataset with comprehensive metrics for both binary and multi-class.

    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): DataLoader for test dataset
        class_names (list): List of class names
        device (torch.device): Device to use for evaluation
        criterion (nn.Module): Loss function (optional, for computing validation loss)
        use_attention_mask (bool): If True, dataloader yields (features, labels, mask) and
            mask is passed to model forward. Default False preserves original behavior.

    Returns:
        dict: Dictionary of comprehensive evaluation metrics, including probabilities for binary classification
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0

    with torch.no_grad():
        for batch_data in dataloader:
            if use_attention_mask:
                features, labels, mask = batch_data
                mask = mask.to(device)
            else:
                features, labels = batch_data
                mask = None

            features = features.to(device)
            labels = labels.to(device).long()

            outputs = model(features, attention_mask=mask)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    metrics = calculate_comprehensive_metrics(all_labels, all_preds, all_probs, class_names)

    if criterion is not None:
        metrics['loss'] = total_loss / len(dataloader)

    metrics['raw_labels'] = all_labels
    metrics['raw_predictions'] = all_preds
    metrics['raw_probabilities'] = all_probs

    return metrics

