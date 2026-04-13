"""
Evaluation utilities: metrics, ROC curves, confusion matrices, visual comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_curve, auc,
    precision_score, recall_score, f1_score, roc_auc_score
)


def compute_metrics(y_true, y_pred_prob, threshold=0.5):
    """
    Compute all segmentation metrics for a single model.

    Args:
        y_true      : ground truth flat array
        y_pred_prob : predicted probabilities flat array
        threshold   : binarization threshold

    Returns:
        dict with Dice, Accuracy, Precision, Recall, F1, AUC
    """
    y_pred = (y_pred_prob > threshold).astype(int)
    dice   = (2 * np.sum(y_true * y_pred)) / (np.sum(y_true) + np.sum(y_pred) + 1e-6)

    return {
        'Dice'     : dice,
        'Accuracy' : accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall'   : recall_score(y_true, y_pred, zero_division=0),
        'F1'       : f1_score(y_true, y_pred, zero_division=0),
        'AUC'      : roc_auc_score(y_true, y_pred_prob),
    }


def evaluate_all_models(models_dict, X_val, y_val):
    """
    Evaluate multiple models and print a comparison table.

    Args:
        models_dict : dict mapping model_name -> Keras model
        X_val       : validation patches
        y_val       : validation masks

    Returns:
        dict mapping model_name -> metrics dict
    """
    y_true_flat = y_val.flatten()
    results     = {}

    for name, model in models_dict.items():
        print(f"Evaluating {name}...")
        pred        = model.predict(X_val, verbose=0).flatten()
        results[name] = compute_metrics(y_true_flat, pred)

    # Print table
    header = f"{'Model':<20} {'Dice':>8} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}"
    print("\n" + "=" * 75)
    print(header)
    print("-" * 75)
    for name, m in results.items():
        print(f"{name:<20} {m['Dice']:>8.4f} {m['Accuracy']:>10.4f} "
              f"{m['Precision']:>10.4f} {m['Recall']:>8.4f} "
              f"{m['F1']:>8.4f} {m['AUC']:>8.4f}")
    print("=" * 75)

    best = {k: max(results, key=lambda n: results[n][k]) for k in ['Dice','Accuracy','Precision','Recall','F1','AUC']}
    print("\nBest per metric:")
    for metric, winner in best.items():
        print(f"  {metric:<12}: {winner}")

    return results


def plot_roc_curves(models_dict, X_val, y_val, extra_preds=None, save_path=None):
    """
    Plot ROC curves for all models, with optional extra predictions (e.g. pipeline).

    Args:
        models_dict  : dict name -> model
        X_val        : validation patches
        y_val        : validation masks
        extra_preds  : dict name -> flat probability array (e.g. two-stage pipeline)
        save_path    : if set, save figure to this path
    """
    y_true_flat = y_val.flatten()
    colors = ['#4878CF', '#6ACC65', '#D65F5F', '#B47CC7', '#C4AD66', '#77BEDB']

    plt.figure(figsize=(10, 8))

    for (name, model), color in zip(models_dict.items(), colors):
        pred = model.predict(X_val, verbose=0).flatten()
        fpr, tpr, _ = roc_curve(y_true_flat, pred)
        plt.plot(fpr, tpr, lw=1.5, color=color, linestyle='--',
                 label=f'{name} (AUC={auc(fpr,tpr):.3f})', alpha=0.75)

    if extra_preds:
        for name, pred in extra_preds.items():
            fpr, tpr, _ = roc_curve(y_true_flat, pred)
            plt.plot(fpr, tpr, lw=3, color='red',
                     label=f'{name} (AUC={auc(fpr,tpr):.3f})')

    plt.plot([0,1], [0,1], 'k--', lw=1)
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=13)
    plt.ylabel('True Positive Rate', fontsize=13)
    plt.title('ROC Curves — All Models', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion_matrices(models_dict, X_val, y_val, save_path=None):
    """
    Plot normalized confusion matrices for all models side by side.

    Args:
        models_dict : dict name -> model
        X_val       : validation patches
        y_val       : validation masks
        save_path   : optional save path
    """
    y_true_flat = y_val.flatten()
    n = len(models_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))

    for ax, (name, model) in zip(axes, models_dict.items()):
        pred   = (model.predict(X_val, verbose=0).flatten() > 0.5).astype(int)
        cm     = confusion_matrix(y_true_flat, pred)
        cm_n   = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        acc    = accuracy_score(y_true_flat, pred)

        sns.heatmap(cm_n, annot=True, fmt='.2f', cmap='Blues', ax=ax)
        ax.set_title(f'{name}\nAccuracy: {acc:.4f}')
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_predictions(models_dict, X_val, y_val,
                           sample_indices=(0, 5, 10), save_path=None):
    """
    Visualize ground truth vs model predictions on middle axial slices.

    Args:
        models_dict    : dict name -> model (or dict name -> pred array)
        X_val          : validation patches
        y_val          : validation masks
        sample_indices : which patch indices to show
        save_path      : optional save path
    """
    n_models  = len(models_dict)
    n_samples = len(sample_indices)
    fig, axes = plt.subplots(n_models + 1, n_samples, figsize=(5 * n_samples, 5 * (n_models + 1)))

    slice_idx = X_val.shape[3] // 2

    for col, idx in enumerate(sample_indices):
        img  = X_val[idx, :, :, slice_idx, 0]
        mask = y_val[idx, :, :, slice_idx, 0]
        axes[0, col].imshow(img, cmap='gray')
        axes[0, col].imshow(mask, cmap='jet', alpha=0.45)
        axes[0, col].set_title(f'Ground Truth — Sample {idx}')
        axes[0, col].axis('off')

    for row, (name, model_or_pred) in enumerate(models_dict.items(), start=1):
        if hasattr(model_or_pred, 'predict'):
            pred = model_or_pred.predict(X_val, verbose=0)
        else:
            pred = model_or_pred  # already an array

        for col, idx in enumerate(sample_indices):
            img  = X_val[idx, :, :, slice_idx, 0]
            if pred.ndim == 5:
                m = (pred[idx, :, :, slice_idx, 0] > 0.5)
            else:
                m = (pred[idx, :, :, slice_idx] > 0.5)

            gt   = y_val[idx, :, :, slice_idx, 0].flatten()
            pd_  = m.flatten().astype(float)
            dice = (2 * np.sum(gt * pd_)) / (np.sum(gt) + np.sum(pd_) + 1e-6)

            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].imshow(m, cmap='jet', alpha=0.45)
            axes[row, col].set_title(f'{name}\nDice={dice:.3f}')
            axes[row, col].axis('off')

    plt.suptitle('Model Predictions vs Ground Truth', fontsize=14, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
