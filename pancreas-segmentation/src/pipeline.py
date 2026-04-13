"""
Novel contribution: Two-Stage Coarse-to-Fine Pancreas Segmentation Pipeline.

Motivation
----------
Our benchmark reveals two complementary performance profiles:
  - nnU-Net : best accuracy (83.3%) — reliable background suppression
  - V-Net   : best Dice (0.2644)   — fine foreground capture

This pipeline chains them:
  Stage 1 — nnU-Net localizes the pancreatic region via 3D bounding box
  Stage 2 — V-Net performs fine segmentation on the cropped sub-volume

The pairing is empirically justified by our own benchmark, distinguishing
this from heuristic coarse-to-fine designs in prior work.
"""

import numpy as np
from scipy.ndimage import zoom as nd_zoom
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
import matplotlib.pyplot as plt


# ─── Bounding box utilities ───────────────────────────────────────────────────

def extract_bounding_box(prediction_mask, margin=10):
    """
    Extract a 3D bounding box around the predicted positive region.

    Args:
        prediction_mask : 3D array (H, W, D) — nnU-Net output
        margin          : voxel padding added on all sides

    Returns:
        (min_coords, max_coords) as numpy arrays, or None if no region found
    """
    coords = np.argwhere(prediction_mask > 0.5)

    if len(coords) == 0:
        return None

    shape      = np.array(prediction_mask.shape)
    min_coords = np.maximum(coords.min(axis=0) - margin, 0)
    max_coords = np.minimum(coords.max(axis=0) + margin, shape - 1)

    return min_coords, max_coords


def crop_volume_to_bbox(volume, bbox):
    """Crop a 3D volume using bounding box coordinates."""
    (y_min, x_min, z_min), (y_max, x_max, z_max) = bbox
    return volume[y_min:y_max+1, x_min:x_max+1, z_min:z_max+1]


# ─── Two-stage pipeline ───────────────────────────────────────────────────────

def two_stage_pipeline(nnu_net_model, vnet_model, X_input, patch_size=(128, 128, 16)):
    """
    Two-stage coarse-to-fine pancreas segmentation.

    Stage 1 — nnU-Net (localizer):
        Predicts a coarse mask on the full patch.
        Extracts a 3D bounding box around the predicted region.
        High accuracy (83.3%) ensures reliable background suppression.

    Stage 2 — V-Net (fine segmenter):
        Receives the cropped and resized sub-volume.
        High Dice (0.2644) produces fine-grained contours.
        Prediction is reprojected into the original volume space.

    Args:
        nnu_net_model : trained nnU-Net (Stage 1 localizer)
        vnet_model    : trained V-Net (Stage 2 segmenter)
        X_input       : numpy array (N, H, W, D, 1)
        patch_size    : target patch size for V-Net

    Returns:
        numpy array (N, H, W, D) — final segmentation masks
    """
    final_predictions = []

    for i in range(len(X_input)):
        patch = X_input[i:i+1]  # (1, H, W, D, 1)

        # ── Stage 1: coarse localization ────────────────────────────────────
        coarse = nnu_net_model.predict(patch, verbose=0)[0, :, :, :, 0]
        bbox   = extract_bounding_box(coarse, margin=10)

        if bbox is None:
            print(f"  [Sample {i}] nnU-Net: no region detected → empty mask")
            final_predictions.append(np.zeros(patch.shape[1:-1]))
            continue

        # ── Crop original volume to bounding box ────────────────────────────
        vol     = patch[0, :, :, :, 0]
        cropped = crop_volume_to_bbox(vol, bbox)

        # ── Resize to V-Net input size ───────────────────────────────────────
        target       = np.array(patch_size)
        current      = np.array(cropped.shape)
        zoom_in      = target / current
        resized      = nd_zoom(cropped, zoom_in, order=1)
        resized      = resized[np.newaxis, :, :, :, np.newaxis]

        # ── Stage 2: fine segmentation ───────────────────────────────────────
        fine        = vnet_model.predict(resized, verbose=0)[0, :, :, :, 0]

        # ── Reproject to original crop size ─────────────────────────────────
        zoom_out    = current / target
        fine_reprojected = nd_zoom(fine, zoom_out, order=1)

        # ── Place in full-size output mask ───────────────────────────────────
        full_mask = np.zeros(vol.shape)
        (y_min, x_min, z_min), (y_max, x_max, z_max) = bbox
        full_mask[y_min:y_max+1, x_min:x_max+1, z_min:z_max+1] = fine_reprojected

        final_predictions.append(full_mask)

    return np.array(final_predictions)


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_pipeline(nnu_net_model, vnet_model, X_val, y_val):
    """
    Compare nnU-Net alone, V-Net alone, and the two-stage pipeline.

    Args:
        nnu_net_model : trained nnU-Net
        vnet_model    : trained V-Net
        X_val         : validation patches
        y_val         : validation masks

    Returns:
        dict mapping configuration name -> metrics dict
    """
    print("Generating predictions...")
    pred_nnu  = nnu_net_model.predict(X_val, verbose=0)
    pred_vnet = vnet_model.predict(X_val, verbose=0)

    print("Running two-stage pipeline...")
    pred_pipe = two_stage_pipeline(nnu_net_model, vnet_model, X_val)[..., np.newaxis]

    y_true = y_val.flatten()
    results = {}

    for name, pred in [
        ("nnU-Net (Stage 1 only)",        pred_nnu),
        ("V-Net (Stage 2 only)",          pred_vnet),
        ("Two-stage pipeline (proposed)", pred_pipe),
    ]:
        pf = pred.flatten()
        pb = (pf > 0.5).astype(int)
        results[name] = {
            "Dice"     : (2 * np.sum(y_true * pb)) / (np.sum(y_true) + np.sum(pb) + 1e-6),
            "Accuracy" : accuracy_score(y_true, pb),
            "Precision": precision_score(y_true, pb, zero_division=0),
            "Recall"   : recall_score(y_true, pb, zero_division=0),
            "F1"       : f1_score(y_true, pb, zero_division=0),
            "AUC"      : roc_auc_score(y_true, pf),
        }

    # Print table
    header = f"{'Model':<35} {'Dice':>8} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}"
    print("\n" + "=" * 90)
    print(header)
    print("-" * 90)
    for name, m in results.items():
        print(f"{name:<35} {m['Dice']:>8.4f} {m['Accuracy']:>10.4f} "
              f"{m['Precision']:>10.4f} {m['Recall']:>8.4f} "
              f"{m['F1']:>8.4f} {m['AUC']:>8.4f}")
    print("=" * 90)

    # Delta vs V-Net
    pipe  = results["Two-stage pipeline (proposed)"]
    vnet_r = results["V-Net (Stage 2 only)"]
    print("\nPipeline improvement over V-Net alone:")
    for k in ["Dice", "Precision", "Recall", "F1", "AUC"]:
        d = pipe[k] - vnet_r[k]
        print(f"  {k:<12}: {'+'if d>=0 else ''}{d:.4f}")

    return results


# ─── Ablation study ───────────────────────────────────────────────────────────

def ablation_study(nnu_net_model, vnet_model, X_val, y_val, save_path=None):
    """
    Ablation study isolating each pipeline stage:
      A — V-Net on full patch (no localization)
      B — nnU-Net output used directly
      C — Full two-stage pipeline (proposed)

    Args:
        nnu_net_model : trained nnU-Net
        vnet_model    : trained V-Net
        X_val         : validation patches
        y_val         : validation masks
        save_path     : optional path to save bar chart

    Returns:
        dict mapping configuration name -> metrics dict
    """
    y_true = y_val.flatten()
    configs = {}

    # Config A
    pa     = vnet_model.predict(X_val, verbose=0).flatten()
    pb_a   = (pa > 0.5).astype(int)
    configs["A: V-Net (no localization)"] = {
        "Dice"     : (2 * np.sum(y_true * pb_a)) / (np.sum(y_true) + np.sum(pb_a) + 1e-6),
        "Precision": precision_score(y_true, pb_a, zero_division=0),
        "Recall"   : recall_score(y_true, pb_a, zero_division=0),
        "F1"       : f1_score(y_true, pb_a, zero_division=0),
    }

    # Config B
    pb_    = nnu_net_model.predict(X_val, verbose=0).flatten()
    pb_b   = (pb_ > 0.5).astype(int)
    configs["B: nnU-Net (no fine seg)"] = {
        "Dice"     : (2 * np.sum(y_true * pb_b)) / (np.sum(y_true) + np.sum(pb_b) + 1e-6),
        "Precision": precision_score(y_true, pb_b, zero_division=0),
        "Recall"   : recall_score(y_true, pb_b, zero_division=0),
        "F1"       : f1_score(y_true, pb_b, zero_division=0),
    }

    # Config C
    pc     = two_stage_pipeline(nnu_net_model, vnet_model, X_val).flatten()
    pb_c   = (pc > 0.5).astype(int)
    configs["C: Full pipeline (proposed)"] = {
        "Dice"     : (2 * np.sum(y_true * pb_c)) / (np.sum(y_true) + np.sum(pb_c) + 1e-6),
        "Precision": precision_score(y_true, pb_c, zero_division=0),
        "Recall"   : recall_score(y_true, pb_c, zero_division=0),
        "F1"       : f1_score(y_true, pb_c, zero_division=0),
    }

    # Print table
    print("\nAblation Study")
    print("=" * 65)
    print(f"{'Config':<35} {'Dice':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 65)
    for name, m in configs.items():
        print(f"{name:<35} {m['Dice']:>8.4f} {m['Precision']:>10.4f} "
              f"{m['Recall']:>8.4f} {m['F1']:>8.4f}")
    print("=" * 65)

    # Bar chart
    metrics_plot = ["Dice", "Precision", "Recall", "F1"]
    x      = np.arange(len(metrics_plot))
    width  = 0.25
    colors = ['#4878CF', '#6ACC65', '#D65F5F']

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, m) in enumerate(configs.items()):
        vals = [m[k] for k in metrics_plot]
        bars = ax.bar(x + i * width, vals, width, label=name, color=colors[i], alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.005,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Ablation Study — Contribution of Each Pipeline Stage', fontsize=13)
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_plot, fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    return configs
