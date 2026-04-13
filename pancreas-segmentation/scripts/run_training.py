"""
Main training script.

Usage:
    python scripts/run_training.py

Trains all enabled models from configs/config.yaml,
then runs the two-stage pipeline evaluation and ablation study.
"""

import os
import yaml
import pandas as pd

from src.dataset import get_patient_id_mapping, load_dataset
from src.models import build_model
from src.train import train_model, split_data
from src.evaluate import evaluate_all_models, plot_roc_curves, plot_confusion_matrices, visualize_predictions
from src.pipeline import two_stage_pipeline, evaluate_pipeline, ablation_study


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()

    # ── Load metadata ──────────────────────────────────────────────────────────
    metadata_path = os.path.join(cfg['paths']['base'], 'Pancreas-CT', 'metadata.csv')
    metadata      = pd.read_csv(metadata_path)

    # ── Build patient mapping ──────────────────────────────────────────────────
    patient_mapping = get_patient_id_mapping(metadata)

    # ── Load dataset ───────────────────────────────────────────────────────────
    ds  = cfg['dataset']
    X, y = load_dataset(
        patient_mapping,
        num_patients      = ds['num_patients'],
        patch_size        = tuple(ds['patch_size']),
        augment           = ds['augment'],
        num_augmentations = ds['num_augmentations'],
    )

    X_train, X_val, y_train, y_val = split_data(
        X, y, test_size=ds['val_split'], random_state=ds['random_state']
    )
    print(f"Train: {X_train.shape} | Val: {X_val.shape}")

    # ── Train models ───────────────────────────────────────────────────────────
    input_shape = X_train.shape[1:]
    tr          = cfg['training']
    trained     = {}

    model_keys = ['unet', 'vnet', 'attention_unet', 'nnu_net', 'unetpp', 'deeplabv3']

    for key in model_keys:
        mcfg = cfg['models'].get(key, {})
        if not mcfg.get('enabled', True):
            print(f"Skipping {key}")
            continue

        print(f"\n{'='*50}\nTraining {key}\n{'='*50}")
        model = build_model(key, input_shape, learning_rate=tr['learning_rate'])
        history, t = train_model(
            model, X_train, y_train, X_val, y_val,
            model_name = key,
            epochs     = tr['epochs'],
            batch_size = tr['batch_size'],
        )
        model.load_weights(f"{key}_best.h5")
        trained[key] = model
        print(f"{key} done in {t:.1f}s")

    # ── Evaluate all models ────────────────────────────────────────────────────
    os.makedirs(cfg['paths']['output'], exist_ok=True)
    out = cfg['paths']['output']

    evaluate_all_models(trained, X_val, y_val)
    plot_roc_curves(trained, X_val, y_val, save_path=f"{out}/roc_curves.png")
    plot_confusion_matrices(trained, X_val, y_val, save_path=f"{out}/confusion_matrices.png")
    visualize_predictions(trained, X_val, y_val, save_path=f"{out}/predictions.png")

    # ── Two-stage pipeline ─────────────────────────────────────────────────────
    pcfg = cfg['pipeline']
    if pcfg['localizer'] in trained and pcfg['segmenter'] in trained:
        loc = trained[pcfg['localizer']]
        seg = trained[pcfg['segmenter']]

        pipeline_results = evaluate_pipeline(loc, seg, X_val, y_val)
        ablation_study(loc, seg, X_val, y_val, save_path=f"{out}/ablation.png")

        # Add pipeline to ROC comparison
        pipe_pred = two_stage_pipeline(loc, seg, X_val).flatten()
        plot_roc_curves(
            trained, X_val, y_val,
            extra_preds={"Two-stage pipeline": pipe_pred},
            save_path=f"{out}/roc_with_pipeline.png"
        )
    else:
        print("Pipeline skipped: localizer or segmenter not trained.")

    print("\nAll done. Results saved to", out)


if __name__ == "__main__":
    main()
