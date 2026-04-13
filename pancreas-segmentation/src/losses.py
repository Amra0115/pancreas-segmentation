"""
Custom loss functions and metrics for pancreas segmentation.
"""

import tensorflow.keras.backend as K


def dice_coefficient(y_true, y_pred, smooth=1.0):
    """
    Dice coefficient metric.
    Measures overlap between predicted and ground truth masks.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred):
    """Dice loss = 1 - Dice coefficient."""
    return 1 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    """
    Combined loss = Binary Cross-Entropy + Dice Loss.
    Addresses class imbalance while optimizing spatial overlap.
    """
    return K.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)
