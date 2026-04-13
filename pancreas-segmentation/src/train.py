"""
Training utilities: callbacks, train loop, data splitting.
"""

import time
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


def get_callbacks(model_name, monitor='val_dice_coefficient',
                  patience_es=10, patience_lr=5, factor=0.2, min_lr=1e-6):
    """
    Build standard training callbacks.

    Args:
        model_name  : prefix for the saved .h5 file
        monitor     : metric to track
        patience_es : early stopping patience
        patience_lr : LR reduction patience
        factor      : LR reduction factor
        min_lr      : minimum learning rate

    Returns:
        list of Keras callbacks
    """
    checkpoint = ModelCheckpoint(
        f"{model_name}_best.h5",
        monitor=monitor,
        verbose=1,
        save_best_only=True,
        mode='max'
    )
    early_stopping = EarlyStopping(
        monitor=monitor,
        patience=patience_es,
        verbose=1,
        mode='max'
    )
    reduce_lr = ReduceLROnPlateau(
        monitor=monitor,
        factor=factor,
        patience=patience_lr,
        verbose=1,
        mode='max',
        min_lr=min_lr
    )
    return [checkpoint, early_stopping, reduce_lr]


def train_model(model, X_train, y_train, X_val, y_val,
                model_name, epochs=50, batch_size=2):
    """
    Train a model with standard callbacks.

    Args:
        model      : compiled Keras model
        X_train    : training patches (N, H, W, D, C)
        y_train    : training masks
        X_val      : validation patches
        y_val      : validation masks
        model_name : name prefix for checkpoint file
        epochs     : maximum epochs
        batch_size : mini-batch size

    Returns:
        history        : Keras History object
        training_time  : elapsed seconds
    """
    callbacks = get_callbacks(model_name)

    start   = time.time()
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start
    print(f"Training time: {training_time:.2f} seconds")
    return history, training_time


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into train / validation sets.

    Args:
        X           : patch array
        y           : mask array
        test_size   : fraction for validation
        random_state: reproducibility seed

    Returns:
        X_train, X_val, y_train, y_val
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
