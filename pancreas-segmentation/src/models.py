"""
3D segmentation model architectures for pancreas CT segmentation.

Models implemented:
    - 3D U-Net
    - V-Net (residual connections)
    - Attention U-Net
    - nnU-Net (adaptive depth)
    - UNet++ (nested dense skip connections)
    - DeepLabV3+ 3D (ASPP)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv3D, Conv3DTranspose, MaxPooling3D, UpSampling3D,
    concatenate, BatchNormalization, Dropout, Activation,
    GlobalAveragePooling3D, Reshape, Add
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
import tensorflow.keras.backend as K

from src.losses import dice_coefficient, combined_loss


# ─── 3D U-Net ─────────────────────────────────────────────────────────────────

def create_3d_unet(input_shape, num_filters=16):
    """
    3D U-Net with encoder-decoder skip connections.

    Args:
        input_shape : (H, W, D, C) — patch input shape
        num_filters : base filter count (doubled at each level)

    Returns:
        Keras Model
    """
    inputs = Input(input_shape)

    # Encoder
    def enc_block(x, f):
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        return x

    c1 = enc_block(inputs, num_filters);     p1 = MaxPooling3D(2)(c1)
    c2 = enc_block(p1, num_filters * 2);     p2 = MaxPooling3D(2)(c2)
    c3 = enc_block(p2, num_filters * 4);     p3 = MaxPooling3D(2)(c3)

    # Bottleneck
    c4 = enc_block(p3, num_filters * 8)
    c4 = Dropout(0.3)(c4)

    # Decoder
    def dec_block(x, skip, f):
        x = Conv3DTranspose(f, 2, strides=2, padding='same')(x)
        x = concatenate([x, skip])
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        return x

    u3 = dec_block(c4, c3, num_filters * 4)
    u2 = dec_block(u3, c2, num_filters * 2)
    u1 = dec_block(u2, c1, num_filters)

    outputs = Conv3D(1, 1, activation='sigmoid')(u1)
    return Model(inputs, outputs, name='UNet3D')


# ─── V-Net ────────────────────────────────────────────────────────────────────

def create_vnet(input_shape, num_filters=16):
    """
    V-Net: 3D U-Net with additive residual connections.
    Residual connections preserve positive-class gradients under class imbalance.

    Args:
        input_shape : (H, W, D, C)
        num_filters : base filter count

    Returns:
        Keras Model
    """
    inputs = Input(input_shape)

    def res_enc_block(x, f):
        h = Conv3D(f, 3, padding='same')(x); h = BatchNormalization()(h); h = Activation('relu')(h)
        h = Conv3D(f, 3, padding='same')(h); h = BatchNormalization()(h); h = Activation('relu')(h)
        r = Conv3D(f, 1, padding='same')(x)
        return layers.add([h, r])

    def res_dec_block(x, skip, f):
        x = Conv3DTranspose(f, 2, strides=2, padding='same')(x)
        cat = concatenate([x, skip])
        h = Conv3D(f, 3, padding='same')(cat); h = BatchNormalization()(h); h = Activation('relu')(h)
        h = Conv3D(f, 3, padding='same')(h);   h = BatchNormalization()(h); h = Activation('relu')(h)
        r = Conv3D(f, 1, padding='same')(cat)
        return layers.add([h, r])

    c1 = res_enc_block(inputs, num_filters);    p1 = MaxPooling3D(2)(c1)
    c2 = res_enc_block(p1, num_filters * 2);    p2 = MaxPooling3D(2)(c2)
    c3 = res_enc_block(p2, num_filters * 4);    p3 = MaxPooling3D(2)(c3)

    # Bottleneck with residual
    h  = Conv3D(num_filters * 8, 3, padding='same')(p3); h = BatchNormalization()(h); h = Activation('relu')(h)
    h  = Conv3D(num_filters * 8, 3, padding='same')(h);  h = BatchNormalization()(h); h = Activation('relu')(h)
    h  = Dropout(0.3)(h)
    c4 = layers.add([h, Conv3D(num_filters * 8, 1, padding='same')(p3)])

    u3 = res_dec_block(c4, c3, num_filters * 4)
    u2 = res_dec_block(u3, c2, num_filters * 2)
    u1 = res_dec_block(u2, c1, num_filters)

    outputs = Conv3D(1, 1, activation='sigmoid')(u1)
    return Model(inputs, outputs, name='VNet3D')


# ─── Attention U-Net ──────────────────────────────────────────────────────────

def _attention_gate(x, g, filters):
    """Soft attention gate: scales skip connection by learned attention coefficients."""
    theta = Conv3D(filters, 1, padding='same')(x)
    phi   = Conv3D(filters, 1, padding='same')(g)
    f     = Activation('relu')(theta + phi)
    coef  = Activation('sigmoid')(Conv3D(1, 1, padding='same')(f))
    return x * coef


def create_attention_unet(input_shape, num_filters=16):
    """
    Attention U-Net: skip connections filtered by attention gates.

    Args:
        input_shape : (H, W, D, C)
        num_filters : base filter count

    Returns:
        Keras Model
    """
    inputs = Input(input_shape)

    def enc_block(x, f):
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        x = Conv3D(f, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
        return x

    c1 = enc_block(inputs, num_filters);     p1 = MaxPooling3D(2)(c1)
    c2 = enc_block(p1, num_filters * 2);     p2 = MaxPooling3D(2)(c2)
    c3 = enc_block(p2, num_filters * 4);     p3 = MaxPooling3D(2)(c3)

    c4 = enc_block(p3, num_filters * 8)
    c4 = Dropout(0.3)(c4)

    def att_dec_block(x, skip, f):
        up  = Conv3DTranspose(f, 2, strides=2, padding='same')(x)
        att = _attention_gate(skip, up, f)
        cat = concatenate([up, att])
        h   = Conv3D(f, 3, padding='same')(cat); h = BatchNormalization()(h); h = Activation('relu')(h)
        h   = Conv3D(f, 3, padding='same')(h);   h = BatchNormalization()(h); h = Activation('relu')(h)
        return h

    u3 = att_dec_block(c4, c3, num_filters * 4)
    u2 = att_dec_block(u3, c2, num_filters * 2)
    u1 = att_dec_block(u2, c1, num_filters)

    outputs = Conv3D(1, 1, activation='sigmoid')(u1)
    return Model(inputs, outputs, name='AttentionUNet3D')


# ─── nnU-Net ──────────────────────────────────────────────────────────────────

def _conv_block(x, f, name_prefix=''):
    x = Conv3D(f, 3, padding='same', name=f'{name_prefix}_c1')(x)
    x = BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = Activation('relu', name=f'{name_prefix}_a1')(x)
    x = Conv3D(f, 3, padding='same', name=f'{name_prefix}_c2')(x)
    x = BatchNormalization(name=f'{name_prefix}_bn2')(x)
    x = Activation('relu', name=f'{name_prefix}_a2')(x)
    return x

def _encoder_block(x, f, name_prefix=''):
    conv = _conv_block(x, f, name_prefix=f'{name_prefix}_enc')
    pool = MaxPooling3D(2, name=f'{name_prefix}_pool')(conv)
    return conv, pool

def _decoder_block(x, skip, f, name_prefix=''):
    x = Conv3DTranspose(f, 2, strides=2, padding='same', name=f'{name_prefix}_up')(x)
    x = concatenate([x, skip], name=f'{name_prefix}_cat')
    x = _conv_block(x, f, name_prefix=f'{name_prefix}_dec')
    return x


def create_nnu_net(input_shape, num_classes=1, base_filters=16, depth=4, dropout_rate=0.3):
    """
    nnU-Net: adaptive depth 3D U-Net.
    Automatically limits depth based on minimum spatial dimension.

    Args:
        input_shape  : (H, W, D, C)
        num_classes  : output channels (1 = binary segmentation)
        base_filters : initial filter count
        depth        : maximum network depth
        dropout_rate : bottleneck dropout rate

    Returns:
        Keras Model
    """
    min_dim       = min(input_shape[:3])
    actual_depth  = min(depth, int(np.floor(np.log2(min_dim))))
    print(f"nnU-Net depth: {actual_depth} (requested {depth}, min_dim {min_dim})")

    inputs = Input(input_shape, name='input')
    skips  = []
    x      = inputs

    for i in range(actual_depth):
        conv, x = _encoder_block(x, base_filters * (2 ** i), name_prefix=f'L{i+1}')
        skips.append(conv)

    x = _conv_block(x, base_filters * (2 ** actual_depth), name_prefix='bottleneck')
    x = Dropout(dropout_rate, name='bottleneck_drop')(x)

    for i in range(actual_depth):
        idx = actual_depth - i - 1
        x   = _decoder_block(x, skips[idx], base_filters * (2 ** idx), name_prefix=f'L{idx+1}_up')

    outputs = Conv3D(num_classes, 1, activation='sigmoid', name='output')(x)
    return Model(inputs, outputs, name='nnUNet3D')


# ─── UNet++ ───────────────────────────────────────────────────────────────────

def create_basic_unetpp(input_shape, num_classes=1, base_filters=16, depth=4, dropout_rate=0.3):
    """
    UNet++ (simplified): nested skip connections with semantic gap bridging.
    Each skip connection passes through an additional convolution before concatenation.

    Args:
        input_shape  : (H, W, D, C)
        num_classes  : output channels
        base_filters : initial filter count
        depth        : encoder depth
        dropout_rate : bottleneck dropout

    Returns:
        Keras Model
    """
    inputs = Input(input_shape)
    skips  = {}
    x      = inputs

    for i in range(depth):
        f  = base_filters * (2 ** i)
        x  = _conv_block(x, f, name_prefix=f'enc_{i}')
        skips[f'enc_{i}'] = x
        x  = MaxPooling3D(2)(x)

    x = _conv_block(x, base_filters * (2 ** depth), name_prefix='bottleneck')
    x = Dropout(dropout_rate)(x)

    for i in range(depth - 1, -1, -1):
        f             = base_filters * (2 ** i)
        x             = UpSampling3D(2)(x)
        processed     = _conv_block(skips[f'enc_{i}'], f, name_prefix=f'skip_proc_{i}')
        x             = concatenate([x, processed])
        x             = _conv_block(x, f, name_prefix=f'dec_{i}')
        skips[f'dec_{i}'] = x

    outputs = Conv3D(num_classes, 1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='UNetPP3D')


# ─── DeepLabV3+ 3D ────────────────────────────────────────────────────────────

def _conv_bn_relu(x, f, size, strides=(1,1,1), dilation_rate=(1,1,1), use_bias=False):
    x = Conv3D(f, size, strides=strides, padding='same',
               dilation_rate=dilation_rate, use_bias=use_bias)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def _aspp(x, filters):
    """
    Atrous Spatial Pyramid Pooling (3D).
    Captures multi-scale context via parallel dilated convolutions.
    Dilation rates (2, 4, 6) are reduced from the 2D original (6, 12, 18)
    to fit 3D memory constraints.
    """
    shape = K.int_shape(x)

    gap = GlobalAveragePooling3D()(x)
    gap = Reshape((1, 1, 1, filters))(gap)
    gap = Conv3D(filters, 1, padding='same', use_bias=False)(gap)
    gap = BatchNormalization()(gap)
    gap = Activation('relu')(gap)
    gap = UpSampling3D(size=(shape[1], shape[2], shape[3]))(gap)

    b0 = _conv_bn_relu(x, filters, 1)
    b1 = _conv_bn_relu(x, filters, 3, dilation_rate=(2, 2, 2))
    b2 = _conv_bn_relu(x, filters, 3, dilation_rate=(4, 4, 4))
    b3 = _conv_bn_relu(x, filters, 3, dilation_rate=(6, 6, 6))

    out = concatenate([gap, b0, b1, b2, b3])
    return _conv_bn_relu(out, filters, 1)


def create_simplified_deeplabv3(input_shape, num_classes=1, base_filters=16):
    """
    Simplified 3D DeepLabV3+ with ASPP bottleneck and skip connections.

    Args:
        input_shape  : (H, W, D, C)
        num_classes  : output channels
        base_filters : initial filter count

    Returns:
        Keras Model
    """
    inputs = Input(input_shape)

    x     = _conv_bn_relu(inputs, base_filters, 3)
    x     = _conv_bn_relu(x, base_filters, 3)
    skip1 = x

    x     = MaxPooling3D(2)(x)
    x     = _conv_bn_relu(x, base_filters * 2, 3)
    x     = _conv_bn_relu(x, base_filters * 2, 3)
    skip2 = x

    x     = MaxPooling3D(2)(x)
    x     = _conv_bn_relu(x, base_filters * 4, 3)
    x     = _conv_bn_relu(x, base_filters * 4, 3)
    skip3 = x

    x = MaxPooling3D(2)(x)
    x = _conv_bn_relu(x, base_filters * 8, 3)
    x = _conv_bn_relu(x, base_filters * 8, 3)
    x = _aspp(x, base_filters * 8)

    x = UpSampling3D(2)(x)
    x = concatenate([x, _conv_bn_relu(skip3, base_filters * 4, 1)])
    x = _conv_bn_relu(x, base_filters * 4, 3)
    x = _conv_bn_relu(x, base_filters * 4, 3)

    x = UpSampling3D(2)(x)
    x = concatenate([x, _conv_bn_relu(skip2, base_filters * 2, 1)])
    x = _conv_bn_relu(x, base_filters * 2, 3)
    x = _conv_bn_relu(x, base_filters * 2, 3)

    x = UpSampling3D(2)(x)
    x = concatenate([x, _conv_bn_relu(skip1, base_filters, 1)])
    x = _conv_bn_relu(x, base_filters, 3)
    x = _conv_bn_relu(x, base_filters, 3)

    outputs = Conv3D(num_classes, 1, activation='sigmoid')(x)
    return Model(inputs, outputs, name='DeepLabV3Plus3D')


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_model(name, input_shape, learning_rate=1e-4):
    """
    Build and compile a model by name.

    Args:
        name         : one of 'unet', 'vnet', 'attention_unet', 'nnu_net',
                       'unetpp', 'deeplabv3'
        input_shape  : (H, W, D, C)
        learning_rate: Adam learning rate

    Returns:
        Compiled Keras Model
    """
    builders = {
        'unet'          : create_3d_unet,
        'vnet'          : create_vnet,
        'attention_unet': create_attention_unet,
        'nnu_net'       : create_nnu_net,
        'unetpp'        : create_basic_unetpp,
        'deeplabv3'     : create_simplified_deeplabv3,
    }
    assert name in builders, f"Unknown model '{name}'. Choose from {list(builders)}"

    model = builders[name](input_shape)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=combined_loss,
        metrics=[dice_coefficient, 'binary_accuracy', Precision(), Recall()]
    )
    return model
