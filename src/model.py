import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers


def residual_block(x, filters, downsample=False):
    stride = 2 if downsample else 1
    shortcut = x

    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    if downsample or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_fer_model(num_classes: int = 7, input_shape: tuple = (48, 48, 1)) -> Model:
    inputs = layers.Input(shape=input_shape)

    # Stem
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Residual blocks
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = layers.Dropout(0.25)(x)

    x = residual_block(x, 128, downsample=True)
    x = residual_block(x, 128)
    x = layers.Dropout(0.25)(x)

    x = residual_block(x, 256, downsample=True)
    x = residual_block(x, 256)
    x = layers.Dropout(0.3)(x)

    x = residual_block(x, 512, downsample=True)
    x = residual_block(x, 512)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="fer_resnet")


if __name__ == "__main__":
    model = build_fer_model()
    model.summary()
