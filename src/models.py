"""Modelos DenseNet-LSTM usados en el examen."""

import tensorflow as tf
from tensorflow.keras.layers import (
    AveragePooling1D,
    BatchNormalization,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LSTM,
    MaxPooling1D,
    ReLU,
)


def capa_densa(x, growth_rate, dropout, nombre):
    # BN + ReLU + conv 1x1 es el cuello de botella de DenseNet.
    y = BatchNormalization(name=f"{nombre}_bn")(x)
    y = ReLU(name=f"{nombre}_relu1")(y)
    y = Conv1D(4 * growth_rate, 1, padding="same", use_bias=False, name=f"{nombre}_conv1")(y)

    y = BatchNormalization(name=f"{nombre}_bn2")(y)
    y = ReLU(name=f"{nombre}_relu2")(y)
    y = Conv1D(growth_rate, 3, padding="same", use_bias=False, name=f"{nombre}_conv3")(y)
    y = Dropout(dropout, name=f"{nombre}_dropout")(y)

    # Aqui esta la conexion densa: se pega lo anterior con lo nuevo.
    return Concatenate(name=f"{nombre}_concat")([x, y])


def bloque_denso(x, cantidad_capas, growth_rate, dropout, nombre):
    for i in range(cantidad_capas):
        x = capa_densa(x, growth_rate, dropout, f"{nombre}_capa{i}")
    return x


def transicion(x, filtros, nombre):
    x = BatchNormalization(name=f"{nombre}_bn")(x)
    x = Conv1D(filtros, 1, padding="same", use_bias=False, name=f"{nombre}_conv")(x)
    x = AveragePooling1D(pool_size=2, strides=2, name=f"{nombre}_avgpool")(x)
    return x


def parte_densenet(x):
    capas_por_bloque = (3, 6, 12, 8)
    growth_rate = 11
    dropout = 0.3

    for numero, capas in enumerate(capas_por_bloque, start=1):
        x = bloque_denso(x, capas, growth_rate, dropout, f"bloque{numero}")
        # En el modelo del paper esta transicion queda con 5 filtros.
        x = transicion(x, filtros=5, nombre=f"transicion{numero}")

    return x


def build_densenet_lstm(input_shape=(850, 52), num_classes=5, lstm_position="end", lstm_units=32):
    if lstm_position not in ("end", "start"):
        raise ValueError("lstm_position debe ser 'end' o 'start'")

    entrada = Input(shape=input_shape, name="entrada_csi")
    x = entrada

    if lstm_position == "start":
        x = LSTM(lstm_units, return_sequences=True, name="lstm_inicio")(x)

    x = Conv1D(11, 7, strides=2, padding="same", use_bias=False, name="conv_inicial")(x)
    x = MaxPooling1D(pool_size=3, strides=2, name="maxpool_inicial")(x)

    x = parte_densenet(x)

    if lstm_position == "end":
        x = LSTM(lstm_units, return_sequences=True, name="lstm_final")(x)

    x = GlobalAveragePooling1D(name="promedio_global")(x)
    salida = Dense(num_classes, activation="softmax", name="salida")(x)

    return tf.keras.Model(entrada, salida, name=f"densenet_lstm_{lstm_position}")


def compile_model(model, learning_rate=1e-4):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
