"""Entrena y evalua las dos versiones del modelo."""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from models import build_densenet_lstm, compile_model


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def dibujar_matriz(matriz, nombres_clases, titulo, salida):
    fig, ax = plt.subplots(figsize=(6, 5))
    imagen = ax.imshow(matriz, cmap="Blues")
    fig.colorbar(imagen, ax=ax)

    ax.set_xticks(np.arange(len(nombres_clases)))
    ax.set_yticks(np.arange(len(nombres_clases)))
    ax.set_xticklabels(nombres_clases)
    ax.set_yticklabels(nombres_clases)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Etiqueta real")
    ax.set_title(titulo)

    limite = matriz.max() / 2 if matriz.max() > 0 else 0
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            color = "white" if matriz[i, j] > limite else "black"
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=180)
    plt.close(fig)


def evaluar(modelo, x_test, y_test, nombres_clases):
    predicciones = modelo.predict(x_test, verbose=0)
    y_pred = predicciones.argmax(axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=np.arange(len(nombres_clases)),
        average="macro",
        zero_division=0,
    )

    matriz = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(nombres_clases)),
    )

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": matriz.astype(int),
    }


def entrenar_version(version, x_train, y_train, x_test, y_test, nombres_clases, args):
    modelo = build_densenet_lstm(
        input_shape=x_train.shape[1:],
        num_classes=len(nombres_clases),
        lstm_position=version,
        lstm_units=args.lstm_units,
    )
    modelo = compile_model(modelo, learning_rate=args.learning_rate)

    carpeta_version = args.output / version
    carpeta_version.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.CSVLogger(carpeta_version / "history.csv"),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=carpeta_version / "best.keras",
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
    ]

    if args.early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=args.patience,
                restore_best_weights=True,
            )
        )

    # Se hace aparte porque validation_split toma el final del arreglo.
    idx_train, idx_val = train_test_split(
        np.arange(len(y_train)),
        test_size=args.validation_split,
        random_state=args.seed,
        stratify=y_train,
    )

    historial = modelo.fit(
        x_train[idx_train],
        y_train[idx_train],
        validation_data=(x_train[idx_val], y_train[idx_val]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
        shuffle=True,
    )

    mejor_modelo = carpeta_version / "best.keras"
    if mejor_modelo.exists():
        modelo = tf.keras.models.load_model(mejor_modelo)

    metricas = evaluar(modelo, x_test, y_test, nombres_clases)

    resultado = {
        "variant": version,
        "parameters": int(modelo.count_params()),
        "epochs_ran": len(historial.history["loss"]),
        "final_train_accuracy": float(historial.history["accuracy"][-1]),
        "final_validation_accuracy": float(historial.history["val_accuracy"][-1]),
        "accuracy": metricas["accuracy"],
        "precision_macro": metricas["precision_macro"],
        "recall_macro": metricas["recall_macro"],
        "f1_macro": metricas["f1_macro"],
        "confusion_matrix": metricas["confusion_matrix"].tolist(),
    }

    (carpeta_version / "metrics.json").write_text(
        json.dumps(resultado, indent=2), encoding="utf-8"
    )

    modelo.save(carpeta_version / "final.keras")

    titulo = "DenseNet-LSTM con LSTM al final"
    if version == "start":
        titulo = "DenseNet-LSTM con LSTM al inicio"

    dibujar_matriz(
        metricas["confusion_matrix"],
        nombres_clases,
        titulo,
        args.figures / f"confusion_{version}.png",
    )

    return resultado


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/dataset.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--lstm-units", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--variants", nargs="+", choices=("end", "start"), default=("end", "start"))
    args = parser.parse_args()

    fijar_semilla(args.seed)

    datos = np.load(args.dataset, allow_pickle=True)
    x_train = datos["x_train"].astype(np.float32)
    y_train = datos["y_train"].astype(np.int64)
    x_test = datos["x_test"].astype(np.float32)
    y_test = datos["y_test"].astype(np.int64)
    nombres_clases = datos["class_names"]

    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    resultados = []
    for version in args.variants:
        resultado = entrenar_version(
            version,
            x_train,
            y_train,
            x_test,
            y_test,
            nombres_clases,
            args,
        )
        resultados.append(resultado)

    todo = {"dataset": str(args.dataset), "results": resultados}
    (args.output / "results.json").write_text(json.dumps(todo, indent=2), encoding="utf-8")
    print(json.dumps(todo, indent=2))


if __name__ == "__main__":
    main()
