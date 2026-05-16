"""Preprocesamiento de los datos CSI para el examen."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


CLASES = ("FA", "GU", "LD", "SD", "WA")
ETIQUETAS = {clase: i for i, clase in enumerate(CLASES)}

# Estos indices son los que quita el script original del repositorio.
SUBPORTADORAS_NULAS = (0, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37)

# Con estos sujetos sale la misma cantidad de muestras que la tabla del paper.
SUJETOS_PRUEBA = ("s1", "s2", "s3", "s4", "s5", "s9")


def orden_natural(ruta):
    texto = Path(ruta).name
    partes = re.split(r"(\d+)", texto)
    return [int(p) if p.isdigit() else p for p in partes]


def leer_muestra(archivo, pasos=850):
    filas = []

    with archivo.open("r", newline="") as f:
        lector = csv.reader(f)
        for fila in lector:
            if len(fila) == 0:
                continue

            # La primera columna es tiempo. Despues vienen pares imag/real.
            valores = [float(x) for x in fila[1:]]
            if len(valores) >= 128:
                filas.append(valores[:128])

    if len(filas) == 0:
        raise ValueError(f"Archivo vacio o raro: {archivo}")

    csi = np.array(filas, dtype=np.float32)
    imaginario = csi[:, 0::2]
    real = csi[:, 1::2]

    amplitud = np.sqrt(real**2 + imaginario**2)
    amplitud = np.delete(amplitud, SUBPORTADORAS_NULAS, axis=1)

    # Todas las muestras deben quedar del mismo largo.
    if amplitud.shape[0] > pasos:
        amplitud = amplitud[:pasos]
    elif amplitud.shape[0] < pasos:
        faltan = pasos - amplitud.shape[0]
        relleno = np.zeros((faltan, amplitud.shape[1]), dtype=np.float32)
        amplitud = np.concatenate([amplitud, relleno], axis=0)

    return np.nan_to_num(amplitud).astype(np.float32)


def cargar_todo(carpeta_actividades):
    x = []
    y = []
    sujetos = []

    for clase in CLASES:
        carpeta_clase = carpeta_actividades / clase
        for carpeta_sujeto in sorted(carpeta_clase.iterdir(), key=orden_natural):
            if not carpeta_sujeto.is_dir():
                continue

            archivos = sorted(carpeta_sujeto.iterdir(), key=orden_natural)
            for archivo in archivos:
                if archivo.is_file():
                    x.append(leer_muestra(archivo))
                    y.append(ETIQUETAS[clase])
                    sujetos.append(carpeta_sujeto.name)

    return np.stack(x), np.array(y, dtype=np.int64), np.array(sujetos)


def separar_por_sujeto(sujetos, sujetos_prueba=None):
    sujetos_unicos = sorted(set(sujetos.tolist()), key=orden_natural)
    prueba = sujetos_prueba or list(SUJETOS_PRUEBA)

    for sujeto in prueba:
        if sujeto not in sujetos_unicos:
            raise ValueError(f"No encontre el sujeto {sujeto}")

    mascara_prueba = np.isin(sujetos, prueba)
    mascara_entrenamiento = ~mascara_prueba
    return mascara_entrenamiento, mascara_prueba, prueba


def normalizar(x_train, x_test):
    # Se calcula solo con train para no usar informacion de prueba.
    media = x_train.mean(axis=(0, 1), keepdims=True)
    desviacion = x_train.std(axis=(0, 1), keepdims=True)
    desviacion = np.where(desviacion < 1e-6, 1.0, desviacion)

    x_train = (x_train - media) / desviacion
    x_test = (x_test - media) / desviacion
    return x_train, x_test, media, desviacion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("Embedded_WiFi_Sensing-main"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset.npz"))
    parser.add_argument("--test-subjects", nargs="*", default=None)
    args = parser.parse_args()

    carpeta_actividades = args.repo / "Datasets" / "Activity"
    x, y, sujetos = cargar_todo(carpeta_actividades)

    mascara_train, mascara_test, sujetos_test = separar_por_sujeto(
        sujetos, args.test_subjects
    )

    x_train_crudo = x[mascara_train]
    x_test_crudo = x[mascara_test]
    y_train = y[mascara_train]
    y_test = y[mascara_test]

    x_train, x_test, media, desviacion = normalizar(x_train_crudo, x_test_crudo)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x_train=x_train.astype(np.float32),
        y_train=y_train,
        x_test=x_test.astype(np.float32),
        y_test=y_test,
        subjects_train=sujetos[mascara_train],
        subjects_test=sujetos[mascara_test],
        mean=media.astype(np.float32),
        std=desviacion.astype(np.float32),
        class_names=np.array(CLASES),
        test_subjects=np.array(sujetos_test),
    )

    resumen = {
        "dataset": str(args.output),
        "input_shape": list(x_train.shape[1:]),
        "train_samples": int(x_train.shape[0]),
        "test_samples": int(x_test.shape[0]),
        "test_subjects": sujetos_test,
        "classes": list(CLASES),
        "train_distribution": {
            CLASES[i]: int((y_train == i).sum()) for i in range(len(CLASES))
        },
        "test_distribution": {
            CLASES[i]: int((y_test == i).sum()) for i in range(len(CLASES))
        },
    }

    archivo_resumen = args.output.with_suffix(".json")
    archivo_resumen.write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()
