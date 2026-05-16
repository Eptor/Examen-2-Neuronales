"""Genera el reporte final en LaTeX IEEE con tablas y graficas."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import matplotlib.pyplot as plt
import numpy as np


NOMBRES_VARIANTES = {
    "end": "DenseNet-LSTM final",
    "start": "DenseNet-LSTM inicio",
}

DESCRIPCIONES_CLASES = {
    "FA": "Caida (fall)",
    "GU": "Levantarse (get up)",
    "LD": "Acostarse (lie down)",
    "SD": "Sentarse (sit down)",
    "WA": "Caminar (walk)",
}


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def escapar_latex(texto):
    reemplazos = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(reemplazos.get(c, c) for c in str(texto))


def etiqueta_variante(variante):
    return NOMBRES_VARIANTES.get(variante, variante)


def leer_historial(ruta):
    if not ruta.exists():
        return None
    with ruta.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f1_por_clase(matriz):
    matriz = np.array(matriz, dtype=float)
    f1 = []
    for i in range(matriz.shape[0]):
        vp = matriz[i, i]
        fp = matriz[:, i].sum() - vp
        fn = matriz[i, :].sum() - vp
        precision = vp / (vp + fp) if (vp + fp) > 0 else 0
        recall = vp / (vp + fn) if (vp + fn) > 0 else 0
        valor = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1.append(valor)
    return f1


def matriz_desde_predicciones(y_real, y_pred, cantidad_clases):
    matriz = np.zeros((cantidad_clases, cantidad_clases), dtype=int)
    for real, pred in zip(y_real, y_pred):
        matriz[int(real), int(pred)] += 1
    return matriz


def metricas_desde_matriz(matriz):
    matriz = np.array(matriz, dtype=float)
    total = matriz.sum()
    accuracy = np.trace(matriz) / total if total > 0 else 0.0

    precisiones = []
    recalls = []
    f1s = []
    for i in range(matriz.shape[0]):
        vp = matriz[i, i]
        fp = matriz[:, i].sum() - vp
        fn = matriz[i, :].sum() - vp
        precision = vp / (vp + fp) if (vp + fp) > 0 else 0.0
        recall = vp / (vp + fn) if (vp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisiones.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(np.mean(precisiones)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
    }


def evaluar_modelo_guardado(carpeta_version, dataset_path, variant):
    modelo_path = carpeta_version / "best.keras"
    if not modelo_path.exists():
        return None

    import tensorflow as tf

    datos = np.load(dataset_path, allow_pickle=True)
    x_test = datos["x_test"].astype(np.float32)
    y_test = datos["y_test"].astype(np.int64)
    nombres_clases = datos["class_names"]

    modelo = tf.keras.models.load_model(modelo_path, compile=False)
    predicciones = modelo.predict(x_test, verbose=0).argmax(axis=1)
    matriz = matriz_desde_predicciones(y_test, predicciones, len(nombres_clases))
    metricas = metricas_desde_matriz(matriz)

    historial = leer_historial(carpeta_version / "history.csv") or []
    resultado = {
        "variant": variant,
        "parameters": int(modelo.count_params()),
        "epochs_ran": len(historial),
        "accuracy": metricas["accuracy"],
        "precision_macro": metricas["precision_macro"],
        "recall_macro": metricas["recall_macro"],
        "f1_macro": metricas["f1_macro"],
        "confusion_matrix": matriz.tolist(),
    }

    if historial:
        resultado["final_train_accuracy"] = float(historial[-1]["accuracy"])
        resultado["final_validation_accuracy"] = float(historial[-1]["val_accuracy"])

    (carpeta_version / "metrics.json").write_text(
        json.dumps(resultado, indent=2), encoding="utf-8"
    )
    return resultado


def cargar_resultados(ruta_results, dataset_path):
    if ruta_results.exists():
        return leer_json(ruta_results)["results"]

    resultados = []
    carpeta_runs = ruta_results.parent
    for variant in ("end", "start"):
        carpeta_version = carpeta_runs / variant
        metrics_path = carpeta_version / "metrics.json"
        if metrics_path.exists():
            resultados.append(leer_json(metrics_path))
            continue

        resultado = evaluar_modelo_guardado(carpeta_version, dataset_path, variant)
        if resultado:
            resultados.append(resultado)

    if not resultados:
        raise FileNotFoundError(
            "No se encontro results.json, metrics.json ni modelos best.keras para generar resultados."
        )

    ruta_results.write_text(
        json.dumps({"dataset": str(dataset_path), "results": resultados}, indent=2),
        encoding="utf-8",
    )
    return resultados


def guardar_matriz(matriz, clases, titulo, salida):
    matriz = np.array(matriz, dtype=int)
    fig, ax = plt.subplots(figsize=(6, 5))
    imagen = ax.imshow(matriz, cmap="Blues")
    fig.colorbar(imagen, ax=ax)

    ax.set_xticks(np.arange(len(clases)))
    ax.set_yticks(np.arange(len(clases)))
    ax.set_xticklabels(clases)
    ax.set_yticklabels(clases)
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


def grafica_distribucion(dataset, salida):
    clases = dataset["classes"]
    train = [dataset["train_distribution"][c] for c in clases]
    test = [dataset["test_distribution"][c] for c in clases]
    x = np.arange(len(clases))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, train, width=0.36, label="Train")
    ax.bar(x + 0.18, test, width=0.36, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(clases)
    ax.set_ylabel("Muestras")
    ax.set_title("Distribucion de muestras por clase")
    ax.legend()
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=180)
    plt.close(fig)


def grafica_metricas(resultados, salida):
    metricas = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    nombres = ["Accuracy", "Precision", "Recall", "F1"]
    etiquetas = [etiqueta_variante(r["variant"]) for r in resultados]
    valores = np.array([[r[m] for m in metricas] for r in resultados])
    x = np.arange(len(metricas))
    ancho = 0.7 / max(len(resultados), 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, etiqueta in enumerate(etiquetas):
        offset = (i - (len(resultados) - 1) / 2) * ancho
        ax.bar(x + offset, valores[i], width=ancho, label=etiqueta)

    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(nombres)
    ax.set_ylabel("Valor")
    ax.set_title("Comparacion de metricas globales")
    ax.legend()
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=180)
    plt.close(fig)


def grafica_entrenamiento(carpeta_runs, resultados, salida):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    hay_datos = False

    for r in resultados:
        version = r["variant"]
        historial = leer_historial(carpeta_runs / version / "history.csv")
        if not historial:
            continue

        nombre = etiqueta_variante(version)
        epocas = [int(fila["epoch"]) + 1 for fila in historial]
        acc = [float(fila["accuracy"]) for fila in historial]
        val_acc = [float(fila["val_accuracy"]) for fila in historial]
        loss = [float(fila["loss"]) for fila in historial]
        val_loss = [float(fila["val_loss"]) for fila in historial]

        axes[0].plot(epocas, acc, label=f"{nombre} train")
        axes[0].plot(epocas, val_acc, linestyle="--", label=f"{nombre} val")
        axes[1].plot(epocas, loss, label=f"{nombre} train")
        axes[1].plot(epocas, val_loss, linestyle="--", label=f"{nombre} val")
        hay_datos = True

    if not hay_datos:
        plt.close(fig)
        return False

    axes[0].set_title("Accuracy durante entrenamiento")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Loss durante entrenamiento")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=180)
    plt.close(fig)
    return True


def tabla_f1_latex(resultados, clases):
    columnas = "l" + "c" * len(resultados)
    lineas = [
        r"\begin{table}[htbp]",
        r"\caption{Comparativa de F1-Score por Arquitectura}",
        r"\begin{center}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{columnas}}}",
        r"\toprule",
        r"\textbf{Clase} & "
        + " & ".join(rf"\textbf{{{escapar_latex(etiqueta_variante(r['variant']))}}}" for r in resultados)
        + r" \\",
        r"\midrule",
    ]

    f1s = [f1_por_clase(r["confusion_matrix"]) for r in resultados]
    for i, clase in enumerate(clases):
        valores = [f"{f1[i]:.3f}" for f1 in f1s]
        lineas.append(escapar_latex(clase) + " & " + " & ".join(valores) + r" \\")

    exactitudes = [f"{r['accuracy']:.3f}" for r in resultados]
    lineas.extend(
        [
            r"\midrule",
            r"\textbf{Exactitud Global} & "
            + " & ".join(rf"\textbf{{{valor}}}" for valor in exactitudes)
            + r" \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\label{tab:f1_scores}",
            r"\end{center}",
            r"\end{table}",
        ]
    )
    return "\n".join(lineas)


def tabla_metricas_latex(resultados):
    lineas = [
        r"\begin{table}[htbp]",
        r"\caption{Metricas Globales de Evaluacion}",
        r"\begin{center}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccr}",
        r"\toprule",
        r"\textbf{Modelo} & \textbf{Train Acc.} & \textbf{Val Acc.} & \textbf{Test Acc.} & \textbf{Prec.} & \textbf{Recall} & \textbf{F1} & \textbf{Param.} \\",
        r"\midrule",
    ]

    for r in resultados:
        train_acc = r.get("final_train_accuracy")
        val_acc = r.get("final_validation_accuracy")
        train_acc = f"{train_acc:.3f}" if train_acc is not None else "--"
        val_acc = f"{val_acc:.3f}" if val_acc is not None else "--"
        lineas.append(
            f"{escapar_latex(etiqueta_variante(r['variant']))} & "
            f"{train_acc} & {val_acc} & {r['accuracy']:.3f} & {r['precision_macro']:.3f} & "
            f"{r['recall_macro']:.3f} & {r['f1_macro']:.3f} & "
            f"{int(r.get('parameters', 0)):,}".replace(",", r"\,")
            + r" \\"
        )

    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\label{tab:metricas_globales}",
            r"\end{center}",
            r"\end{table}",
        ]
    )
    return "\n".join(lineas)


def tabla_clases_latex(clases):
    lineas = [
        r"\begin{table}[htbp]",
        r"\caption{Descripcion de Clases del Dataset}",
        r"\begin{center}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"\textbf{Clave} & \textbf{Actividad} \\",
        r"\midrule",
    ]

    for clase in clases:
        descripcion = DESCRIPCIONES_CLASES.get(clase, "Actividad del dataset")
        lineas.append(f"{escapar_latex(clase)} & {escapar_latex(descripcion)} " + r"\\")

    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:clases}",
            r"\end{center}",
            r"\end{table}",
        ]
    )
    return "\n".join(lineas)


def tabla_arquitectura_latex(resultados, forma):
    parametros = {r["variant"]: int(r.get("parameters", 0)) for r in resultados}
    parametros_end = parametros.get("end", 0)
    parametros_start = parametros.get("start", 0)

    lineas = [
        r"\begin{table}[htbp]",
        r"\caption{Resumen de Arquitecturas Evaluadas}",
        r"\begin{center}",
        r"\begin{tabular}{p{0.28\linewidth}p{0.62\linewidth}}",
        r"\toprule",
        r"\textbf{Elemento} & \textbf{Configuracion} \\",
        r"\midrule",
        rf"Entrada & ${forma[0]}\times{forma[1]}$ \\",
        r"Convolucion inicial & Conv1D, 11 filtros, kernel 7, stride 2 \\",
        r"Bloques densos & 3-6-12-8 capas, growth rate 11 \\",
        r"Transiciones & Conv1D $1\times1$ y AveragePooling1D \\",
        r"Clasificador & GlobalAveragePooling1D y Softmax \\",
    ]

    if parametros_end:
        lineas.append(
            "LSTM final & 32 unidades despues de DenseNet, "
            + f"{parametros_end:,}".replace(",", r"\,")
            + r" parametros \\"
        )
    if parametros_start:
        lineas.append(
            "LSTM inicio & 32 unidades antes de DenseNet, "
            + f"{parametros_start:,}".replace(",", r"\,")
            + r" parametros \\"
        )

    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\label{tab:arquitecturas}",
            r"\end{center}",
            r"\end{table}",
        ]
    )
    return "\n".join(lineas)


def tabla_matriz_latex(matriz, clases, etiqueta):
    columnas = "l" + "c" * len(clases)
    lineas = [
        r"\begin{table}[htbp]",
        rf"\caption{{Matriz de confusion del modelo {escapar_latex(etiqueta)}}}",
        r"\begin{center}",
        rf"\begin{{tabular}}{{{columnas}}}",
        r"\toprule",
        r"\textbf{Real / Pred.} & "
        + " & ".join(rf"\textbf{{{escapar_latex(c)}}}" for c in clases)
        + r" \\",
        r"\midrule",
    ]

    for clase, fila in zip(clases, matriz):
        lineas.append(escapar_latex(clase) + " & " + " & ".join(str(int(x)) for x in fila) + r" \\")

    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\label{{tab:matriz_{escapar_latex(etiqueta).replace(' ', '_').lower()}}}",
            r"\end{center}",
            r"\end{table}",
        ]
    )
    return "\n".join(lineas)


def mejor_resultado(resultados):
    return max(resultados, key=lambda r: r["accuracy"])


def resumen_resultados(resultados):
    partes = []
    for r in resultados:
        partes.append(
            f"{etiqueta_variante(r['variant'])} alcanzo accuracy={r['accuracy']:.3f}, "
            f"precision macro={r['precision_macro']:.3f}, recall macro={r['recall_macro']:.3f} "
            f"y F1 macro={r['f1_macro']:.3f}"
        )
    return ". ".join(partes) + "."


def brecha_accuracy(resultados):
    if len(resultados) < 2:
        return None
    ordenados = sorted(resultados, key=lambda r: r["accuracy"], reverse=True)
    return (ordenados[0], ordenados[1], ordenados[0]["accuracy"] - ordenados[1]["accuracy"])


def clase_mejor_f1(resultado, clases):
    f1s = f1_por_clase(resultado["confusion_matrix"])
    indice = int(np.argmax(f1s))
    return clases[indice], f1s[indice]


def confusiones_principales(resultado, clases, limite=2):
    matriz = np.array(resultado["confusion_matrix"], dtype=int)
    pares = []
    for i, real in enumerate(clases):
        for j, pred in enumerate(clases):
            if i != j and matriz[i, j] > 0:
                pares.append((int(matriz[i, j]), real, pred))
    pares.sort(reverse=True)
    return pares[:limite]


def texto_discusion(resultados, clases):
    mejor = mejor_resultado(resultados)
    mejor_clase, mejor_f1 = clase_mejor_f1(mejor, clases)
    brecha = brecha_accuracy(resultados)
    confusiones = confusiones_principales(mejor, clases)

    lineas = []
    if brecha:
        ganador, segundo, diferencia = brecha
        lineas.append(
            f"Al comparar las variantes, {etiqueta_variante(ganador['variant'])} supero a "
            f"{etiqueta_variante(segundo['variant'])} por {diferencia * 100:.2f} puntos "
            "porcentuales de exactitud. Esta diferencia indica que, para este conjunto, "
            "extraer caracteristicas convolucionales antes de la LSTM produjo una representacion "
            "temporal mas util que procesar la secuencia cruda al inicio."
        )
    else:
        lineas.append(
            f"El modelo evaluado obtuvo {mejor['accuracy']:.1%} de exactitud global. "
            "Aunque este resultado permite validar la implementacion, tambien muestra que el "
            "problema sigue siendo dificil con la configuracion actual."
        )

    lineas.append(
        f"La clase con mejor F1 en el modelo principal fue {mejor_clase} "
        f"(F1={mejor_f1:.3f}). Este comportamiento sugiere que dicha actividad presenta "
        "patrones CSI mas distinguibles que las actividades con movimientos posturales "
        "parecidos."
    )

    if confusiones:
        detalle = ", ".join(
            f"{conteo} muestras de {real} clasificadas como {pred}"
            for conteo, real, pred in confusiones
        )
        lineas.append(
            f"Las confusiones mas frecuentes del mejor modelo fueron: {detalle}. "
            "Estas equivocaciones son consistentes con actividades que comparten cambios "
            "corporales de corta duracion o transiciones de postura similares."
        )

    if "final_train_accuracy" in mejor and "final_validation_accuracy" in mejor:
        lineas.append(
            f"Tambien se observa una brecha de generalizacion: el mejor modelo termino con "
            f"{mejor['final_train_accuracy']:.1%} de accuracy en entrenamiento y "
            f"{mejor['final_validation_accuracy']:.1%} en validacion, pero solo alcanzo "
            f"{mejor['accuracy']:.1%} en prueba. Esta diferencia apunta a sobreajuste o a "
            "un cambio de distribucion entre los sujetos usados para entrenamiento y los "
            "sujetos reservados para prueba."
        )

    return "\n\n".join(escapar_latex(linea) for linea in lineas)


def texto_conclusion(resultados, clases):
    mejor = mejor_resultado(resultados)
    mejor_clase, mejor_f1 = clase_mejor_f1(mejor, clases)
    brecha = brecha_accuracy(resultados)

    if brecha:
        ganador, segundo, diferencia = brecha
        comparacion = (
            f"Frente a {etiqueta_variante(segundo['variant'])}, la variante ganadora obtuvo "
            f"una ventaja de {diferencia * 100:.2f} puntos porcentuales."
        )
    else:
        comparacion = "La evaluacion confirma que la tuberia completa de preprocesamiento, entrenamiento y analisis funciona de extremo a extremo."

    return escapar_latex(
        "Se implementaron y evaluaron arquitecturas DenseNet-LSTM para reconocimiento de "
        "actividades humanas con CSI Wi-Fi. La mejor variante registrada fue "
        f"{etiqueta_variante(mejor['variant'])}, con {mejor['accuracy']:.1%} de exactitud "
        f"global y F1 macro de {mejor['f1_macro']:.3f}. {comparacion} La clase mas solida "
        f"fue {mejor_clase} (F1={mejor_f1:.3f}), mientras que las matrices de confusion "
        "muestran que las actividades posturales siguen siendo las mas dificiles de separar. "
        "Como trabajo futuro se recomienda usar regularizacion adicional, validacion por "
        "sujeto, balanceo o aumento temporal de datos y busqueda sistematica de "
        "hiperparametros."
    )


def construir_latex(dataset, resultados, hay_curvas):
    clases = dataset["classes"]
    mejor = mejor_resultado(resultados)
    epocas = max(int(r.get("epochs_ran", 0)) for r in resultados)
    sujetos = ", ".join(dataset["test_subjects"])
    forma = dataset["input_shape"]

    lineas = [
        r"\documentclass[conference]{IEEEtran}",
        r"\IEEEoverridecommandlockouts",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{cite}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{algorithmic}",
        r"\usepackage{graphicx}",
        r"\usepackage{textcomp}",
        r"\usepackage{xcolor}",
        r"\usepackage{booktabs}",
        r"\usepackage{multirow}",
        r"\usepackage{placeins}",
        r"\usepackage{url}",
        "",
        r"\renewcommand{\refname}{Referencias}",
        r"\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em",
        r"    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}",
        "",
        r"\begin{document}",
        "",
        r"\title{Comparativa de Arquitecturas DenseNet-LSTM para Reconocimiento de Actividades Humanas con CSI Wi-Fi\\",
        r"{\footnotesize Examen Final - Redes Neuronales}",
        r"}",
        "",
        r"\author{\IEEEauthorblockN{Hector Espinoza, Jessica Arvizu}",
        r"\IEEEauthorblockA{\textit{Facultad de Ingenieria} \\",
        r"\textit{Universidad Autonoma de Baja California (UABC)}\\",
        r"Mexicali, Mexico}",
        r"}",
        "",
        r"\maketitle",
        "",
        r"\begin{abstract}",
        "Este reporte documenta el diseno, implementacion y evaluacion de arquitecturas "
        "DenseNet-LSTM orientadas al reconocimiento de actividades humanas usando informacion "
        "CSI Wi-Fi. Se compara la arquitectura base, que coloca la capa LSTM despues de los "
        "bloques densos, contra una variante experimental que ubica la LSTM al inicio del "
        "modelo cuando dicha variante esta disponible. En la ejecucion registrada, "
        f"{escapar_latex(etiqueta_variante(mejor['variant']))} obtuvo la mejor exactitud global "
        f"({mejor['accuracy']:.1%}). {escapar_latex(resumen_resultados(resultados))}",
        r"\end{abstract}",
        "",
        r"\begin{IEEEkeywords}",
        "DenseNet, LSTM, CSI Wi-Fi, Reconocimiento de Actividades Humanas, TensorFlow, Deep Learning.",
        r"\end{IEEEkeywords}",
        "",
        r"\section{Introduccion}",
        "El reconocimiento de actividades humanas mediante CSI Wi-Fi aprovecha las variaciones "
        "del canal inalambrico causadas por el movimiento corporal. A diferencia de imagenes o "
        "video, este enfoque trabaja con series de tiempo multicanal obtenidas a partir de "
        "subportadoras Wi-Fi, por lo que puede analizar actividad sin depender de camaras.",
        "",
        "El objetivo de este trabajo es implementar una arquitectura DenseNet-LSTM inspirada en "
        "el articulo base de Wi-Fi sensing y evaluar su desempeno en cinco clases de actividad: "
        f"{escapar_latex(', '.join(clases))}. La comparacion se realiza mediante exactitud, "
        "precision macro, recall macro, F1 macro y matrices de confusion; cuando se cuenta "
        "con el historial de entrenamiento, tambien se incluyen curvas de accuracy y loss.",
        "",
        r"\section{Fundamento Teorico y Arquitecturas}",
        "",
        r"\subsection{CSI Wi-Fi y Series Temporales}",
        "La informacion de estado del canal (CSI) describe como se propaga la senal entre "
        "transmisor y receptor. En el conjunto utilizado, cada muestra se representa como una "
        "serie temporal de amplitudes por subportadora, de modo que los cambios producidos por "
        "una actividad fisica quedan codificados como patrones temporales.",
        "",
        r"\subsection{Bloques DenseNet}",
        "DenseNet reutiliza caracteristicas mediante conexiones densas: cada capa recibe como "
        "entrada la concatenacion de las salidas anteriores del mismo bloque. Esto favorece el "
        "flujo del gradiente y reduce la perdida de informacion entre capas. En esta practica "
        "se usaron convoluciones 1D, adecuadas para senales temporales CSI.",
        "",
        r"\subsection{Arquitecturas Evaluadas}",
        "La arquitectura base inicia con una convolucion 1D y una capa de max pooling, seguida "
        "por cuatro bloques densos con configuracion 3-6-12-8 y capas de transicion con "
        "average pooling. En la variante principal, la LSTM de 32 unidades se coloca despues "
        "de los bloques densos, antes del promedio global y la capa Softmax. La variante "
        "experimental conserva la misma parte convolucional, pero procesa la secuencia con la "
        "LSTM desde el inicio.",
        "",
        tabla_arquitectura_latex(resultados, forma),
        "",
        r"\section{Materiales y Metodos}",
        "",
        r"\subsection{Conjunto de Datos}",
        "Se utilizo el repositorio Embedded WiFi Sensing para clasificacion de actividades. "
        "Cada archivo CSV contiene una marca de tiempo y pares imaginario/real asociados a "
        "subportadoras Wi-Fi. Durante el preprocesamiento se calculo la amplitud mediante "
        r"$\sqrt{Re^2 + Im^2}$, se eliminaron subportadoras nulas y cada muestra quedo con "
        f"forma ${forma[0]}\\times{forma[1]}$.",
        "",
        f"El conjunto final contiene {dataset['train_samples']} muestras de entrenamiento y "
        f"{dataset['test_samples']} de prueba. Los sujetos usados para prueba fueron: "
        f"{escapar_latex(sujetos)}.",
        "",
        tabla_clases_latex(clases),
        "",
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\includegraphics[width=\linewidth]{figures/dataset_distribution.png}",
        r"\caption{Distribucion de muestras por clase en entrenamiento y prueba.}",
        r"\label{fig:distribucion}",
        r"\end{figure}",
        "",
        r"\subsection{Implementacion y Entrenamiento}",
        "La implementacion se realizo con TensorFlow y la API funcional de Keras. Los modelos "
        "se entrenaron con el optimizador Adam, funcion de perdida sparse categorical "
        "cross-entropy, batch size de 32 y tasa de aprendizaje de 0.0001. Para validacion se "
        "separo una fraccion estratificada del conjunto de entrenamiento.",
        "",
        r"\section{Resultados}",
        "",
        r"\subsection{Metricas Generales de Clasificacion}",
        f"El entrenamiento registrado contiene {epocas} epocas para las variantes disponibles. "
        f"El mejor desempeno global correspondio a {escapar_latex(etiqueta_variante(mejor['variant']))} "
        f"con una exactitud de {mejor['accuracy']:.1%}. La Tabla \\ref{{tab:metricas_globales}} "
        "resume las metricas principales y separa el desempeno de entrenamiento, validacion y prueba.",
        "",
        tabla_metricas_latex(resultados),
        "",
        tabla_f1_latex(resultados, clases),
        "",
        "La diferencia entre accuracy, precision macro, recall macro y F1 macro es relevante "
        "porque el problema no solo exige acertar la etiqueta global, sino tambien mantener "
        "un desempeno equilibrado entre clases. Por ello, el F1 por clase permite identificar "
        "actividades que el accuracy global puede ocultar.",
        "",
        r"\subsection{Analisis Grafico}",
        "",
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\includegraphics[width=\linewidth]{figures/metrics_comparison.png}",
        r"\caption{Comparativa de metricas globales entre arquitecturas.}",
        r"\label{fig:metricas}",
        r"\end{figure}",
        "",
    ]

    if hay_curvas:
        lineas.extend(
            [
                r"\begin{figure}[!htbp]",
                r"\centering",
                r"\includegraphics[width=\linewidth]{figures/training_curves.png}",
                r"\caption{Curvas de accuracy y loss durante entrenamiento y validacion.}",
                r"\label{fig:curvas}",
                r"\end{figure}",
                "",
            ]
        )

    for r in resultados:
        variante = r["variant"]
        etiqueta = etiqueta_variante(variante)
        lineas.extend(
            [
                r"\begin{figure}[!htbp]",
                r"\centering",
                rf"\includegraphics[width=\linewidth]{{figures/confusion_{variante}.png}}",
                rf"\caption{{Matriz de confusion del modelo {escapar_latex(etiqueta)}.}}",
                rf"\label{{fig:matriz_{variante}}}",
                r"\end{figure}",
                "",
                tabla_matriz_latex(r["confusion_matrix"], clases, etiqueta),
                "",
            ]
        )

    lineas.extend(
        [
            r"\FloatBarrier",
            "",
            r"\section{Discusion}",
            texto_discusion(resultados, clases),
            "",
            r"\section{Conclusion}",
            texto_conclusion(resultados, clases),
            "",
            r"\begin{thebibliography}{00}",
            r"\bibitem{b1} J. A. Armenta-Garcia, F. F. Gonzalez-Navarro, J. Caro-Gutierrez, and C. I. Garcia-Reyes, ``Tools and Methods for Achieving Wi-Fi Sensing in Embedded Devices,'' \textit{Sensors}, vol. 25, no. 19, 6220, 2025.",
            r"\bibitem{b2} G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, ``Densely Connected Convolutional Networks,'' in \textit{Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition}, 2017, pp. 4700--4708.",
            r"\bibitem{b3} S. Hochreiter and J. Schmidhuber, ``Long short-term memory,'' \textit{Neural Computation}, vol. 9, no. 8, pp. 1735--1780, 1997.",
            r"\end{thebibliography}",
            "",
            r"\end{document}",
        ]
    )

    return "\n".join(lineas) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-summary", type=Path, default=Path("artifacts/dataset.json"))
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/dataset.npz"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/runs/results.json"))
    parser.add_argument("--output", type=Path, default=Path("report/reporte.tex"))
    args = parser.parse_args()

    dataset = leer_json(args.dataset_summary)
    resultados = cargar_resultados(args.results, args.dataset)
    clases = dataset["classes"]
    carpeta_figuras = args.output.parent / "figures"
    carpeta_runs = args.results.parent

    grafica_distribucion(dataset, carpeta_figuras / "dataset_distribution.png")
    grafica_metricas(resultados, carpeta_figuras / "metrics_comparison.png")
    hay_curvas = grafica_entrenamiento(
        carpeta_runs, resultados, carpeta_figuras / "training_curves.png"
    )

    for r in resultados:
        guardar_matriz(
            r["confusion_matrix"],
            clases,
            f"Matriz de confusion: {etiqueta_variante(r['variant'])}",
            carpeta_figuras / f"confusion_{r['variant']}.png",
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(construir_latex(dataset, resultados, hay_curvas), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
