# Ejecucion en Google Colab usando ZIP

Esta guia asume que vas a subir a Google Drive un archivo `.zip` con todo el
proyecto.

## 1. Crear el ZIP

Comprime la carpeta completa del proyecto, por ejemplo:

```text
examen_final.zip
```

Dentro del ZIP debe quedar esta estructura:

```text
examen_final/
  Embedded_WiFi_Sensing-main/
    Datasets/
      Activity/
  src/
  examen.md
  sensors-25-06220.pdf
  requirements.txt
```

Es importante que `Embedded_WiFi_Sensing-main/Datasets/Activity/` incluya los CSV
crudos del repositorio. Los archivos `x_trn.npy` y `y_trn.npy` pueden ser punteros
de Git LFS, por eso el pipeline genera el dataset desde los CSV.

## 2. Subir a Drive

Sube `examen_final.zip` a tu Google Drive, por ejemplo en:

```text
MyDrive/examen_final.zip
```

## 3. Activar GPU en Colab

En Colab selecciona:

```text
Runtime > Change runtime type > T4 GPU
```

## 4. Montar Drive y descomprimir

Ejecuta en una celda de Colab:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Luego descomprime el proyecto:

```bash
cd /content
unzip -q "/content/drive/MyDrive/examen_final.zip" -d /content
cd /content/examen_final
```

Si tu ZIP tiene otro nombre o esta dentro de una carpeta distinta en Drive,
ajusta la ruta del comando `unzip`.

## 5. Instalar dependencias

```bash
pip install -q -r requirements.txt
```

Si Colab ya trae TensorFlow instalado, tambien puedes usar:

```bash
pip install -q numpy pandas matplotlib scikit-learn
```

## 6. Generar el dataset preprocesado

```bash
python src/preprocess.py
```

La salida esperada debe indicar:

```text
train_samples: 1198
test_samples: 449
input_shape: [850, 52]
```

## 7. Entrenar con 300 epocas

No cambies las epocas para los resultados finales.

```bash
python src/train_evaluate.py \
  --epochs 300 \
  --batch-size 32 \
  --learning-rate 0.0001 \
  --variants end start \
  --output artifacts/runs \
  --figures report/figures
```

Este comando entrena:

- `end`: DenseNet-LSTM como en el paper, con LSTM despues de los bloques densos.
- `start`: variante experimental, con LSTM al inicio del modelo.

## 8. Generar el reporte

```bash
python src/write_report.py
```

El reporte queda en:

```text
report/reporte.md
```

Las matrices de confusion quedan en:

```text
report/figures/confusion_end.png
report/figures/confusion_start.png
```

## 9. Guardar resultados en Drive

Al final, copia los resultados a Drive:

```bash
cp -r report "/content/drive/MyDrive/reporte_examen_final"
cp -r artifacts/runs "/content/drive/MyDrive/reporte_examen_final/runs"
```

Asi podras descargar desde Drive el reporte, las figuras y los archivos JSON con
las metricas.
