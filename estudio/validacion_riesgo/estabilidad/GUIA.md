# Braille Scan · Alerta basada en la estabilidad de la lectura

## Uso local

El modelo de alerta es resultado/modelo_48.json. Requiere el detector y el clasificador del OCR Combinado ajustado E6 con semilla 42, publicados en [Braille Scan 1.9.1-repro.2](https://doi.org/10.5281/zenodo.25315242). REPO representa la carpeta descomprimida que contiene estudio. Los programas se ejecutan desde la carpeta del paquete con Python 3.12, sin la opción -O. Se han probado en CPU con scikit-learn 1.6.1, NumPy 2.5.5, pandas 3.0.1, SciPy 1.18.1 y threadpoolctl 3.8.0. Para procesar imágenes se usaron además Pillow 13.0.0, OpenCV 5.1.0, ONNX Runtime 1.32.0 y PyTorch 2.9.1 para CPU.

Para estimar el riesgo de una foto nueva con orientación correcta, sin guardar ni transmitir la foto, se puede ejecutar en ese entorno:

```text
python alerta_foto.py REPO FOTO
```

El resultado estima la probabilidad de que el CER de una página con braille supere el 5 % con ese reconocedor. No se ha validado en negativos ni como alarma del motor Android. Si no se detectan celdas, el programa se abstiene. La prueba de usabilidad del script se realizó con una imagen de ajuste. En páginas nuevas se desconoce la precisión de la probabilidad. Todas las vistas podrían coincidir en un error sistemático. El coste de inferencia es mayor por las escalas adicionales.

## Reproducción con las 48 páginas

La carpeta ajuste solo contiene las señales para las 48 páginas, las predicciones anteriores fuera de grupo y las medidas visuales nuevas. El directorio historico se puede mantener aparte durante la ejecución. La orden siguiente vuelve a crear las tablas, las decisiones y los parámetros sin abrir archivos de las 50 páginas.

```text
python evaluar.py ajuste nueva_salida
```

El archivo plan.json contiene las especificaciones del reanálisis. Las columnas de referencia se usan únicamente para identificar el evento y medir el rendimiento. Los identificadores se emplean para separar documentos y unir registros. La regla de riesgo usa una sola entrada, inestabilidad. Las demás señales solo intervienen en las comparaciones de candidatos. La discrepancia visual directa ordena páginas sin proporcionar una probabilidad de error calibrada.

Opcionalmente, para repetir la extracción desde los originales, ANGELINA indica la raíz local con books y handwritten. El extractor comprueba la huella del inventario y solo abre las 48 imágenes identificadas en el archivo de ajuste. Conserva únicamente mediciones numéricas. La extracción usa el modelo ONNX en CPU, con supresión de solapamientos y funciones del cuaderno 10. Las referencias y el evento de error conservan los valores de la corrida original.

```text
python extraer.py REPO ANGELINA ajuste/ajuste_48.csv visuales_nuevas.csv
```

Para reconstruir la comparación histórica desde las probabilidades archivadas, sin volver a procesar imágenes, se puede usar la siguiente orden. La carpeta historico cuenta con las salidas agrupadas de prueba. El programa compara los identificadores y verifica la huella de los parámetros fijados.

```text
python comparar.py historico/prueba_50.csv historico/prueba_predicha.csv historico/aplicacion_50.csv resultado/modelo_48.json ajuste/ajuste_48.csv historico
```

Para una auditoría de la inferencia, prueba_fija.py reproduce solo la aplicación final a las 50 imágenes del directorio uploaded con la lista y los parámetros verificados por SHA-256. No incluye ajuste de coeficientes. Exige una ruta de salida que aún no exista.

```text
python prueba_fija.py REPO ANGELINA historico/prueba_50.csv resultado/modelo_48.json verificacion_50.csv
```

Los resultados nuevos se generaron localmente después de repro.2. Fuente de las señales derivadas de [Angelina Braille Images Dataset v1.1](https://github.com/IlyaOvodov/AngelinaDataset) de Ilya G. Ovodov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se reagruparon las particiones, se seudonimizaron los identificadores y se calcularon señales visuales y de concordancia. No se incluyen fotos, textos originales ni anotaciones por celda.
