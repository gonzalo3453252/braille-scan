# Trazabilidad de Braille Scan

Conjunto preparado el 12 de diciembre de 2026 y actualizado el 16 de diciembre. Este suplemento amplía los resultados del [software v1.9.1-repro.1](https://doi.org/10.5281/zenodo.25068120). Los archivos de esta carpeta son posteriores a ese depósito. Se conservan resultados numéricos e identificadores, sin imágenes, transcripciones ni rutas locales.

## Evolución del CER en las mismas 50 fotografías

Ejecutar desde esta carpeta con Python 3.12, sin dependencias adicionales.

    python etapas_general.py
    python calibracion/verificar_ajuste.py

El primer programa compara las salidas de las versiones sucesivas por SHA-256 y contrasta las columnas finales con los registros del emulador. En [el resumen](etapas_general_resumen.csv), los cambios se calculan como la etapa posterior menos la anterior. La comparación incluye las mismas 13 013 celdas. Se estiman intervalos percentiles con 10 000 remuestreos de fotografías emparejadas y semilla 42. Las reglas se seleccionaron en estas páginas. La comparación es retrospectiva y cada versión puede incluir varios cambios.

| Etapa | Ediciones | CER micro (%) |
|---|---:|---:|
| Combinado ajustado, semilla 42 | 2690 | 20,67 |
| Relectura | 1235 | 9,49 |
| Combinación de vistas | 1027 | 7,89 |
| Geometría y orden | 996 | 7,65 |
| Recuperación de omisiones | 985 | 7,57 |
| Recuperación regional | 985 | 7,57 |
| Revisión de celdas | 968 | 7,44 |
| Recuperación por franjas | 966 | 7,42 |
| Android 1.9 en modo General | 969 | 7,45 |

La diferencia se calcula antes de redondear. El descenso es 100 × (2690 − 969) / 13 013 = 13,22524 puntos porcentuales, que se redondea a 13,23. El CER bajó en 41 páginas, se mantuvo en cuatro y subió en cinco. Las variantes individuales de las tres semillas corresponden al prototipo de escritorio.

El segundo programa recalcula los resultados de ajuste con la regla archivada sobre 35 fotos y sobre las 28 que no figuraban en la lista anterior de mosaicos. Verifica además las 60 reglas preliminares por separado. El archivo cruces.csv resume las coincidencias de huellas de las cinco listas. Las listas se solapan. Los conteos conservados permiten comprobar las métricas sin reconstruir las detecciones originales.

## Cómo comprobar los resultados

El [informe de fuentes y permisos](Fuentes_y_permisos.md) enlaza los registros originales y las licencias verificadas. El [historial](historial_fuentes.csv) identifica las revisiones de Angelina y DSBI consultadas.

Para reconstruir las Figuras 1 y 5 de la revisión del 12 de diciembre, ejecutar `python figuras_fuentes.py salida` desde esta carpeta con Python y Pillow. La entrada procede de `../reproduccion/datos/figura_7.json` y `../reproduccion/datos/V9_por_pagina.csv`. El programa usa la fuente Atkinson incluida en la aplicación y trabaja con secuencias y conteos. No requiere archivos fotográficos.

Para regenerar las Tablas 10 y 11 desde esta carpeta basta con Python 3.12. Sustituir la ruta del ejemplo por el índice de la carpeta prueba de las [capturas de Zenodo](https://doi.org/10.5281/zenodo.25067034).

    python tablas_android.py "RUTA/datos/prueba/referencias.jsonl"

El programa lee los conteos de `../resultados/cer_android_1.9_por_imagen.csv` incluidos en el software archivado. También acepta `--resultados RUTA_AL_CSV`. Verifica los identificadores SHA-256 y las longitudes de referencia, comprueba las 50 parejas de fotos reales y empareja los 60 registros sintéticos con sus condiciones. El CER macro excluye las referencias vacías. Los controles se cuentan aparte y las lecturas falsas también se reflejarían en el numerador micro. El cálculo se basa en las salidas registradas, sin volver a ejecutar la aplicación.

Ejecutar `python verificar.py` con Python 3.12, NumPy, pandas, SciPy y scikit-learn 1.6.1. El cálculo de las métricas emplea las funciones del cuaderno 10 del software archivado bajo AGPL-3.0. Se parte de las señales previamente extraídas. La verificación no ejecuta el detector, el emulador ni el entrenamiento de YOLO.

## Datos y auditoría de similitud

### Comparación con las listas de origen y con Stellenbosch

La [tabla de particiones de Wicus van der Linden (2025)](https://doi.org/10.5281/zenodo.17453802) está en el depósito *Multilabel optical character recognition of Braille text at SU*, Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se empleó únicamente el índice `angelina_documents_splits.tsv` para la comparación de procedencia. Se normalizaron separadores de rutas, se seudonimizaron archivos y grupos y se agregaron los recuentos. El resultado derivado se atribuye al autor de la tabla. Ninguna licencia se extiende por inferencia a las colecciones originales.

Para reproducir la Tabla S2 con Python 3.12, ejecutar desde esta carpeta la siguiente orden con las dos raíces de datos y la ruta local del índice descargado de Zenodo.

    python contrastar_listas.py RUTA_ANGELINA RUTA_DSBI angelina_documents_splits.tsv correspondencia_de_particiones.csv

El programa solo requiere los archivos de listas, el índice de Zenodo y `particiones.csv`. La huella MD5 del TSV, eeb7209badd72b93a2ba0995787f2dd7, se contrasta con la registrada por Zenodo. No se leen fotografías ni se envía información. El CSV resultante incluye 334 imágenes de Angelina y 133 caras de DSBI. Una celda vacía en la columna stellenbosch identifica las 44 entradas sin braille o las caras de DSBI para las que el TSV no asigna partición.

Las columnas de la Tabla S2 corresponden a Braille Scan. Para recalcular cada bloque hay que seleccionar las filas de Angelina, agrupar primero por particion_autor o por stellenbosch, excluir los campos sin asignación y contar por braille_scan. Los bloques no se suman. Las 50 imágenes de prueba originales de Angelina conservaron su asignación en Braille Scan. Para DSBI, las 26 páginas originales de entrenamiento y las 88 originales de prueba se reunieron en la evaluación externa.

### Registros de origen

* `fuentes.csv` identifica los archivos de origen locales mediante SHA-256. Una copia reempaquetada puede tener otra huella global. Para inglés se cotejaron además los 1 560 archivos individuales y se excluyeron cinco duplicados de píxeles.
* `particiones.csv` recoge 3 036 registros en 373 grupos de los cinco corpus. Para reproducir los identificadores se toman los primeros 20 dígitos hexadecimales de SHA-256 sobre la cadena UTF-8 formada por el código del corpus, el separador vertical | y el identificador de documento, página o nombre de archivo del inventario. Para unir archivos se usan conjuntamente corpus, documento, archivo y partición. Un nombre de archivo puede repetirse en otro grupo. Las entradas del inventario incluyen muestras que no se puntuaron. Todos los registros árabes quedaron en prueba.
* `auditoria_116.csv` permite enlazar cada miembro de los 116 pares con la fila de su partición. No se hallaron pares con píxeles idénticos. El origen físico de los seis pares prioritarios de Iberoamericano sigue sin resolverse.
* `cruce_15.csv` contiene los 15 pares históricos. Coinciden P004, P009 y P010. Un campo de enlace vacío indica que el par no aparece en la auditoría de 116.
* `figura_10.csv` recoge los conteos de las matrices de confusión. Cada fila distingue modelo, conjunto, patrón de referencia, predicción y frecuencia.

## Selección de reglas y estimación del riesgo

En el paquete de Android 1.9 (`estudio/modelos/android/ocr_modelos_19.zip`), el archivo `regla_multivista.json` conserva la semilla 123 como referencia de General. Se seleccionó al comparar las 50 fotos. Las variantes de recuperación se compararon sobre esas mismas páginas. El archivo `regla_rescate_reticula.json` registra los umbrales de las variantes elegidas para fotografía, 0,24 en General y 0,44 en Doble cara. Son umbrales de recuperación por retícula. El programa utiliza otros umbrales en la detección inicial y en la ruta de revisión de imágenes sintéticas.

* `semillas_50.csv` identifica las mismas 50 fotografías mediante SHA-256. El CER micro porcentual se calcula multiplicando por 100 la suma de ediciones y dividiendo por la suma de 13 013 celdas. Las columnas 42, 123, 2026 y conjunto pertenecen al prototipo de escritorio. Las columnas android recogen el emulador con la versión 1.9. Las 50 fotos y las 60 imágenes sintéticas se consultaron para seleccionar reglas. Estos resultados describen el desarrollo.
* `senales_98.csv` contiene 48 filas de validación y 50 de prueba del piloto de riesgo. Se preserva el orden relativo de los grupos para repetir la asignación a pliegues sin revelar sus nombres.
* `riesgo_16.csv` recoge los resultados de cuatro regresiones por cuatro umbrales. Las columnas delta expresan diferencias absolutas respecto de las cifras archivadas. delta_pred es la mayor discrepancia de probabilidad por configuración. El ECE en blanco al 15 % indica que no se pudo estimar. Se verifican las estimaciones puntuales, sin recalcular intervalos de confianza.

## Fuentes revisadas el 12 y el 16 de diciembre de 2026

* [Angelina v1.1](https://github.com/IlyaOvodov/AngelinaDataset) y [DSBI](https://github.com/yeluo1994/DSBI). Ilya G. Ovodov confirmó [CC BY 4.0](https://github.com/IlyaOvodov/AngelinaDataset/blob/19cbd5ded7899d7daf82559b67c95d9e8f2b7a63/LICENSE) para Angelina en su [respuesta del 15 de diciembre](https://github.com/IlyaOvodov/AngelinaDataset/issues/3#issuecomment-7738376364). Reagrupamos las particiones y calculamos métricas a partir de las anotaciones. La [consulta a DSBI](https://github.com/yeluo1994/DSBI/issues/3) se [amplió el 17 de diciembre](https://github.com/yeluo1994/DSBI/issues/3#issuecomment-7823723989) y no tenía respuesta de los responsables al cierre. El uso exclusivo para evaluación corresponde al ensayo original. La adaptación posterior y la partición de Lab se documentan [por separado](../lab_191/FUENTES.md). Los archivos originales de ambas bases quedan fuera de la distribución.
* [Braille-Iberoamericano v8](https://universe.roboflow.com/edwin-hurtado/braille-iberoamericano-dataset). ODbL 1.0 para la base.
* [Arabic Braille v5](https://universe.roboflow.com/braille-sight-s6rpk/arabic-braille) y [Braille Character Dataset](https://www.kaggle.com/datasets/shanks0465/braille-character-dataset). CC BY 4.0.
* [Capturas sintéticas en español](https://doi.org/10.5281/zenodo.25067034). CC BY 4.0. La carpeta prueba contiene 48 textos y 12 controles. La carpeta ref_prueba contiene otros 32 textos y 12 controles. Las 60 huellas de prueba coinciden con las de los resultados sintéticos de Android 1.9.
