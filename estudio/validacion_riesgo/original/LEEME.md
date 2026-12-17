# Braille Scan · Validación del riesgo de error por página

Reanálisis local del 17 de diciembre de 2026. Este paquete complementa las secciones 3.4, 4.3, 5.2 y 5.4 y las tablas S5 y S6 del manuscrito. Se elaboró después del depósito de software [1.9.1-repro.2](https://doi.org/10.5281/zenodo.25315242). Contiene código, decisiones y conteos seudonimizados. Se excluyen todas las imágenes, las anotaciones de celdas y los nombres originales.

## Qué se comprobó

- El archivo de señales y el inventario de Angelina coinciden por partición, documento y archivo. El modelo de riesgo usa el OCR Combinado ajustado, semilla 42. Las 48 páginas de ajuste pertenecen a 25 grupos, las 50 de prueba a otros 50. La evaluación estudia el aviso de riesgo sobre las señales ya calculadas, sin reentrenar el OCR.
- El cuaderno 10 fija cuatro conjuntos de señales, regresión logística L2 con C = 1 y umbrales del 3 %, 5 %, 10 % y 15 %. Se cotejaron las 16 regresiones, los 12 ECE estimables y los intervalos con el archivo de métricas. El ECE de las tablas principales es el de la validación original fuera de pliegue. Al 15 % hay una sola página positiva en ajuste y el ECE queda sin estimar.
- El archivo protocolo.json establece el criterio de este reanálisis. Se selecciona el conjunto de señales por el Brier promedio por página, con evento CER > 5 %. Se ajustan los parámetros de estandarización en el interior de cada pliegue. El CER real se usa para definir el evento y para evaluar, sin incorporarlo como predictor.
- En cada una de las 25 rondas externas se excluye un grupo. En los 24 restantes se ajustan los cuatro modelos por turnos con 23 grupos y se predice el grupo interno omitido. El ganador por Brier se vuelve a ajustar con los 24 grupos y se aplica al grupo externo excluido. En la selección final se usan todos los grupos de ajuste con exclusión sucesiva de uno. Se registra la alternativa elegida antes de puntuar las 50 páginas.
- Se ejecutó otra vez la selección con el cuaderno y el archivo de 48 páginas en una carpeta separada, sin el de 50. Coincidieron byte por byte los cuatro archivos de selección. La separación se comprueba para este procedimiento. Las observaciones históricas ya eran conocidas. No se puede acreditar que el diseño original fuera ciego ni inferir rendimiento en páginas nuevas.
- En los registros de la corrida original, las medias, escalas, coeficientes, interceptos, pliegues y probabilidades se cotejaron con los cálculos locales. La máxima diferencia numérica fue inferior a 10⁻⁹. Los 1 200 remuestreos pareados de la tabla S6 conservan las mismas páginas para los dos modelos en cada réplica. Los intervalos condicionan a los ajustes y omiten la incertidumbre de entrenar de nuevo.

## Qué muestran los resultados

Confianza fue elegida en 24 de 25 rondas y al repetir la selección final con las 48 páginas. Brier interno de la alternativa fija, 0,163. Brier de todo el procedimiento anidado, 0,194. Si se asigna como probabilidad la proporción de páginas con error del ajuste de cada ronda se obtiene 0,209. El AUROC de 0,560 agrupa predicciones de diferentes pliegues sobre esas 48 páginas. Dos grupos reúnen 24 de ellas. El AUROC de 0,843 pertenece a la opción elegida, aplicada a las 50 páginas históricas. El de 0,904 corresponde al modelo combinado en esas mismas 50 páginas. Estos valores miden discriminación de la alerta y no son porcentajes de aciertos ni CER del OCR.

| Archivo en resultados | Contenido |
|---|---|
| seleccion.json | Criterio, huellas, alternativa final y frecuencias de elección |
| seleccion_por_grupo.csv | Brier interno y decisión de cada ronda externa |
| predicciones_internas.csv | Predicciones de las 48 páginas sin su propio grupo en el ajuste |
| interno.csv | Resumen por alternativa fija, selección anidada y referencia de prevalencia. La referencia se usa para comparar Brier |
| replica_16.csv | Estimaciones e intervalos de las 16 regresiones originales |
| prueba_predicha.csv | Riesgo asignado a las 50 páginas históricas por los cuatro modelos al 5 % |
| contraste_pareado.csv | Diferencias de Combinada menos Confianza con sus límites percentiles |
| cotejo_local.csv | Desviación absoluta máxima respecto a los archivos locales del experimento original por combinación |
| control_sha256.csv | Huellas de la selección principal y de la repetición en carpeta separada |

## Reproducción en local

Se utilizó Python 3.12 con scikit-learn 1.6.1, NumPy 2.5.5, pandas 3.0.1, SciPy 1.18.1, threadpoolctl 3.8.0 y joblib 1.6.0. El programa importa exclusivamente las funciones y constantes necesarias del cuaderno 10 tras comprobar su SHA-256. Trabaja con datos tabulares y sin acceso de red.

En los siguientes comandos, REPO designa la carpeta descomprimida de repro.2 que contiene estudio. EJECUCION es una carpeta de salida distinta de los resultados adjuntos. Se conservan las comprobaciones de Python activas.

```text
python validar.py separar REPO EJECUCION
python validar.py seleccionar REPO EJECUCION
python validar.py evaluar REPO EJECUCION
```

Para repetir solo la selección sin el archivo de prueba basta con colocar ajuste_48.csv en otra carpeta de salida y facilitar la ruta a una copia de REPO que incluya únicamente estudio/cuadernos/10_BrailleScan_Alerta_Riesgo.ipynb. La fase seleccionar no lee prueba_50.csv. Las identidades de grupo de los archivos siguen la seudonimización de repro.2. En la reproducción del piloto original se utiliza orden_grupo para preservar la ordenación de los pliegues y los remuestreos.

La opción adicional --originales CARPETA en la fase evaluar permite repetir el cotejo local si están disponibles los archivos de la corrida V10. Esa carpeta contiene protocolo_alerta.json, senales_por_pagina.csv, regresiones.json y riesgo_por_pagina.csv. Por privacidad, los archivos originales con nombres de imágenes quedan fuera del paquete. El contraste de los resultados con metricas_por_umbral.csv y los dos análisis nuevos funcionan con el depósito público por sí solo.

Fuente de las señales derivadas de Angelina Braille Images Dataset v1.1, Ilya G. Ovodov, [fuente original](https://github.com/IlyaOvodov/AngelinaDataset) y [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se usaron los registros seudonimizados y agrupados de Braille Scan.
