# Validación por documento del riesgo de error

Esta carpeta acompaña las Tablas 6, 7 y S5–S8 del estudio. La alerta estima si el CER por página del OCR E6 (semilla 42) supera el 5 %. El análisis se realizó en CPU y conserva las lecturas del reconocedor. La alerta es experimental y se evaluó fuera de Android.

## Comprobación sin imágenes

Desde esta carpeta, ejecutar `python verificar.py` con Python 3.12. Solo requiere la biblioteca estándar. Comprueba las huellas SHA-256 (saltos de línea LF), las particiones y la correspondencia entre los eventos y el CER. Calcula el AUROC por comparación de todos los pares positivo–negativo y el Brier a partir de las predicciones por página.

| Tabla | Archivo | Resultado |
| --- | --- | --- |
| 6 y 7 | [16 regresiones](original/resultados/replica_16.csv) | Cuatro umbrales y cuatro grupos de señales. El ECE se estimó en 12 casos. |
| S5 | [Selección original](original/resultados/interno.csv) | 48 páginas, 25 grupos, AUROC anidado 0,560. |
| S6 | [Contrastes](original/resultados/contraste_pareado.csv) | Combinada menos Confianza, 1 200 remuestreos pareados. |
| S7 | [Selección con estabilidad](estabilidad/resultado/resumen.csv) | AUROC anidado 0,711 y Brier 0,160. |
| S8 | [Comparación histórica](estabilidad/historico/historico.csv) | Estabilidad, AUROC 0,900 y Brier 0,138 en 50 fotos. |

## Repetición de los análisis

En un entorno de Python 3.12, instalar las dependencias estadísticas de `requirements.txt`. Los comandos se ejecutan desde `estudio/validacion_riesgo`. Usar directorios de salida nuevos. La reproducción tabular funciona sin acceso a los conjuntos fotográficos.

```text
python -m pip install -r requirements.txt
python original/validar.py separar ../.. salida_original
python original/validar.py seleccionar ../.. salida_original
python original/validar.py evaluar ../.. salida_original
python estabilidad/evaluar.py estabilidad/ajuste salida_nueva
python estabilidad/comparar.py salida_original/prueba_50.csv salida_original/prueba_predicha.csv estabilidad/historico/aplicacion_50.csv salida_nueva/modelo_48.json salida_original/ajuste_48.csv salida_nueva
```

La [guía original](original/LEEME.md) describe la reproducción del cuaderno 10 y la [guía de estabilidad](estabilidad/GUIA.md) detalla la extracción opcional desde copias locales. Esta revisión mantiene los pesos y las señales de repro.2. El [protocolo](estabilidad/plan.json) y los [resultados](estabilidad/RESULTADOS.md) distinguen la selección anidada de la evaluación de un modelo fijo. Los controles de cotejo con originales privados y repetición sin prueba se conservan como informes adicionales.

Solo las 48 páginas de ajuste intervinieron en la selección y el ajuste de la nueva alerta. De las 25 rondas externas, 23 eligieron Estabilidad y dos Mixta. Se aplicó el [modelo fijado](estabilidad/resultado/modelo_48.json) a las 50 fotos históricas sin recalibración. El análisis es retrospectivo. Los resultados históricos ya se conocían y esas fotos habían orientado la elección de reglas del lector Android. Los intervalos de las diferencias de AUROC de las Tablas S7 y S8 incluyen el cero.

## Procedencia y licencia

Las señales numéricas proceden de [Angelina Braille Images Dataset v1.1](https://github.com/IlyaOvodov/AngelinaDataset) de Ilya G. Ovodov, bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se reagruparon documentos, se seudonimizaron identificadores y se calcularon señales y errores por página. Se excluyen fotos y anotaciones originales de Angelina y DSBI. El código propio y los pesos se distribuyen bajo [AGPL-3.0-only](../../LICENSE).
