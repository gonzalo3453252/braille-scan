# Braille Scan 1.9.1

Braille Scan reconoce celdas braille de seis puntos en fotos de documentos. La app Android ejecuta el OCR, la traducción y las voces localmente. Los modos disponibles son General y Doble cara.

## Componentes

- `android/` contiene la aplicación Kotlin, el OCR integrado en Python y la instrumentación. Requiere un JDK 17, SDK Android 35 y Python 3.10 para Chaquopy. La APK admite Android 9 o posterior en ARM64 y x86-64.
- `estudio/cuadernos/` contiene los cuadernos V0–V10 de entrenamiento y auditoría sin sus salidas. Conservan la estructura de carpetas del trabajo. Ajusta la carpeta de datos en el bloque de configuración de cada cuaderno.
- `estudio/generador/` contiene el código que simula capturas en español. Usa Python, NumPy, Pillow, SciPy y una instalación de Liblouis. Los generadores reciben la ruta a la transcripción Liblouis con `--louis`; `--help` muestra las entradas de cada experimento.
- `estudio/manifiesto_110_imagenes.json` identifica el conjunto exacto de Android 1.9 por ruta y SHA-256. Obtén las fotos de Angelina del [repositorio original](https://github.com/IlyaOvodov/AngelinaDataset). Los hashes permiten comprobar las dos colecciones. Las 104 imágenes sintéticas y sus anotaciones están en [Zenodo, DOI 10.5281/zenodo.25067034](https://doi.org/10.5281/zenodo.25067034), con licencia CC BY 4.0.
- `estudio/dataset_manifest_integral.json` identifica las fuentes de la corrida integral. `estudio/particiones_calibracion.csv` registra las páginas de calibración y prueba de V9. `estudio/licencias/Registro.md` enlaza las licencias y las fuentes originales.

## Compilación Android desde los recursos del proyecto

1. `python android/restaurar_recursos.py RUTA_A_COPIA_COMPLETA_ANDROID` verifica pesos OCR, modelos de traducción, voces, WASM y biblioteca Sherpa. El archivo `android/recursos_locales.json` registra todos los binarios requeridos. Sus fuentes y licencias están en `android/app/src/main/assets/offline/licenses/`.
2. Desde `android/`, ejecuta `./gradlew assembleRelease` o `gradlew.bat assembleRelease` en Windows. Configura `ANDROID_HOME` y, si hace falta, `BRAILLE_BUILD_PYTHON` con la ruta a Python 3.10. La compilación local usa la clave de depuración de tu SDK. Actualizar una instalación requiere la misma firma que la app instalada.

## Evidencia del estudio

La [revisión repro.5](estudio/lab_191/README.md) agrega el análisis local de 133 caras DSBI y 437 recortes iberoamericanos. Compárese la reserva de 98 caras, ya que 35 se usaron en el desarrollo del perfil de escáner. El CER micro fue del 1,72 % al especificar la cara y del 13,30 % al elegir siempre el frente. Para letras aisladas fue del 3,89 % con plantillas latinas y del 0,46 % con las equivalencias específicas de la colección. Ejecute `python -B estudio/lab_191/verificar.py` para reproducir los CER sin imágenes. La app estable sigue en 1.9.1. La APK de Lab se mantiene local.

En **repro.6** se incorporan los [tres detectores de puntos de Lab](estudio/lab_191/codigo/PESOS.md) utilizados en esa evaluación. Las huellas coinciden con las de repro.5. Se puede comprobar con ~python -B estudio/lab_191/codigo/verificar_pesos.py~ y NumPy. La [consulta al equipo de DSBI](https://github.com/yeluo1994/DSBI/issues/3#issuecomment-7823723989) sobre entrenamiento y distribución sigue pendiente. La licencia del software no cubre el conjunto de datos.

Ejecuta `python estudio/resumir_cer.py` para regenerar la tabla del ensayo Android 1.9. El CER micro suma las ediciones y las divide por el total de celdas; el CER macro promedia el CER por imagen positiva. Las imágenes vacías también se cuentan para medir falsas lecturas. El CSV de auditoría de Iberoamericano registra la sensibilidad al retirar los recortes de foto_47.

El ensayo completo corresponde a la APK 1.9, con 50 fotos de Angelina y 60 imágenes sintéticas. La revisión 1.9.1 usa los mismos pesos y su prueba de regresión tiene dos imágenes.

## Licencias y versión pública

La versión de software [1.9.1-repro.6](https://doi.org/10.5281/zenodo.25362415) publica bajo **AGPL-3.0-only** el código propio y los pesos. Los avisos de los componentes de terceros se conservan junto al código que los usa. El conjunto sintético se distribuye por su DOI con licencia CC BY 4.0. La compilación autónoma requiere además los recursos de voz y traducción del manifiesto.

- [Pesos del estudio y del lector Android](estudio/modelos/README.md)
- [Scripts y datos numéricos de las tablas y figuras](estudio/reproduccion/README.md)
- [Texto íntegro de la licencia GNU AGPL 3.0](LICENSE)

## Auditoría y reproducción del artículo

La revisión 1.9.1-repro.4 incorpora la [ablación de semillas en Android 1.9](estudio/ablacion_android_19/README.md) de la Tabla S9. Incluye 400 lecturas de 50 fotografías, con los modelos de cada semilla y su combinación en dos modos. Para comprobar los recuentos y los seis contrastes sin fotos, ejecute `python -B estudio/ablacion_android_19/verificar.py` con Python 3.12. La comparación es retrospectiva. La aplicación y los pesos se conservan.

La revisión [1.9.1-repro.3](https://doi.org/10.5281/zenodo.25316211) añade la [validación de la alerta por documento](estudio/validacion_riesgo/README.md) y las Tablas S5–S8. Se puede verificar el AUROC y la puntuación de Brier sin fotografías. Se conservaron la aplicación y los pesos OCR de [1.9.1-repro.2](https://doi.org/10.5281/zenodo.25315242).

La revisión 1.9.1-repro.2 conserva los modelos y la aplicación de [1.9.1-repro.1](https://doi.org/10.5281/zenodo.25068120). Incorpora procedimientos y resultados de la revisión de diciembre. El análisis usa resultados archivados. No se entrenaron nuevos modelos.

- [Particiones, identificadores, auditoría de 116 pares y cotejo con los 15 históricos](estudio/trazabilidad_12dic/README.md)
- [CER por etapa y por semilla en las mismas 50 fotografías](estudio/trazabilidad_12dic/etapas_general_resumen.csv)
- [Ajuste de los componentes de fotografía, zoom y recuperación](estudio/ajuste_fotografico/README.md)
- [Procedencia, modificaciones y licencias](estudio/licencias/Registro.md)

Usamos Angelina Braille Images Dataset v1.1, de Ilya G. Ovodov, bajo [CC BY 4.0](https://github.com/IlyaOvodov/AngelinaDataset/blob/19cbd5ded7899d7daf82559b67c95d9e8f2b7a63/LICENSE). Se modificaron las particiones y se procesaron recortes localmente. DSBI, de Li y colaboradores, se utilizó para evaluación externa en el estudio histórico. En el ensayo posterior de Lab se emplearon las particiones originales de desarrollo y prueba por separado. Se detallan las [fuentes y condiciones documentadas](estudio/lab_191/FUENTES.md). Esta entrega excluye las fotografías y anotaciones originales de ambos conjuntos.
