# Detectores de puntos de Braille Scan 1.9.1 Lab

El perfil de escáner utiliza tres redes para estimar si cada candidato corresponde a un punto braille de la cara seleccionada. Cada archivo contiene las tres matrices de pesos y sus sesgos (8 961 parámetros de 32 bits). La aplicación estable 1.9.1 conserva sus modelos originales.

| Semilla | Archivo | SHA-256 |
|---|---|---|
| 42 | [dot_42.npz](dot_42.npz) | `6c929f5e54cb4eb475417c74518cfab29d1cac5ece63e2cb8621cb82b8de6e3b` |
| 123 | [dot_123.npz](dot_123.npz) | `37f96d87398f2c3f4086d315be15dc54e05559a024babb2a36521086c3eae617` |
| 2026 | [dot_2026.npz](dot_2026.npz) | `7785a2d01d70fdd2fb97dd91f848a749b16ee497063040dc6a1ceaa83ccf5610` |

Las huellas de [fijado.json](fijado.json) coinciden con el [registro de repro.5](https://github.com/gonzalo3453252/braille-scan/blob/v1.9.1-repro.5/estudio/lab_191/codigo/fijado.json). La revisión [repro.6](https://doi.org/10.5281/zenodo.25362415) incorpora los archivos evaluados, sin volver a entrenar ni seleccionar modelos.

## Verificación en local

Desde esta carpeta, con Python y NumPy, ejecute `python -B verificar_pesos.py`. La comprobación compara los SHA-256 y verifica los nombres, las dimensiones, el tipo y la finitud de las seis matrices por red. No requiere imágenes. Para recalcular el CER con los recuentos publicados, ejecute `python -B ../verificar.py` desde el repositorio reconstruido.

## Entrenamiento y uso

1. De las 35 caras de 26 páginas de desarrollo de DSBI, 29 se usaron para ajustar las redes y seis para inspeccionar el error durante el entrenamiento. Los índices de revisión fueron 0, 4, 7, 23, 31 y 32. Dos páginas contribuyeron a ambos subconjuntos internos. Las 98 caras de 88 páginas de prueba quedaron separadas del desarrollo.
2. [det.py](det.py) localiza máximos de contraste vertical a media resolución y extrae ventanas de 13 × 13 píxeles. Resta la mediana de cada ventana, ajusta la polaridad según la cara, divide por la raíz de la media de los cuadrados con divisor mínimo de 9 y limita cada valor al intervalo [−3,2, 3,2].
3. [study.py](study.py) mide en la imagen original la distancia en píxeles al centro anotado más cercano. [train.py](train.py) considera positivos los candidatos a menos de 7 píxeles y negativos los situados a más de 11. Excluye del ajuste el intervalo cerrado de 7 a 11 píxeles.
4. Cada red tiene 169 entradas, dos capas densas ReLU con 48 y 16 unidades y una salida sigmoide. Los pesos se inicializan con una normal de varianza 2 dividida por el número de entradas de la capa y los sesgos en cero. Se minimiza la entropía cruzada binaria con Adam (β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸), barajando los candidatos en cada época y usando lotes de hasta 512. La tasa de aprendizaje es 0,002 durante las primeras diez épocas y 0,0006 durante las cuatro últimas. Se inspecciona el error en las épocas 1, 7 y 14 y se guardan los parámetros de la última época.
5. [scanner19.py](scanner19.py) promedia las tres probabilidades y usa un umbral de 0,18 al reconstruir la cuadrícula. Con la cara indicada, Lab produjo 701 ediciones en 40 663 celdas de prueba (CER micro del 1,72 %). Elegir siempre el frente dio un 13,30 %. Estos resultados corresponden a escaneos rectos de 200 ppp y dependen de cómo se elige la cara.

Consulte el [protocolo completo](../README.md) para las dependencias y la repetición en una copia privada. El entrenamiento escribe archivos del mismo nombre. Conserve los originales al comparar réplicas.

## Fuente y alcance de la licencia

DSBI procede de Li et al. (2018), [artículo](https://doi.org/10.1145/3301506.3301532) y [repositorio consultado el 17 de diciembre de 2026](https://github.com/yeluo1994/DSBI/tree/6937eb8973efe5ff337e5c018485cb626303f5c2). La fuente solicita cita y no especifica una licencia para el conjunto. La [consulta sobre entrenamiento y distribución de pesos](https://github.com/yeluo1994/DSBI/issues/3#issuecomment-7823723989) seguía sin respuesta pública al publicar esta versión.

La [AGPL-3.0-only](../../../LICENSE) cubre el código y los parámetros propios en la medida de los derechos de sus autores. No concede permisos sobre DSBI. Los escaneos, las anotaciones, las transcripciones y la APK de Lab quedan fuera de esta publicación. Véanse las [condiciones por fuente](../FUENTES.md).
