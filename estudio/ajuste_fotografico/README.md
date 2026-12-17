# Cómo reconstruir el ajuste de foto, zoom y recuperación

Complemento de [Braille Scan v1.9.1-repro.1](https://doi.org/10.5281/zenodo.25068120), preparado el 12 de diciembre de 2026. El código propio de este complemento se distribuye bajo [AGPL-3.0-only](LICENSE). Los datos, dependencias y pesos de terceros conservan sus condiciones de origen.

## Alcance

Los tres programas conservan los pasos de optimización de los originales. Se separaron las dependencias de lectura, se sustituyeron las rutas del equipo por directorios configurables y se incorporó un cargador que verifica por SHA-256 la selección y las cajas, en el orden registrado. Este complemento se preparó después del depósito original. No representa la cadena completa de los demás modelos de la aplicación.

| Programa en entrenamiento | Inicio por semilla | Datos del ajuste | Iteraciones | Lote |
|---|---|---|---:|---:|
| ajustar_foto.py | seis_SEMILLA_620.pt | 142 imágenes de Angelina | 680 | 10 |
| ajustar_zoom_fotos.py | recorte_SEMILLA.pt | 77 464 recortes de las mismas fotos | 360 | 128 |
| entrenar_recuperacion.py | foto_SEMILLA.pt | 142 de Angelina y 162 simuladas de entrenamiento | 620 | 10 |

Las tres semillas son 42, 123 y 2026. El [índice de parámetros](entrenamiento/pesos.csv) identifica las entradas y salidas por su huella. El [índice de selección](entrenamiento/seleccion.csv) contiene huellas y grupos, sin fotografías, transcripciones ni coordenadas. Se necesitan los seis pesos iniciales originales en formato de parámetros de PyTorch, los ficheros locales de [Angelina v1.1](https://github.com/IlyaOvodov/AngelinaDataset/tree/e13038d483bb58e17046d640e078dc4768276e9b) y la carpeta de **entrenamiento** del simulador del proyecto. Nada de eso se incluye en este paquete. Las 104 imágenes de [evaluación de Zenodo](https://doi.org/10.5281/zenodo.25067034) son otra partición. No deben usarse para reconstruir el entrenamiento. DSBI no se necesita.

Ovodov (2021), [DOI 10.1109/ICCVW54120.2021.00200](https://doi.org/10.1109/ICCVW54120.2021.00200), describe el origen de Angelina. Ovodov confirmó la licencia [CC BY 4.0](https://github.com/IlyaOvodov/AngelinaDataset/blob/19cbd5ded7899d7daf82559b67c95d9e8f2b7a63/LICENSE) en su [respuesta del 15 de diciembre de 2026](https://github.com/IlyaOvodov/AngelinaDataset/issues/3#issuecomment-7738376364). Usamos imágenes para el ajuste y generamos recortes locales. Publicamos índices de selección y huellas, sin los originales. El código no descarga imágenes. El operador debe contar con una base válida para usar sus entradas y comprobar las condiciones aplicables antes de difundir resultados.

## Ejecución en PowerShell

Abrir la carpeta `entrenamiento` en un entorno aislado con Python 3.12 y las versiones enumeradas en `requirements.txt`. Se verificó con PyTorch 2.9.1 para CPU. La prueba funcional genera matrices en memoria, sin acceso a imágenes ni a pesos.

```powershell
python prueba_sin_datos.py
```

Para reconstruir el entrenamiento con entradas locales autorizadas, en la misma carpeta indicar los cuatro directorios correspondientes. El directorio de salida debe ser nuevo, fuera de la carpeta de código. El archivo `referencias.jsonl` debe estar en la carpeta de simulaciones, junto al subdirectorio de imágenes. Usar una salida diferente para cada ejecución completa. Las entradas y los índices privados generados se quedan en el equipo.

```powershell
$env:BS_INICIALES = 'D:\proyecto\iniciales'
$env:BS_SALIDA = 'D:\proyecto\nueva_corrida'
python preparar.py 'D:\datos\AngelinaDataset' 'D:\datos\robustez\datos\entrenamiento'
if ($LASTEXITCODE -ne 0) { throw 'Comprobar entradas y destino' }
python ajustar_zoom_fotos.py --cache
if ($LASTEXITCODE -ne 0) { throw 'Comprobar recortes' }
foreach ($semilla in 42,123,2026) {
    foreach ($programa in 'ajustar_foto.py','ajustar_zoom_fotos.py','entrenar_recuperacion.py') {
        python $programa --seed $semilla
        if ($LASTEXITCODE -ne 0) { throw "Revisar $programa con semilla $semilla" }
    }
}
```

El índice de salida contiene anotaciones regeneradas para el entrenamiento. No incorporarlo al repositorio. Las diferencias de biblioteca, CPU o hilos pueden alterar los parámetros. Los originales se comparan por sus huellas, sin exigir que un nuevo entrenamiento sea idéntico byte por byte.

## Verificación de los modelos originales

El primer argumento de `comparar.py` es la carpeta histórica de TorchScript, que contiene los archivos de foto y zoom y la subcarpeta `recuperar_celdas`. El segundo es el ZIP Android situado en `estudio/modelos/android` dentro del DOI del software. Usar únicamente modelos de confianza. La comparación valida sus huellas antes de cargarlos. Los archivos de entrenamiento iniciales y los TorchScript históricos quedan en la computadora del proyecto.

```powershell
python comparar.py 'D:\proyecto\ajuste_foto' 'D:\software\estudio\modelos\android\ocr_modelos_19.zip'
```

El [resultado de la comprobación](comparacion.csv) compara la red reconstruida y ONNX con TorchScript para cada semilla sobre dos entradas por modelo. Se admitió una desviación absoluta de 0,0006 más una relativa de 0,0015, como en el exportador archivado. Las 18 comprobaciones se mantuvieron dentro de la tolerancia, con una desviación absoluta máxima observada de 0,0000191. Se reprodujeron los dos archivos de matrices del zoom por SHA-256, con 77 464 recortes, 7 610 de ellos sin celda. La prueba funcional comprueba que las redes pueden calcular gradientes y actualizar parámetros. No se reentrenaron los modelos completos ni se midió de nuevo el CER del teléfono.
