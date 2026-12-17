# Ablación de semillas en Braille Scan para Android 1.9

**Tabla S9 · Archivo de software 1.9.1-repro.4**. La versión evaluada fue Android 1.9. La revisión 1.9.1 comparte los modelos, pero cambió la ejecución en paralelo.

| Modo | 42 | 123 | 2026 | Tres semillas |
|---|---:|---:|---:|---:|
| General, CER micro (%) | 8,92 | 7,60 | 8,68 | 7,45 |
| Doble cara, CER micro (%) | 8,69 | 7,56 | 8,50 | 7,42 |

Frente a la semilla 123, las tres semillas evitaron 20 ediciones en General (0,15 puntos porcentuales, IC del 95 % de 0,04 a 0,26) y 18 en Doble cara (0,14 puntos, IC del 95 % de −0,31 a 0,63). En Doble cara el intervalo incluye cero.

## Pregunta

¿Cuánto cambia el error de secuencia al usar simultáneamente los modelos de las semillas 42, 123 y 2026 frente al uso de una sola, manteniendo fijas las reglas de lectura de la versión 1.9? El contraste con 42 enlaza con la referencia E6. Se incluyen también 123, que sirve de referencia interna para General, y 2026. Se muestran todos los resultados para evitar seleccionar retrospectivamente la semilla que más favorezca al conjunto.

## Lectura de los archivos

- `resultados.csv` contiene ocho filas. Cada fila representa 50 fotos y 13 013 celdas. Las columnas incluyen errores por tipo, CER micro, CER macro y número de fotos con CER ≤ 5 %.
- `contrastes.csv` contiene seis comparaciones. Las diferencias siguen la orientación individual menos conjunto. Un número positivo representa menos errores con la combinación. Las columnas mejoran, iguales y empeoran se refieren a las páginas al combinar los modelos.
- `por_foto.csv` contiene 400 registros. Cada foto está representada por su SHA-256. Hay dos modos y cuatro configuraciones por foto. La última columna se aplica solo al conjunto y compara las secuencias de celdas puntuables con las archivadas de Android 1.9.
- `verificacion.json` conserva las huellas de los componentes y los lotes. La APK 1.9.1 solo se inspeccionó para comparar archivos. El ensayo corresponde íntegramente a la APK 1.9.
- `modelos_por_foto.json` registra las consultas a las redes y los aciertos de la memoria temporal por foto y configuración. Por diseño los componentes auxiliares fijos se reutilizan. Estos recuentos no son medidas de velocidad.
- `instrumentacion/` conserva las fuentes de la prueba local. El paquete no contiene fotos, etiquetas, secuencias, APK, registros sin depurar ni claves de firma.

## Reproducción de las cifras sin imágenes

En la carpeta descomprimida, con Python 3.12 y su biblioteca estándar, ejecutar

```text
python verificar.py
```

El verificador coteja SHA256.txt y ejecuta resumir.py en una carpeta temporal para comparar resultados.csv y contrastes.csv con los datos archivados. Para regenerar los dos CSV se puede ejecutar `python resumir.py` a partir de por_foto.csv. Usa el mismo conjunto de índices para todas las condiciones en 10 000 remuestreos pareados con reemplazo (generador Random, semilla 42, fotografías ordenadas por SHA-256). Los intervalos se basan en los percentiles 2,5 y 97,5 de las diferencias con interpolación lineal. El CER micro es el total de ediciones dividido por el total de celdas. El macro promedia los cocientes de las 50 fotos. Se calcula la diferencia antes de redondear. La semilla del remuestreo y las de entrenamiento tienen funciones distintas.

## Protocolo de inferencia

Se utilizó un emulador local x86-64 con Android API 37 y ONNX Runtime 1.21.0 en modo avión, con Wi-Fi y datos móviles desactivados y sin reenvío inverso de puertos. La instrumentación verificó la versión de la aplicación y la huella de cada foto. La primera imagen en orden SHA-256 se procesó por separado para comprobar la instrumentación y se incluyó una sola vez. Luego se procesaron las otras 49. La parte con tres semillas es la ruta de lectura de la APK original. Para cada semilla individual se instanciaron copias en memoria de los módulos de la misma APK y se restringieron las listas de modelos y las fuentes de consenso a una única semilla. La salida de esa semilla pasó a ser la referencia interna de ese brazo. Su contribución se contó una sola vez. Se comprobó en cada foto que se consultaron los modelos con las semillas previstas. Se conservaron los modelos auxiliares sin variantes por semilla y los parámetros de la lectura, incluido el filtro de tinta.

El ensayo reutiliza cálculos en memoria en la misma fotografía cuando coinciden el modelo y la entrada. Las salidas de V5 se comparten por píxeles y ancho. No se modificó el APK. Las etiquetas se usaron solo al puntuar las secuencias de salida en la computadora. Para cada modo se filtraron caracteres fuera del intervalo U+2801 a U+283F. Las ediciones de Levenshtein se calcularon con RapidFuzz 3.14.7.

La carpeta de instrumentación se conserva para auditoría. Para repetir la inferencia completa hacen falta la APK 1.9 original y su firma local compatible, un emulador con el SDK Android, JDK 21 y el corpus original con las mismas referencias. La versión pública parametriza las rutas locales y la firma. Se conservan el protocolo Python y el código Java del ensayo. La huella de la instrumentación compilada identifica el binario local empleado, que depende de la firma.

### Repetición opcional de la inferencia en Windows

1. Trabajar en una copia privada de instrumentacion con JDK 21 (JAVA_HOME), Android SDK (ANDROID_HOME, plataforma y Build Tools 35.0.0), PowerShell y RapidFuzz 3.14.7. Instalar la APK 1.9 en el emulador aislado. Definir BRAILLE_TEST_STORE y BRAILLE_TEST_PASS en el entorno local con el almacén de prueba compatible y su contraseña. Ejecutar `./build.ps1`.
2. Preparar el ZIP con entradas `real_<sha256>.<extensión>` en la raíz. El SHA-256 identifica los bytes de la foto. Copiarlo al emulador en `/data/local/tmp/braillescan_18_prueba.zip`. Usar modo avión, sin datos, Wi-Fi ni reenvíos inversos. Ajustar Serial y Port al emulador y al servidor ADB.
3. Desde instrumentacion, repetir los lotes con `./test.ps1 -Serial emulator-5580 -Port 5038 -Install -Jobs 1 -Start 0 -End 1 -Log piloto` y `./test.ps1 -Serial emulator-5580 -Port 5038 -Jobs 3 -Start 1 -End 50 -Log serie`.
4. Ejecutar `python auditar.py piloto.log serie.log --historico original.log --referencias referencias.json --imagenes braillescan_18_prueba.zip --salida privado`. El histórico contiene las secuencias previas de Android 1.9 en formato de instrumentación. El JSON privado es una lista de 50 objetos con los campos sha256_foto y referencia_celdas. Usar `python ../resumir.py privado` para resumir los recuentos. Conservar los insumos y registros de esta fase en local.

Las fotografías proceden de [Angelina Braille Images Dataset v1.1](https://github.com/IlyaOvodov/AngelinaDataset), de Ilya G. Ovodov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se publican recuentos de errores, identificadores por huella e información del ensayo. DSBI no intervino en esta ablación.

## Interpretación

Los intervalos son exploratorios, sin corrección por comparaciones múltiples. No cuantifican la incertidumbre de volver a entrenar modelos con otras semillas. Estas mismas fotografías ya habían orientado decisiones de desarrollo y los documentos físicos de origen no siempre son identificables. Los resultados son retrospectivos y no estiman el desempeño en páginas nuevas. Tampoco miden el rendimiento en un teléfono físico. La comparación de semillas mantuvo activas las otras mejoras de Android, por lo que explica solo una parte de la reducción acumulada de 13,23 puntos.
