# Braille Scan 1.9.1 Lab · Ensayo de lectura por tipo de entrada

El código de la aplicación estable sigue en la carpeta android. Lab designa una rama experimental de la aplicación, evaluada localmente, y repro.6 incorpora los [tres detectores evaluados](codigo/PESOS.md) a los resultados de repro.5.

## Comprobar los resultados sin imágenes

Desde esta carpeta se pueden regenerar las tablas con Python 3.12 y su biblioteca estándar. No se necesita red, modelo ni emulador. El comando verifica el inventario SHA-256 y calcula las distancias agregadas a partir de los recuentos por caso. Para recalcular las ediciones individuales harían falta las referencias y las predicciones privadas.

    python -B verificar.py resultados_locales

Para repetir los intervalos percentiles del 95 % de la comparación se usó NumPy 2.5.5 con 10 000 remuestreos pareados y semilla 20261217.

    python -B intervalos.py

Las tablas de comparación están en datos/comparacion.csv. Micro, macro y sensibilidad se expresan en porcentajes. Las distancias de Levenshtein se calcularon entre secuencias de U+2801 a U+283F, sin espacios ni saltos de línea. Micro divide el total de ediciones por el de celdas. Macro promedia los cocientes por entrada con referencia positiva. Las inserciones pueden elevar el CER por encima de 100 %. La sensibilidad del histórico usa las cajas originales. La sensibilidad de Lab es una estimación de cajas reconstruidas en computadora a partir de la rejilla o los centros de los puntos.

## Qué resultados comparar

| Selección | Entradas | Motor o perfil | CER micro | CER macro |
|---|---:|---|---:|---:|
| DSBI, reserva | 98 | E6 de la Tabla 3, semilla 42, mismo subconjunto | 96,96 % | 97,14 % |
| DSBI, reserva | 98 | Android 1.9.1 General | 26,07 % | 26,30 % |
| DSBI, reserva | 98 | Android 1.9.1 Doble cara | 26,50 % | 27,16 % |
| DSBI, reserva | 98 | Lab con la cara indicada | 1,72 % | 2,03 % |
| DSBI, reserva | 98 | Lab si siempre se elige frente | 13,30 % | 14,48 % |
| DSBI, reserva | 98 | Variante óptica en computadora | 4,25 % | 6,57 % |
| Iberoamericano | 437 | E6 de la Tabla 3, semilla 42 | 89,02 % | 89,02 % |
| Iberoamericano | 437 | Android 1.9.1 General | 147,14 % | 147,14 % |
| Iberoamericano | 437 | Android 1.9.1 Doble cara | 396,34 % | 396,34 % |
| Iberoamericano | 437 | Lab con 27 plantillas latinas | 3,89 % | 3,89 % |
| Iberoamericano | 437 | Lab con tres equivalencias del corpus | 0,46 % | 0,46 % |

El histórico se obtuvo por archivo de la corrida integral 20261204_203044_686629. Android estable combina 42, 123 y 2026. En Lab, el escáner promedia probabilidades de tres redes. La celda aislada combina tres elecciones de parámetros por remuestreo del entrenamiento, dos de ellas idénticas. El motor produjo las dos lecturas posibles de los escaneos y el protocolo seleccionó la solicitada por la etiqueta de cara, sin elegir por CER. Se usó un emulador x86_64 de API 37 sin red. Se cotejaron con la computadora 4 560 secuencias. Una segunda ejecución por bitmap comprobó los perfiles por separado.

DSBI_133 conserva las 133 caras de la Tabla 3. Incluye las 35 de desarrollo de Lab. La prueba de Lab se identifica como DSBI_reserva_98, con 88 identificadores de página y 80 bloques enlazados por referencias en espejo. DSBI_libros_nuevos_50 usa tres grupos documentales ausentes del desarrollo. Cincuenta son caras de escaneo de DSBI, distintas de las 50 fotografías de Angelina. Ibero_437 contiene una referencia por recorte. Ibero_sin_5_432 excluye cinco recortes señalados en seis pares de procedencia dudosa. Ibero_sin_grupos_265 excluye los 53 grupos con alguna alerta. Los subconjuntos no deben sumarse.

La comprobación de simetría en computadora es posterior a la inspección del error en la letra n. Agrega la imagen especular de una plantilla solo si el reflejo no está en el alfabeto. Recuperó 15 de 17 casos en prueba, sin cambiar otras letras. El perfil calibrado de la APK llegó al mismo recuento mediante tres equivalencias ópticas obtenidas del entrenamiento. La variante óptica para escáner estima un discriminante regularizado en cada imagen a partir de tres submuestras del 85 % de los candidatos. Sus parámetros se escogieron sobre desarrollo. Ambos análisis son exploratorios.

## Interpretación de las particiones

El archivo datos/particiones.csv contiene 805 registros. La columna particion corresponde al inventario histórico. Por eso aparece test en las 133 caras de DSBI. Para evaluar Lab se usan las columnas grupo y uso_lab. El grupo reserva identifica 98 caras de DSBI y 437 recortes de Iberoamericano. Los otros registros corresponden a 29 caras de entrenamiento, seis de revisión, 154 recortes de desarrollo y 81 de validación. Los nombres de archivo y de grupo se sustituyeron por identificadores.

El verificador comprueba que ninguna página registrada en desarrollo o validación reaparece en reserva. En DSBI se comparten cuatro de los siete grupos documentales. El subconjunto de los otros tres libros presenta 50 caras y un CER micro del 1,98 % con la cara indicada. En Iberoamericano, incluso con identificadores distintos, hay indicios de similitud visual. Los análisis de exclusión conservan esta incertidumbre. La separación corresponde a esta adaptación posterior. Ya se conocían los resultados de los métodos históricos sobre estos datos.

El archivo SHA256.txt verifica los bytes, incluidos los finales de línea originales de los programas fijados antes de la prueba. Se recomienda usar la copia archivada o conservar los atributos de Git.

## Repetición opcional de la inferencia en un directorio privado

[Fuentes y condiciones documentadas](FUENTES.md). Antes de repetir con las fotografías, consultar la situación de cada conjunto. Esta carpeta no otorga permisos sobre material ajeno. Usar una copia privada, fuera del repositorio. Los originales y la APK de Lab quedan fuera del depósito. Los tres archivos dot_*.npz y calib.json están en codigo. Se puede comprobar la integridad de los pesos con `python -B codigo/verificar_pesos.py` desde esta carpeta. Los scripts se probaron con Python 3.12.16, NumPy 2.5.5, OpenCV 5.1.0, SciPy 1.18.1, RapidFuzz 3.14.7 y Pillow 13.0.0 en Windows. Fijar OPENBLAS_NUM_THREADS y OMP_NUM_THREADS a 1.

1. En codigo, ejecutar los siguientes comandos. El primero requiere las carpetas DSBI-master y de Iberoamericano v8 con data.yaml. Busca por huella las 805 entradas evaluables de las particiones. Genera referencias locales y, con la opción indicada, el ZIP privado para el emulador. La variante óptica y el control de simetría funcionan sin los pesos de Lab.

        python -B entradas.py RUTA_DSBI RUTA_IBERO --android
        python -B probar_optica.py refs.json
        python -B simetria.py

2. El entrenamiento es opcional. Para repetirlo en una copia aparte sin sobrescribir los pesos originales, los scripts de preparación y entrenamiento son study.py, train.py y fitib.py, en ese orden. El script ajustar.py reproduce la búsqueda de radio y umbral en 35 caras, con OpenCV en el desarrollo y Pillow en la evaluación. Los archivos dev*.npz, refs.json, rutas.json, externa.zip y los registros de inferencia deben permanecer en el entorno privado. La inferencia original usa el bloqueo de fijado.json. Si el entrenamiento local produce huellas distintas, registrar esa diferencia y tratarlo como una nueva ejecución.
3. El directorio cambios_android se aplica sobre una copia separada del proyecto 1.9.1 con los recursos estables restaurados. Ejecutar python integrar.py RUTA_COPIA_ANDROID desde codigo, con los pesos publicados o con una réplica identificada por separado. La firma de desarrollo y las cachés de Gradle y Chaquopy son locales. La aplicación usa JDK 21, SDK y Build Tools 35, Gradle 8.9, Chaquopy con Python 3.10 y admite x86_64 y arm64-v8a. No se probó un teléfono físico.
4. Para las pruebas en Android se empleó un emulador de solo lectura (puerto 5580, servidor ADB 5038, 6 núcleos, 4608 MB, modo avión, wifi y datos apagados, sin reenvíos inversos). Usar JAVA_HOME, ANDROID_HOME y ANDROID_USER_HOME para el entorno local. Las instrumentaciones se compilan con los build.ps1 en codigo, suite, suite2 y prueba. BRAILLE_TEST_STORE y BRAILLE_TEST_PASS identifican localmente la firma compatible. No guardar claves en el repositorio.
5. Preparar las aplicaciones en el emulador aislado. La instrumentación de la versión estable lee /data/local/tmp/externa191.zip. La de Lab usa /sdcard/Android/data/pe.unmsm.braillescan.experiment191/files/externa191.zip. Copiar a esas rutas el archivo externa.zip solo en el emulador local y ejecutar en PowerShell.

        ./test.ps1 -Install -Log original -Jobs 2 -End 570 -Arms ambos
        ./ensayo.ps1 -Install -Log nuevo1 -Jobs 1 -End 570
        ./usuario.ps1 -Install -Log usuario2 -Jobs 1 -End 570
        python -B metrics.py original
        python -B metrics.py nuevo1
        python -B comprobar_bitmap.py

6. La primera ejecución de la aplicación estable se interrumpió a las 239 entradas con tres trabajadores. Continuó con dos en lotes. unificar.py recoge las respuestas completas de inicial.log y grupoNN.log, conserva la primera por huella y registra las tres repeticiones, todas idénticas. El CSV registro_sesiones documenta el proceso. Para la primera ejecución sin interrupciones se puede omitir la unión.
7. Como comprobación opcional aparte se incluyen scripts de comparación fotográfica, sin resultados de Lab para este control en la presente revisión. Esta prueba usa los 110 archivos del manifiesto histórico, en un archivo verificacion.zip de la misma carpeta privada de Lab. Cada nombre consta del grupo real o sintetica, guion bajo, SHA-256, punto y extensión. Se compara la secuencia braille sin espacios de cada combinación de entrada y modo con el registro histórico de Android 1.9. Las fotografías y las simulaciones ya habían intervenido en el desarrollo del lector fotográfico.

        ./verificar.ps1 -Install -Log fotos01 -Jobs 2 -End 110
        python -B regresion.py HISTORICO_19.log REFERENCIAS_50.json REFERENCIAS_SINTETICAS.jsonl fotos01.log

Las referencias privadas para las fotos contienen sha256_foto y referencia_celdas. Cada línea de la referencia sintética contiene sha256 y referencia_celdas. El registro previo de Android 1.9 identifica el grupo de la imagen. Esta comprobación opcional no requiere publicar secuencias.
