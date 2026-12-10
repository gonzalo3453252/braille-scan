# Reproducción del material del artículo

Instala las dependencias de requirements.txt. Ejecuta desde esta carpeta:

    python generar_material.py --out salida

El programa recalcula los contrastes pareados, el diagnóstico y la tabla por semillas a partir de los conteos archivados. Usa seudónimos para las páginas y grupos de Angelina y DSBI y preserva las correspondencias y el orden. Las tablas Markdown reproducen los valores publicados. Los valores de la literatura, la selección de fuentes y las verificaciones históricas de Android proceden de las respectivas tablas de origen.

Las figuras 2, 3, 5, 6 y 9 se reconstruyen con los datos numéricos. Para generar la figura 7, agrega --dataset RUTA_AL_ZIP. El programa comprueba los SHA-256 de ambas entradas y la distancia de edición antes de dibujarlas. [Dataset de Zenodo](https://doi.org/10.5281/zenodo.25067034)

Los compuestos de las figuras 1, 4 y 8 se recuperan con --paneles-locales RUTA_AL_DOCX. Este parámetro extrae los paneles desde el Word local del autor y conserva sus cajas y recortes. Las fotografías se obtienen de los repositorios de origen.
