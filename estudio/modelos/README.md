# Pesos y versiones evaluadas

Los pesos y los scripts propios de esta versión se publican con licencia **GNU AGPL 3.0**. El manifiesto indica la procedencia y el SHA-256 de cada archivo. Los detectores YOLOv8 se entrenaron con Ultralytics y sus exportaciones conservan la misma licencia. [Licencia del repositorio](../../LICENSE) · [Condiciones de Ultralytics](https://www.ultralytics.com/license)

| Ruta | Contenido |
|---|---|
| estudio | Detectores y clasificadores de Solo Angelina (V1) y Combinado ajustado (E6) para 42, 123 y 2026, y Combinado compatible (E5) para 42. Incluye el ONNX original del detector E6 con semilla 42. |
| v5 | Checkpoint original y ONNX del detector V5 incluido en la aplicación. |
| android | Paquete exacto de modelos OCR usado por las APK 1.9 y 1.9.1. |
| conversion | Script histórico de exportación, definiciones de redes y comprobación numérica ONNX. |

Los cuadernos del directorio estudio/cuadernos contienen el código de entrenamiento y el flujo de evaluación. Las configuraciones preservan las rutas originales de Colab. Usa los manifiestos y los repositorios de procedencia para reconstruir las entradas. Los recursos de terceros se rigen por sus propios avisos y licencias. [Fuentes y permisos](../licencias/Registro.md)

## Detectores de puntos para escaneos a doble cara

Las tres redes experimentales de Lab se documentan por separado en [Pesos de Lab](../lab_191/codigo/PESOS.md). Sus huellas se conservan en [fijado.json](../lab_191/codigo/fijado.json). El inventario de la aplicación estable 1.9.1 se mantiene sin cambios.
