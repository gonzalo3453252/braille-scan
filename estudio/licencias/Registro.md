# Licencias y fuentes de Braille Scan

Consulta realizada el 10 de diciembre de 2026. Los archivos TXT adjuntos son los textos completos de los editores de cada licencia. Cada licencia se aplica al material indicado por su titular.

| Recurso | Licencia declarada y alcance | Uso en la entrega | Fuente |
|---|---|---|---|
| Angelina Braille Images Dataset v1.1, Ilya G. Ovodov | El repositorio y el README no declaran licencia para fotos ni anotaciones. El subconjunto `uploaded` proviene de usuarios del servicio. | Cita, enlace, SHA-256 y resultados numéricos de las 50 páginas. La redistribución de originales queda pendiente de permiso explícito. | [Repositorio y descripción](https://github.com/IlyaOvodov/AngelinaDataset) · [Artículo](https://openaccess.thecvf.com/content/ICCV2021W/ACVR/html/Ovodov_Optical_Braille_Recognition_Using_Object_Detection_Neural_Network_ICCVW_2021_paper.html) |
| DSBI, Ting Li et al. | El repositorio original y el README no declaran licencia para sus archivos. | Cita y enlace al origen. Solicitar al autor permiso si se necesita volver a alojar los datos. | [Repositorio original](https://github.com/yeluo1994/DSBI) · [Artículo](https://arxiv.org/abs/1811.10893) |
| BrailleLens, `Annotated_braille_page_dataset`, DSEP_BrailleLens | **CC BY 4.0** en la ficha oficial. La descripción de 12 páginas cingalesas fotografiadas con dos iluminaciones coincide con la del manuscrito. | Citar la ficha para el antecedente V5. Las 22 capturas usadas quedan pendientes de cotejo por archivo con la copia histórica. | [Ficha oficial y licencia](https://huggingface.co/datasets/BrailleLens/Annotated_braille_page_dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) |
| Braille-Iberoamericano Dataset, Edwin Hurtado, exportación local v8 | **ODbL 1.0** en el README de la exportación y en Roboflow. La licencia cubre la base de datos. La sección 2.4 remite a los derechos de cada contenido, incluidos los de las imágenes. | Cita y resultados de la auditoría; la copia de datos queda fuera del depósito preparado. El origen de seis recortes de `foto_47` sigue sin confirmarse. | [Registro de Roboflow](https://universe.roboflow.com/edwin-hurtado/braille-iberoamericano-dataset) · [ODbL 1.0, sección 2.4](https://opendatacommons.org/licenses/odbl/1-0/#relationship-to-contents-in-the-database) |
| Dataset Multi Braille Characters v1, Made Ayu Dusea Widyadara | **CC BY 4.0**. DOI 10.17632/s4pmywvwbc.1. | Citar y obtener del depósito original. | [Mendeley Data](https://doi.org/10.17632/s4pmywvwbc.1) |
| Arabic Braille, braille sight, exportación local v5 | **CC BY 4.0**, confirmada en la ficha y en el README local. | Citar y obtener del autor. | [Registro de Roboflow](https://universe.roboflow.com/braille-sight-s6rpk/arabic-braille) |
| Coreano, `p12_accessible_formats_archive_v1.0.0`, Ji Sun Hong y Yuyong Kim | **CC BY 4.0** en `LICENSE-DATA.txt` para los datos, resultados y figuras de ese archivo. El código propio de la fuente declara MIT por separado. | Conservar la atribución de ambos autores y citar el paquete cuando se use. Aviso original adjunto. | `Coreano-LICENSE-DATA.txt`, copia del archivo de la distribución local |
| FLORES+, Open Language Data Initiative | **CC BY-SA 4.0** en la ficha del conjunto y el README local. | Citar y descargar desde la fuente. Su plataforma solicita aceptar las condiciones de acceso del benchmark. | [Ficha original](https://huggingface.co/datasets/openlanguagedata/flores_plus) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode) |
| Capturas sintéticas reservadas de Braille Scan | Licencia propia pendiente de aprobación. Se propone CC BY 4.0 tras confirmar la procedencia de los textos de entrada. | 104 imágenes y anotaciones preparadas en borrador. | Generadores incluidos en el código del estudio y manifiesto SHA-256 del paquete |
| Datos amháricos, corpus chino de texto, caracteres chinos en escena natural e inglés en copias locales | La licencia exacta de las ediciones de estas copias requiere una identificación adicional antes de redistribución. | Los originales quedan fuera del paquete. | Inventario de la carpeta local `01_Datasets` |

### Aplicación y pesos

- Ultralytics declara AGPL-3.0 como licencia por defecto de sus modelos YOLO, incluidos los pesos `best.pt` obtenidos por entrenamiento. El inventario privado identifica los pesos locales. Confirma las condiciones aplicables al checkpoint inicial, al código y a los binarios antes de publicar un modelo o una APK en una release. [Condiciones de Ultralytics sobre pesos entrenados](https://docs.ultralytics.com/modes/train/#what-license-applies-to-a-model-i-train-on-my-own-dataset) · [Texto GNU AGPL 3.0](https://www.gnu.org/licenses/agpl-3.0.html)
- Para Denis, la ficha de Piper identifica **CC0 1.0** para las grabaciones del corpus. Los avisos originales de las voces y del motor se conservaron en la fuente Android. [Ficha publicada por Piper Voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/denis/medium) · [Texto oficial CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode)

### Textos legales adjuntos

| Archivo | Texto descargado |
|---|---|
| `ODbL-1.0.txt` | [Open Data Commons](https://opendatacommons.org/licenses/odbl/odbl-10.txt) |
| `CC-BY-4.0.txt` | [Creative Commons](https://creativecommons.org/licenses/by/4.0/legalcode.txt) |
| `CC-BY-SA-4.0.txt` | [Creative Commons](https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt) |
| `CC0-1.0.txt` | [Creative Commons](https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt) |
| `AGPL-3.0.txt` | [GNU](https://www.gnu.org/licenses/agpl-3.0.txt) |
