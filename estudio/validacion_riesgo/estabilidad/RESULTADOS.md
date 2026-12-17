# Braille Scan · Evaluación de la alerta de lectura

17 de diciembre de 2026

## Resultado principal

En las 48 páginas de ajuste, el AUROC de la selección anidada pasó de **0,560 a 0,711**. El Brier bajó de 0,194 a 0,160. Se aplicó el mismo criterio de selección y se mantuvieron las particiones. Cambiaron las señales candidatas. El análisis es exploratorio porque las 48 páginas ya se habían estudiado al diseñar esta estrategia.

| Comparación | AUROC | Brier | AURC |
|---|---:|---:|---:|
| Selección anidada anterior, 48 páginas | 0,560 | 0,194 | 0,0354 |
| Selección anidada nueva, 48 páginas | **0,711** | **0,160** | **0,0241** |
| Combinada original en las 50 históricas | 0,904 | 0,128 | 0,0857 |
| Confianza elegida antes en las 48 y aplicada a las 50 | 0,843 | 0,157 | 0,0803 |
| Estabilidad elegida ahora en las 48 y aplicada a las 50 | **0,900** | **0,138** | **0,0739** |

Un AUROC mayor indica que la alerta ordena mejor las páginas según si superan el 5 % de CER. El Brier mide el error cuadrático de las probabilidades. El AURC resume el error de lectura retenido al ir aceptando páginas desde las de menor riesgo. En estos dos últimos indicadores se prefieren valores menores. La alerta ordena páginas. El texto reconocido por el OCR original y su CER permanecen iguales.

## Por qué los dos primeros resultados parecían contradictorios

El 0,904 procede de una regresión concreta, Combinada, aplicada a 50 páginas de usuarios. El 0,560 mide un procedimiento que vuelve a escoger un grupo de variables en 25 rondas y reúne las predicciones de las 48 páginas de ajuste que se habían dejado fuera. Incluso la misma alternativa Combinada obtuvo 0,537 al agregar las predicciones de exclusión de grupo de esas 48 páginas. Los valores corresponden a muestras y procedimientos diferentes.

Las 48 páginas de libros y escritura manual contienen 12 eventos y 36 páginas con CER de hasta el 5 %. Las otras 50 contienen 33 eventos y 17 páginas dentro del 5 %. El AUROC depende de cómo se ordenan los casos de ambos tipos. La diferencia de proporciones por sí sola no explica el cambio. Dos grupos aportan 12 páginas cada uno. Uno contiene cero eventos y el otro cinco. Al reservar cada grupo cambian tanto el conjunto de ajuste como las probabilidades de referencia. Se desconocen los resultados en documentos independientes.

## Procedimiento nuevo

1. Se trabajó en una carpeta con la lista de 48 páginas y se verificó cada imagen por identificador de grupo y archivo antes de abrirla. El evento fue siempre el CER del OCR E6, semilla 42, estrictamente mayor al 5 %.
2. En cada página se comparó la secuencia base con las obtenidas a escalas del 90 % y 110 % y con umbrales de detección de 0,35 y 0,80. Se promediaron las cuatro distancias de Levenshtein divididas por la longitud de la secuencia más larga de cada par, con denominador mínimo de uno. Se calculó también la incertidumbre de los seis puntos. Estas señales no usan la transcripción de referencia.
3. En cada ronda se excluyó un grupo completo. En los otros 24 se compararon Confianza, Estabilidad, Puntos y Mixta mediante exclusión sucesiva de un grupo y Brier medio por página. Se estandarizó y ajustó cada regresión dentro de cada pliegue. El modelo seleccionado en cada ronda se volvió a ajustar con los 24 grupos y predijo el grupo externo.
4. Estabilidad ganó en 23 rondas y Mixta en dos. Entre las 24 páginas de menor riesgo del procedimiento anidado, tres superaron el 5 % de CER, frente a seis con el procedimiento anterior. Al aceptar las 36 de menor riesgo, ambos dejaron pasar seis. No se ha fijado un umbral de aceptación operativa.
5. El ajuste final usó solo las 48 páginas y eligió Estabilidad. Se reprodujeron de forma idéntica los archivos de selección antes de consultar las 50 imágenes para la evaluación histórica. Las probabilidades de esas 50 páginas se calcularon sin modificar parámetros. El archivo del modelo se verificó antes y después mediante SHA-256.

La inestabilidad directa alcanzó un AUROC de 0,880 en las 48 páginas. La regresión de Estabilidad, evaluada como alternativa fija fuera de grupo, alcanzó 0,826. El 0,711 incluye la selección completa de alternativas y es la cifra comparable con 0,560. Se informan por separado para evitar presentar como validación de la selección el mejor resultado de una alternativa.

## Incertidumbre y límites

Se usaron 10 000 remuestreos pareados por grupo con semilla 42, manteniendo las predicciones ya calculadas. El cambio interno de AUROC fue de +0,150, con intervalo percentil del 95 % de −0,140 a +0,298. En las 50 páginas históricas, la diferencia frente a Combinada fue −0,004, con intervalo de −0,075 a +0,071. Ambos intervalos incluyen el cero. No acreditan superioridad ni equivalencia y omiten la variación de repetir el entrenamiento. La sensibilidad al omitir un grupo grande se calculó sobre predicciones fijas.

En las 50 páginas, al conservar las 25 de menor riesgo, Estabilidad dejó pasar 10 páginas con CER superior al 5 % y el CER macro del subconjunto fue 4,60 %. Esa media no garantiza una lectura fiable de cada página. Se realizó un solo pase con los parámetros fijados sobre las fotos históricas, ya conocidas por trabajos anteriores. No fue una evaluación prospectiva.

En la extracción local, el número de cajas de la lectura base coincidió con el registro original en 44 de 48 y en 46 de 50 páginas. En las otras ocho hubo una caja menos por página. Se conservaron los errores originales como objetivo. En una página histórica la lectura base no detectó celdas. El análisis completo conservó la señal de discrepancia entre vistas y la puntuó con riesgo alto. Para una captura nueva sin celdas, el programa de demostración se abstiene. La alerta es experimental y específica de E6. No se ha integrado en Android.

Código, configuración, resultados de cada ronda y huellas están incluidos en el paquete local. La guía de uso es GUIA.md.
