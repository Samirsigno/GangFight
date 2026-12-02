# Resultados de IA conservados

Copia de los experimentos y verificaciones disponibles al 25 de noviembre de 2026. Incluye configuraciones, métricas, eventos de TensorBoard, registros, checkpoints de PyTorch (`.pt`) y políticas exportadas (`.onnx`).

| Ruta | Contenido |
| --- | --- |
| `benchmark-*` | Barridos de arquitectura, procesos, arenas y velocidad de entrenamiento; análisis y hashes del código medido. |
| `pilot-100k/` | Piloto de 100.000 pasos y evaluaciones contra rivales. |
| `pilot-1000s/` | Piloto de 1000 segundos y comparación con el control de 100.000 pasos. |
| `observations-v4-integration/` | Entrenamiento de integración con 526 observaciones V4, checkpoints y ONNX. |
| `physics-observations-check-2026-11-25/` | Verificación de entradas físicas V4, observaciones capturadas y comprobaciones del simulador. |
| `validation/` y `onnx-validation.json` | Evidencia de validación del simulador y de exportación de modelos. |

Los modelos históricos V3 tienen 86 entradas y no son compatibles con la interfaz actual de 526 entradas. Los modelos son experimentales; los informes de `training/benchmarks/` explican sus resultados y límites. El juego no instala automáticamente ninguna de estas políticas como campeona. Para probar un ONNX V4, sigue las instrucciones del README principal.

Los resultados existentes se añadieron expresamente a Git. `.gitignore` mantiene excluidas las nuevas salidas de `results/`; para conservar una corrida nueva, revisa sus archivos y añádela con `git add -f results/ID`. Los archivos ya versionados siguen registrando sus cambios normalmente.

## Avances V1 añadidos el 29 de noviembre de 2026

Se conservan los informes, métricas, gráficas, registros y eventos de las corridas locales `v1-512x3-25min-2026-11-25-s41`, `v1-512x3-continuacion-68min-2026-11-25-s41`, `v1-pasos-2-y-3-2026-11-26-s41` y `bots-jugables-2026-11-26`. Se incluyen sus checkpoints finales completos, la política inicial y el checkpoint intermedio utilizado por el análisis de 25 minutos. Los ONNX jugables están en `Assets/GangFight/Resources/Policies/V4/`.

Para evitar subir aproximadamente 2 GB de copias intermedias, los otros checkpoints por pasos y exportaciones ONNX históricas de estas corridas permanecen en esta máquina. El [manifiesto de la copia](local-v1-snapshot-2026-11-29.json) enumera los 180 archivos de modelos intermedios omitidos y los hashes de las dos políticas jugables. Las compilaciones congeladas referenciadas por los experimentos también son locales y siguen excluidas por `.gitignore`. Las métricas guardadas pertenecen a esas versiones históricas; no son una evaluación de la integración actual ni de los nuevos escenarios.

## Evaluación parcial de OZY_NN del 30 de noviembre de 2026

Se completaron **1.048 de 2.544 duelos previstos** en 53 combinaciones de arena y rival. La evaluación se detuvo y quedaron cancelados 1.496 duelos. Se usó la compilación macOS de `45054ad` con pesos congelados, rondas de hasta 45 segundos simulados y multiplicador de lanzamiento 1,2. Los resultados preceden a la renovación de los escenarios y a la incorporación de la Plaza Roja del ITAM en el PR #3.

- En la plataforma clásica, OZY_NN quedó **10–10** contra MiniZero v3 y **5–5** contra la V1 especializada, con otros diez duelos por tiempo en este último cruce. Ganó 20/20 contra la LSTM experimental, con 19 caídas propias de la LSTM.
- Para comparar mapas se usaron 18 duelos emparejados por condición, con nueve semillas y ambos lados de salida. Frente a los mismos cuatro rivales, OZY_NN ganó **50/72** en Trajineras y **27/72** en Barranca. En Barranca sus 45 derrotas se registraron como caídas propias. Algunas semillas repitieron el resultado y la duración por lado, así que los recuentos describen las condiciones observadas.
- En la plataforma fácil, con semitamaño de 3,8 m y separación inicial de 1,5 m, la proporción de victorias frente a los cuatro rivales comunes fue **38/72** tanto allí como en la plataforma clásica. Las expulsiones atribuidas a OZY_NN subieron de **21 a 33** y los cierres por tiempo bajaron de **10 a cero**.

El [CSV por condición](duelos-ozy-nn-2026-11-30/resultados-parciales.csv) conserva los conteos completos y el subconjunto emparejado. El [resumen estructurado](duelos-ozy-nn-2026-11-30/resumen-parcial.json) reúne las semillas, los agregados por escenario y las referencias a los 11 resultados terminales recuperados de la bitácora local al detener la corrida.
