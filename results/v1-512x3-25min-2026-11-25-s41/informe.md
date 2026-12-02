# Entrenamiento V1 de 25 minutos

La red entrenó desde cero durante 1500.001 segundos de ciclo de aprendizaje y procesó 1,343,182 decisiones. Se conservaron 24 guardados periódicos, además de la política inicial, checkpoints por pasos y el modelo final. Arranque y exportación final suman un tiempo total de 1504.4 segundos.

Arquitectura: actor y crítico separados, tres capas de 512 neuronas, activación Swish/SiLU, 526 observaciones V4 y ocho ramas categóricas (18 logits). El actor tiene 804.370 parámetros y el crítico 795.649: 1.600.019 en total. No usa memoria recurrente.

Se entrenó PPO en CPU nativa, con dos procesos de cuatro arenas, semilla 41, batch 512, buffer 16384 y tres épocas. La mezcla de rivales rota entre chase, edge, random y passive; no se añadió recompensa auxiliar ni se modificó la física. El ejecutable usado es una copia congelada del juego actual, identificada en metadata.json.

## Desempeño contra bots

| Rival | Inicial | Intermedio | Final | Cambio inicial a final |
| --- | --- | --- | --- | --- |
| passive | 0/100 (0.0%) | 0/20 (0.0%) | 2/100 (2.0%) | +2.0 puntos |
| random | 50/100 (50.0%) | 19/20 (95.0%) | 98/100 (98.0%) | +48.0 puntos |
| chase | 15/100 (15.0%) | 7/20 (35.0%) | 25/100 (25.0%) | +10.0 puntos |
| edge | 1/100 (1.0%) | 3/20 (15.0%) | 15/100 (15.0%) | +14.0 puntos |

El checkpoint intermedio corresponde a 12.00 minutos y 666,978 decisiones. La media simple de victorias sobre los cuatro rivales pasó de 16.5% a 35.0%. Esta media da el mismo peso a cada rival.

Las evaluaciones usan pesos congelados, muestreo estocástico, semilla base 9001 y cuatro arenas. Inicial y final tienen 100 partidas por rival; la evaluación intermedia tiene 20 por rival y mayor incertidumbre. Se verificaron los resultados contra los eventos del reglamento; agotar el tiempo se cuenta por separado y no como victoria. Los intervalos de Wilson se muestran en las gráficas y los CSV.

## Lectura de las gráficas

training-curves.png muestra recompensa media, victorias y cierres por tiempo durante entrenamiento mixto, duración simulada de rondas y experiencias acumuladas. Las líneas tenues son los datos registrados y las gruesas una media móvil de tres intervalos. Un cambio en la recompensa de entrenamiento no sustituye la evaluación contra rivales fijos.

combat-results.png compara victorias antes y después y desglosa victorias, derrotas, empates y cierres por tiempo del modelo final. checkpoint-combat.png muestra las tres evaluaciones sobre el tiempo real de aprendizaje; las líneas unen únicamente los puntos medidos. No se supone que la mejora sea monótona.

El experimento cubre una sola semilla de entrenamiento y la arena sin ventilador. Cambiaron arquitectura, observaciones, física y mezcla de rivales respecto de los pilotos anteriores, así que estos resultados no aíslan el efecto de aumentar neuronas y no deben compararse directamente con las tasas históricas V3. Para comprobar robustez conviene repetir con más semillas y variaciones del entorno.

## Archivos y continuación

El modelo final es v1-512x3/GangFightFighterV4.onnx. El checkpoint completo v1-512x3/GangFightFighterV4/checkpoint.pt conserva actor, crítico, optimizador y contador de pasos; se puede continuar con resume.sh. Los checkpoints iniciales parciales se destinan a evaluación. Los logs, configuración, huellas del código, TensorBoard, CSV y resultados por ronda se conservaron en esta carpeta.

## Interpretación del resultado

La mejora más clara en victorias está frente a random: de 50% a 98%. Sin embargo, solo 9 de sus 98 victorias finales incluyen una expulsión atribuida al luchador neuronal por el reglamento; esa tasa de victorias refleja en gran medida supervivencia ante errores del rival y no demuestra por sí sola dominio del combate. También suben las victorias medidas frente a chase (15% a 25%) y edge (1% a 15%), aunque el modelo sigue perdiendo la mayoría de las partidas contra ambos. Frente al muñeco solo gana 2% y agota el tiempo en 68% de las partidas: la supervivencia todavía se convierte pocas veces en expulsión.

Las métricas de entrenamiento muestran progreso sobre todo en los primeros minutos, seguido de oscilaciones y estancamiento. El checkpoint intermedio tiene solo 20 partidas por rival; su 35% contra chase frente al 25% final no basta por sí solo para afirmar una regresión.

El siguiente experimento debería trabajar el acercamiento y la conversión de agarres/contactos en expulsiones, y seleccionar checkpoints con semillas de validación separadas. No aumentaría otra vez el tamaño de la red basándome solo en esta corrida. El checkpoint completo está preparado para continuar, pero más tiempo con el mismo perfil no garantiza superar el estancamiento.
