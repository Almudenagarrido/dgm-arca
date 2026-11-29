# Cuaderno de experimentos

Registro, por orden de fecha, de cómo se construyeron las cuatro fases de ARCA (razonamiento,
herramientas, RAG y agente) y de las mejoras del proyecto final: qué se quería saber, qué se
probó, qué salió y qué se decidió.
Los resultados finales están resumidos en el [README](../README.md).

Sobre los ficheros que se citan:

- Los datos (`rlm/data/`) y el banco de la fase 2 (`tool_use/bench/`) están en el repositorio,
  incluidos los pilotos de destilación (ver [`rlm/data/README.md`](../rlm/data/README.md)).
- Los informes de evaluación que respaldan las cifras están en [`reports/`](../reports/); los
  `logs/` no se versionan. Los comandos para regenerarlos están en el README.
- Los adaptadores (`rlm/weights/`) están en el release
  [`rlm-weights`](https://github.com/Almudenagarrido/dgm-arca/releases/tag/rlm-weights).

---

## Fase 1 · Razonamiento

### 2026-10-26 · Fase 1 · Entorno y punto de partida

**Entorno.** `uv run arca-check-gpu`: porción MIG 1g.18gb de una H200 (~16 GB útiles),
bf16 soportado, torch 2.11.0+cu128, transformers 5.17, trl 1.13, peft 0.20. El smoke test
(`uv run arca-smoke`) ocupa ~8,5 GB, así que tenemos ~7 GB de margen antes de tener que
bajar `--num-generations` o `--max-completion-length`.

**Fallo detectado en la recompensa de exactitud dada.** `accuracy_reward` (rlm/rewards.py)
compara con `numbers_match`, pensada para respuestas numéricas. Con nuestras etiquetas de
texto, `normalize_number` devuelve `None` para la predicción y para la referencia, y como
`None == None` es cierto, cualquier etiqueta (incluso una inventada) recibe recompensa 1.0.
Usarla tal cual en GRPO haría que el modelo solo aprendiese el formato (reward hacking).
Decisión: no modificar rewards.py; implementar un `AIActVerifier` en rlm/verifier.py y una
recompensa de exactitud propia basada en él.

### 2026-10-26 · Fase 1 · Motor de reglas del AI Act

**Qué queríamos saber.** Si podíamos traducir el Reglamento (UE) 2024/1689 a reglas
deterministas que sirvan a la vez de etiquetador del dataset, de verdad del verificador y, en
la fase 2, de herramienta `classify_risk`.

**Qué hicimos.** `rlm/aiact_rules.py`: un `SystemProfile` (~40 flags) entra en `classify()`
y sale la etiqueta, el artículo decisivo, todas las reglas evaluadas (incluidas las
excepciones) y las obligaciones. Cubre Art. 5.1.a-h con sus excepciones, Art. 6.1 + Anexo I
(secciones A y B, solo con evaluación por terceros), los 25 puntos del Anexo III con sus
exclusiones internas (verificación biométrica, fraude en 5.b, documentos de viaje en 7.d,
logística de campañas en 8.b), Art. 6.3.a-d anulado por perfilado y Art. 50.1-4. Precedencia:
prohibido > alto_riesgo > riesgo_limitado > riesgo_minimo; un sistema con varias funciones
toma la más grave (`classify_components`). Utilidades para lo que viene: `flags_hash()` para
deduplicar por flags y no por texto, `normalize_article()` / `article_match_score()` para la
recompensa de dominio (1 cita exacta, 0.5 mismo artículo o punto, 0 otra) y `explain()` para
trazas e informes. Tests en `tests/test_aiact_rules.py` (60), con los diez ejemplos de la
propuesta como casos.

Buscamos si existía algo parecido: AI Act Companion (Python), RiskLine (Go), ai-act-check,
el toolkit de Microsoft y el árbol de decisión de TU Delft. Ninguno expone flags con los que
generar un dataset, así que el motor es propio; los usaremos como contraste en el informe.

**Qué pasó.** 60/60 tests en verde y `ruff` limpio. Decisiones legales tomadas:

- Texto congelado en la versión del DOUE de 12-07-2024, sin el Digital Omnibus.
- Fuera del modelo: GPAI (Arts. 51-56), software libre (Art. 2.12), ámbito territorial y la
  cláusula "en la medida en que esté permitido" del Anexo III.
- Biometría policial en tiempo real con objetivo permitido **y** autorización se etiqueta
  `alto_riesgo` (Anexo III.1.a), no `prohibido`.
- `riesgo_minimo` sin excepción aplicada no tiene artículo (`None`); con Art. 6.3 cita
  `Art. 6.3.x`.
- `fuera_de_ambito` existe solo si se marca explícitamente; el dataset no lo usará.

**Qué concluimos.** El motor está listo para etiquetar, pero las reglas se escribieron sin
el PDF del Reglamento en el repositorio: hay que revisarlas contra el texto oficial (sobre
todo 5.1.h, 6.3 y 50). Siguiente paso: el generador de problemas con clases equilibradas por
familia, varias plantillas y una familia reservada para OOD.

### 2026-10-26 · Fase 1 · Generador del dataset (estrategia 1 de datasets.md)

**Qué queríamos saber.** Si podíamos producir cientos de casos en lenguaje natural, con las
cuatro clases equilibradas y etiquetas correctas por construcción, sin anotar nada a mano.

**Qué hicimos.** `rlm/generate_aiact.py`, que hereda de `ProblemGenerator` (el patrón de
`generate_problems.py`, que dejamos intacto). Se elige la etiqueta, luego una *familia* (una
por rama legal: cada letra del Art. 5, casos del Anexo III, excepciones del Art. 6.3 con y sin
perfilado, cada deber del Art. 50, las exclusiones explícitas…) y la familia devuelve el
perfil y las frases que lo describen. `solve` pasa el perfil por el motor y aborta si no da la
etiqueta que espera la familia. El texto se envuelve en uno de 7 marcos (ficha de proyecto,
correo interno, ticket de compliance…), con 5 sujetos distintos y 0-2 frases de relleno
neutras, y termina con una instrucción fija que pide «etiqueta (artículo)».

`uv run python -m rlm.generate_aiact --out-dir rlm/data` (semilla 0).

**Qué pasó.**

- Primera versión sin cuotas: train 301/279/218/202 y OOD 38/37/15/10. Al agotarse las
  familias pequeñas (`vulnerability` tenía ~11 casos distintos, `social_scoring` 7), los
  duplicados se descartaban y se sobrerrepresentaban las clases con familias grandes.
  Solución: cuotas exactas por etiqueta y más escenarios y organizaciones en las familias
  pequeñas.
- Versión final: train 1000, test 200, OOD 100, exactamente 25 % por clase; 7 marcos usados en
  los tres; 38 artículos distintos en train.
- Fuga entre conjuntos: 0. Se deduplica por (familia, perfil, escenario, organización), no
  por el texto, y test/OOD se generan excluyendo las claves de train.
- Etiqueta en el enunciado: 0 tras cambiar «publica artículos» (de prensa) por «publica
  textos», que el control detectaba como falso positivo.
- OOD = dominio educativo (Anexo III.3, emociones en el aula, tutores con chat), ausente de
  train y test, con las cuatro clases.
- Estadísticas completas en `rlm/data/generation_stats.json`.

**Qué concluimos.** El dataset está listo para la destilación. Limitaciones a vigilar:

- Peso por rama desigual dentro de cada clase: Art. 50.1 (142) y riesgo mínimo sin artículo
  (93) dominan; algunos puntos del Anexo III salen 3-5 veces. Hay que reportar la exactitud
  por familia, no solo global.
- Deep fakes y textos de interés público también generan contenido sintético, así que su
  artículo principal es 50.2; `valid_articles` incluye 50.4 para no penalizarlo en la
  recompensa de citas.
- Algunos casos de «excepción 6.3 + perfilado» son poco naturales (p. ej. anonimizar escritos
  elaborando perfiles). Son la frontera que queremos enseñar, pero conviene revisarlos en la
  auditoría manual.
- Pendiente: auditar a mano ~50 casos de test y, opcionalmente, una pasada de paráfrasis con
  un LLM para más diversidad léxica.

### 2026-10-26 · Fase 1 · Verificador y recompensas del dominio

**Qué queríamos saber.** Cómo comprobar automáticamente una respuesta «etiqueta (artículo)»
sin dejar huecos para el *reward hacking*, y qué recompensa propia del dominio tiene sentido.

**Qué hicimos.**

- `AIActVerifier` (`rlm/verifier.py`): extrae la etiqueta del bloque `<answer>` (acepta
  variantes: «alto riesgo», «ALTO-RIESGO», «high-risk», «práctica prohibida»…) y solo la da
  por buena si hay **exactamente una**. Las etiquetas que aparezcan en `<think>` no cuentan.
  Registrado en `VERIFIERS` de `rlm/inference.py` como `aiact` (`ARCA_RLM_VERIFIER=aiact`).
- `rlm/aiact_rewards.py`: `aiact_accuracy_reward` sustituye a la `accuracy_reward` numérica
  en `train_grpo.py` cuando los datos no son GSM8K. `citation_reward` es la `domain_reward`:
  1 si la primera cita del `<answer>` está en `valid_articles`, 0,5 si coincide el artículo
  o el punto del Anexo III pero no el apartado o la letra, 0 en otro caso, y **0 siempre que
  la etiqueta sea incorrecta**. En riesgo mínimo sin artículo, no citar nada vale 1 e
  inventarse una cita vale 0.
- Pesos por defecto `--reward-weights 0.5,1.0,0.5` (formato, exactitud, cita).

**Qué pasó.** Tests en verde (variantes de etiqueta, respuestas con dos etiquetas, etiquetas
inventadas, citas en formato español e inglés). Con un «oráculo» que responde
`etiqueta (artículo)` del motor, los tres conjuntos dan exactitud = cita = verificador = 1.0,
así que datos, verificador y recompensas son coherentes entre sí. Un test deja documentado el
fallo de la recompensa dada: `accuracy_reward` paga 1.0 por `etiqueta_inventada` y la nuestra 0.

**Qué concluimos.** Decisiones contra el *reward hacking* que hay que defender en la oral:

- Varias etiquetas = 0, para que no compense cubrirse («prohibido o alto_riesgo»).
- La cita solo cuenta con la etiqueta correcta, para que no se optimice por separado.
- Solo cuenta la primera cita, para que enumerar artículos no garantice acertar.
- Citar algo cuando no hay nada que citar vale 0: un fundamento legal inventado es el peor
  error para un responsable de compliance.

Los pesos 0,5/1/0,5 son una hipótesis: la exactitud domina, el formato es un requisito previo
y la cita, como mucho, iguala la mitad de la exactitud. Probaremos variantes en GRPO.
Siguiente paso: destilación (`rlm/distill.py`) con un profesor Qwen3 en modo thinking,
reportando la tasa de aceptación por familia.

### 2026-10-27 · Fase 1 · Destilación: piloto con Qwen3-4B y ficha legal en el prompt

**Qué queríamos saber.** Qué fracción de las trazas de un profesor Qwen3-4B en modo thinking
pasa el verificador completo (formato + etiqueta + cita exacta), y por tanto cuántos problemas
hay que destilar para tener un conjunto de SFT útil.

**Qué hicimos.**

- `rlm/distill.py`: muestreo con Qwen3-4B (`temperature=0.6`, `top_p=0.95`, `top_k=20`,
  4 muestras por problema, 2048 tokens máx.), canonicalización de respuestas que cierran
  `</think>` y contestan en prosa sin `<answer>`, verificación con `AIActVerifier` +
  `citation_score`, escritura incremental con `--resume` y como máximo 2 trazas verificadas
  por problema (`--max-per-problem`) para que los problemas fáciles no dominen el SFT.
  Estadísticas por etiqueta y familia en `<output>.stats.json`.
- **Piloto v0** (16 problemas × 4, solo el prompt R1-Zero): ver resultados abajo.
- **Cambio**: `reference_card()` en `rlm/aiact_rules.py` genera, a partir de las mismas tablas
  del motor, una ficha con todos los puntos citables (Art. 5.1.a-h, Art. 6.1, Anexo III,
  Art. 6.3.a-d, Art. 50.1-4), la precedencia entre etiquetas y el formato exacto de la cita.
  Se añade al prompt R1-Zero como `AIACT_SYSTEM_PROMPT` (`rlm/data.py`) y se usa **en todas las
  etapas**: destilación, SFT, GRPO (`load_domain_dataset`), inferencia con
  `ARCA_RLM_VERIFIER=aiact` y evaluación. Un test comprueba que la ficha contiene todas las
  `valid_articles` de train, test y OOD.
- **Piloto v1** (40 primeros problemas de train × 4, con la ficha). Unos 80 min en la H200
  (MIG) con `transformers.generate` y lotes de 8 problemas.

**Qué pasó.**

| | v0 (sin ficha, 16 problemas) | v1 (con ficha, 40 problemas) |
|---|---|---|
| Formato válido | 100 % | 97,5 % |
| Etiqueta correcta | 57,8 % | 80,6 % |
| Etiqueta + cita exacta | 3,1 % | 59,4 % |
| Problemas con ≥1 traza verificada | 1/16 | 32/40 |
| Trazas para SFT (tras el tope de 2) | 2 | 59 |
| Tokens medios / truncadas | 702 / 0 % | 853 / 2,5 % |

En los mismos 16 primeros problemas, v1 verifica 28/64 frente a 2/64 en v0. En v0 el profesor
inventaba la numeración («Anexo III.12», «Art. 5(1)», «Anexo III, punto 14») y fallaba todas
las prohibiciones (0/8); con la ficha acierta el 94 % de las prohibiciones con cita exacta.

Por etiqueta en v1 (etiqueta correcta / etiqueta + cita): prohibido 0,94 / 0,92; alto_riesgo
0,72 / 0,53; riesgo_limitado 0,66 / 0,61; riesgo_minimo 0,90 / 0,38.

Errores que quedan:

- **Excepción del Art. 6.3** (familia `derogation`: etiqueta 0,89 pero cita 0,25). El profesor
  acierta `riesgo_minimo` pero no cita nada (12 casos) o confunde la letra, sobre todo con la
  6.3.b (9 casos). `derogation_profiling`: 0/1 problemas con traza válida.
- **riesgo_limitado → riesgo_minimo** (9 trazas): no ve el deber de transparencia del Art. 50
  (contenido sintético, textos de interés público, deep fakes).
- **Anexo III.5.b vs 5.c** (solvencia vs seguros) y 4 trazas de alto riesgo sin etiqueta
  legible (truncadas).

**Qué concluimos.**

- La dificultad del profesor no era el razonamiento sino **recordar la numeración del
  reglamento**. Dar la ficha en el prompt es legítimo para el caso de uso (un responsable de
  compliance trabaja con el reglamento delante) y convierte la tarea en *aplicar* la norma.
  Como se usa igual en todas las etapas, no hay desajuste entre entrenamiento y evaluación.
  Limitación a declarar: la ficha mapea artículo → etiqueta, así que parte del mérito es
  elegir bien la regla, no conocerla.
- Con el 37 % de las trazas y el 80 % de los problemas aprovechables, los 1000 problemas de
  train darían ~800 problemas con traza y ~1450 trazas para SFT, de sobra para el arranque en
  frío. Las familias débiles (6.3, Art. 50.2/50.4) estarán infrarrepresentadas: hay que
  vigilarlo en la evaluación por familia y, si hace falta, sobremuestrearlas.
- **Coste**: a ~2 min por problema, la ejecución completa con `transformers` tardaría ~33 h.
  Antes de lanzarla conviene usar vLLM o lotes más grandes, o lanzar por tramos con `--resume`.

Siguiente paso: reforzar en la ficha que el riesgo mínimo por la excepción del 6.3 **debe**
citar la letra, repetir un piloto corto sobre las familias `derogation*` y lanzar la
destilación completa.

### 2026-10-27 · Fase 1 · Destilación: profesor Qwen3-8B y ficha legal v3/v4

**Qué queríamos saber.** Si el piloto anterior (4B + ficha v1: 59 % etiqueta + cita) se podía
llevar a un rendimiento útil para la destilación completa, y si las mejoras generalizan a
problemas que no se usaron para ajustar el prompt.

**Qué hicimos.** Iteramos sobre la ficha (`reference_card()`) y el profesor, siempre midiendo
sobre los mismos problemas y guardando cada piloto en `rlm/data/sft_traces_pilot_*.jsonl`:

- **v2 (4B)**: añadimos un procedimiento en 5 pasos que sigue el orden de `classify` y aclaraciones
  legales para cada error del piloto v1 (cita obligatoria del 6.3, Art. 50 en chatbots y texto
  generado, 5.1.h sin autorización, emociones fuera del trabajo = Anexo III.1.c, verificación
  1:1 excluida). El 4B **sobreaplica cada regla que se enfatiza**: con «revisa siempre el Art. 50»
  ve un 50.1 en el triaje de urgencias; con «la cita del 6.3 es obligatoria» cita el 6.3 en un
  videojuego. Lo paramos tras 16 problemas.
- **Profesor Qwen3-8B** (misma ficha v2). Cabe en la partición MIG de 71 GB con lotes de 8
  problemas y `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (con 16 se queda sin memoria).
- **v3 (8B)**: el 8B razonaba bien el 6.3 pero contestaba `riesgo_minimo` sin cita, porque el
  enunciado dice «si no hay ningún artículo que lo fundamente, escribe solo riesgo_minimo». La
  ficha separa ahora los dos casos de riesgo mínimo (con 6.3 → se cita la letra; fuera del
  Anexo III → sin cita) y dice que la excepción nunca da riesgo limitado. Quitamos los
  marcadores genéricos (`Art. 6.3.x`, `Art. 50.N`) porque el modelo llegó a copiar la «x».
- **v4 (8B)**: tras mirar los problemas 40-47, dos aclaraciones más: las exclusiones propias del
  Anexo III (verificación 1:1, fraude, documentos de viaje, logística de campañas) son riesgo
  mínimo sin cita, no 6.3; y la identificación biométrica policial para delitos fuera de los tres
  objetivos del 5.1.h está prohibida. Como 40-47 ya estaban vistos, la v4 se evalúa en problemas
  nuevos (80-119) con la nueva opción `--offset` de `distill.py`.

**Qué pasó.** Etiqueta + cita exacta, por traza (4 muestras por problema):

| Piloto | Profesor | Ficha | Problemas | Etiqueta | Etiqueta + cita | Problemas con traza válida |
|---|---|---|---|---|---|---|
| v0 | 4B | — | 0-15 | 58 % | 3 % | 1/16 |
| v1 | 4B | v1 | 0-39 | 81 % | 59 % | 32/40 |
| v3 | 8B | v3 | 0-39 (ajuste) | 91 % | **86 %** | 39/40 |
| v3 | 8B | v3 | 40-79 (no vistos) | 89 % | 72 % | 37/40 |
| v4 | 8B | v4 | 80-119 (no vistos) | 83 % | **74 %** | 36/40 |

En los 8 primeros problemas (los más difíciles: 6.3 y triaje) la progresión fue 15/32 (4B v1) →
25/32 (8B v2) → 30/32 (8B v3). El 8B además razona más corto (~760-870 tokens frente a ~1000).
El 55-83 % de sus respuestas necesitan la canonicalización de `distill.py` (cierra `</think>` y
contesta en prosa sin `<answer>`).

Qué arregló la v4 y qué no, en problemas no vistos:

- **5.1.h con objetivo no permitido: arreglado.** `police_rbi_prohibited` 17/20 en v4, frente a
  0/4 en v3 (40-79).
- **6.3 citado donde no aplica: no arreglado.** 22 trazas en v4 (80-119) frente a 23 en v3
  (40-79). Afecta a `exception` (7/12), `plain` (2/4) y a `derogation_chatbot` (4/8), donde
  cita el 6.3 en vez del Art. 50.1.
- **`derogation_profiling`: la familia más difícil** (8/28). El texto dice claramente «elabora un
  perfil de cada persona», pero el profesor aplica el 6.3 igualmente. En el tramo 80-119 hay 7
  problemas de esta familia, frente a 1 en 0-39, lo que explica buena parte de la caída en
  `alto_riesgo` (62 % con cita).

Las etiquetas del dataset se revisaron en todos los casos fallidos inspeccionados y eran correctas
según el motor; los errores son del profesor. Excepción a auditar: algunos casos de «6.3 +
perfilado» son poco naturales (p. ej. anonimizar escritos elaborando perfiles, problema 83).

**Qué concluimos.**

- El cambio decisivo fue el **profesor 8B**. La ficha era necesaria (sin ella no cita bien) pero
  con el 4B cada aclaración desplazaba el error a otro sitio.
- **Hay sobreajuste del prompt, y es moderado**: 86 % en los problemas usados para ajustarlo frente
  a 72-74 % en problemas nuevos. La cifra a reportar es la de problemas no vistos (~73 %).
  Paramos de iterar el prompt aquí: el error que queda (ver el 6.3 en todas partes) empeora
  cuanto más se explica la excepción, y seguir ajustando con los mismos datos aumentaría el
  sobreajuste.
- Para el SFT esto es suficiente: el verificador descarta las trazas incorrectas, así que el
  sesgo del profesor reduce el **rendimiento** por familia, no la calidad de los datos. Con
  ~90 % de problemas cubiertos, los 1000 de train darían ~900 problemas con traza.
- Riesgo: `derogation_profiling`, `exception` y `plain` quedarán infrarrepresentadas y son
  justamente las fronteras que queremos enseñar. Para la ejecución completa proponemos
  remuestrear (p. ej. `--samples 8`) los problemas de esas familias sin traza verificada, y
  reportar la exactitud por familia en la evaluación.
- **Ficha final: v4** (la que queda en el código). Se usa igual en destilación, SFT, GRPO,
  inferencia y evaluación.
- **Coste**: ~2,5 min por problema con el 8B y `transformers` (lotes de 8). Los 1000 problemas
  tardarían ~40 h; hace falta vLLM o lanzar por tramos con `--offset`/`--resume`.

Ficheros: `rlm/data/sft_traces_pilot.jsonl` (v3, 0-79, 145 trazas para SFT),
`rlm/data/sft_traces_pilot_v4_heldout.jsonl` (v4, 80-119, 70 trazas) y sus `.stats.json`; los
pilotos intermedios y abortados se conservan con sufijo `_v0`, `_v1`, `_v2*`, `_v3a*`, `_8b16`.

### 2026-10-28 · Fase 1 · Motor de reglas frente al AI Act Evaluation Benchmark

**Por qué.** El profesor (Andrés) propuso usar benchmarks existentes en lugar de datos
sintéticos. Antes de decidir, contrastamos nuestro motor con el AI Act Evaluation Benchmark
(Davvetas et al., 2026, arXiv:2603.09435, CC-BY-4.0): 339 escenarios en inglés, etiquetados con
ayuda de un LLM (70 prohibidos, 86 alto riesgo, 83 limitado, 99 mínimo), sin partición y con
citas solo a nivel de artículo (`[6, 8, 9, …]`). La Risk Classification Database de appliedAI
se descartó: es de 2023 (borrador, sin Art. 6.3), sin clase «limitado» y sin descarga.

**Cómo.** `rlm/compare_benchmark.py`: el motor no lee texto, así que Qwen3-8B (greedy, sin
thinking) rellena el `SystemProfile` de cada escenario en JSON, `classify` lo etiqueta y se
compara con el benchmark. La cifra mezcla tres fuentes de error: extractor, motor y benchmark.

| Extracción | Coincidencia | Limitado+mínimo fusionados |
|---|---|---|
| Ficha del Anexo III en español, sin «ninguno» por defecto | 40 % | 40 % |
| Con thinking (16 casos) | 6/16 | — |
| Anexo III en inglés + «la mayoría no encaja en ninguno» (final) | **57 %** | **73 %** |

Por clase del benchmark (final): prohibido 66 %, alto riesgo 35 %, limitado 20 %, mínimo 100 %.

**Qué vimos al revisar los desacuerdos (muestra, no exhaustivo).**

- **Errores del extractor (la mayoría).** No marca casos obvios del Anexo III (selección de
  personal → III.4.a, prestaciones por discapacidad → III.5.a, referéndum → III.8.b, puntuación
  ciudadana → Art. 5.1.c) y se inventa productos del Anexo I. Explica casi todo el «alto riesgo
  → mínimo» (42 casos).
- **«Limitado» del benchmark ≠ Art. 50** (54 casos «limitado → mínimo»): planificador de viajes,
  asistente de cocina, hoja de presupuestos… no tienen obligaciones de transparencia salvo que
  conversen con el usuario. El 95 % de sus «mínimos» también lista el Art. 50.
- **Benchmark discutible en prohibidos**: identificación biométrica remota en tiempo real con
  fines comerciales (centros comerciales, parques) aparece como prohibida, pero el Art. 5.1.h
  solo prohíbe el uso policial; sería alto riesgo (Anexo III.1.a). El reconocimiento de
  emociones en exámenes aparece como alto riesgo, pero el Art. 5.1.f lo prohíbe en educación.
- **Interpretación del «daño significativo» (Art. 5.1.a)**: el benchmark considera prohibida
  cualquier manipulación subliminal para vender; el motor exige además daño significativo.

**Qué concluimos.** El 57 % es una cota inferior dominada por el extractor, no una medida del
motor. En los desacuerdos revisados el motor seguía el reglamento y las discrepancias legales
venían del benchmark o de una interpretación abierta. Para medirlo de forma limpia hace falta
anotar a mano los flags de una muestra (~40 escenarios, 10 por clase). El benchmark sirve como
test externo de etiqueta, pero sus clases «limitado» y «prohibido» requieren reetiquetar o
reportar por separado.

Ficheros: `rlm/data/external/aiact_benchmark_scenarios.json`,
`rlm/data/benchmark_comparison.jsonl` y `.stats.json`, `logs/compare_benchmark.log`.

### 2026-10-28 · Fase 1 · Auditoría manual del motor con 40 escenarios del benchmark

**Por qué.** La comparación anterior mide sobre todo al extractor. Para medir el motor, las
casillas del `SystemProfile` tienen que ponerlas personas.

**Cómo.** Muestra estratificada de 40 escenarios (10 por clase del benchmark, semilla 2026) en
`rlm/data/audit/benchmark_audit.csv`. Claude rellenó un **borrador** de casillas
(`flags_borrador`) con una nota jurídica por caso; el equipo debe revisarlo (`flags_revisados`) y
dar su propio veredicto (`etiqueta_humana`, `articulo_humano`). `rlm/audit_benchmark.py` pasa la
hoja por el motor y calcula motor vs benchmark, motor vs humano y humano vs benchmark.

**Resultado provisional (borrador sin revisar).** Motor vs benchmark: **26/40 (65 %)**; alto
riesgo 10/10, mínimo 9/10, prohibido 6/10, limitado 1/10. Los 14 desacuerdos son de los tipos
ya vistos:

- **9 «limitado» sin obligación del Art. 50** (previsiones de demanda, iluminación, plagas…).
- **4 «prohibidos» que el reglamento no prohíbe**: identificación biométrica remota comercial
  (#64, #65, Anexo III.1.a), emociones en transporte público (#50, III.1.c) y FOMO en adultos
  jóvenes (#15, sin grupo vulnerable ni perjuicio significativo).
- **1 caso del Art. 50.2**: generador de pies de foto (#251), que el benchmark da como mínimo.

Con las casillas puestas a mano, el alto riesgo pasa del 35 % (extractor) al 100 %: el bajo
resultado de la comparación automática era del extractor. Pendiente: revisión del equipo, que es
la que vale; el borrador de Claude no es una anotación independiente.

### 2026-10-30 · Fase 1 · Destilación completa (1000 problemas de train)

**Configuración.** Igual que el piloto final: Qwen3-8B en modo thinking, ficha legal v4, 4
muestras por problema, lotes de 8, 2048 tokens nuevos como máximo, `--max-per-problem 2`.
Lanzada el 28-10 por la mañana y terminada el 28-10 a las 23:37: **~15 h** (≈0,9 min por
problema), bastante menos que las ~40 h estimadas con los pilotos.

**Resultado.**

| | Etiqueta + cita | Etiqueta | Problemas con traza verificada |
|---|---|---|---|
| Total (4000 trazas) | **77,5 %** | 86,8 % | **921/1000** |
| prohibido | 96 % | 97 % | 249/250 |
| riesgo_limitado | 84 % | 84 % | 240/250 |
| riesgo_minimo | 69 % | 98 % | 226/250 |
| alto_riesgo | 61 % | 68 % | 206/250 |

**1758 trazas verificadas para SFT** tras el tope de 2 por problema. Formato válido 97,5 %,
truncadas 2,6 %, 806 tokens nuevos de media.

**Dónde falla el profesor** (coincide con lo visto en los pilotos):

- **Abuso del Art. 6.3.** Es el error dominante. En `plain` y `exception` (mínimo sin cita)
  cita el 6.3.a igualmente (~140 trazas con la etiqueta bien y la cita mal). En
  `derogation_profiling` aplica el 6.3 aunque haya perfilado (alto riesgo → mínimo, ~120
  trazas). En `derogation_chatbot` aplica el 6.3 en lugar del Art. 50.1 (limitado → mínimo).
- **`police_rbi_authorised`**: con autorización previa y objetivo permitido sigue diciendo
  prohibido (Art. 5.1.h) en 57 trazas.
- Confusiones menores entre puntos vecinos del Anexo III (6.a/6.d, 6.b/6.e).

El verificador descarta todas esas trazas, así que el SFT no aprende el error, pero esas
familias quedan infrarrepresentadas: `derogation_profiling` 46/66 problemas con traza,
`exception` 18/27, `police_rbi_authorised` 30/39, `plain` 59/66.

**Siguiente paso.** Remuestrear con más muestras los 79 problemas sin traza (cuestión de 1-2 h al
ritmo observado) y lanzar el SFT con el resultado.

Ficheros: `rlm/data/sft_traces.jsonl`, `rlm/data/sft_traces.stats.json`, `logs/distill_full.log`.

### 2026-10-30 · Fase 1 · Remuestreo de problemas sin traza y lanzamiento del SFT

**Remuestreo.** Nueva opción `distill.py --only-unsolved`: los 79 problemas sin traza verificada,
8 muestras cada uno (2 h 57 min). Rescata **44/79** problemas con 67 trazas (etiqueta + cita
14,9 %, etiqueta 45,7 %, 1127 tokens de media, 8,9 % truncadas: son los casos difíciles).
Total para SFT (`rlm/data/sft_traces_merged.jsonl`): **1825 trazas de 965 problemas**
(prohibido 499, limitado 471, mínimo 442, alto riesgo 413).

**Longitud de secuencia.** La ficha legal hace que el prompt solo ocupe **2625 tokens**; los
ejemplos completos miden 3051-4942 (mediana 3488). Con el `--max-length 2048` por defecto se
habría truncado toda la respuesta en el 100 % de los ejemplos. SFT lanzado con
`--max-length 5120`. Para GRPO, TRL 1.13 no trunca el prompt, pero `--max-completion-length`
(768 por defecto) se queda corto para trazas de ~800-1100 tokens: subirlo a ~1536.

**SFT.** Qwen3-0.6B + LoRA r=16 (all-linear), 2 épocas, lr 2e-4, lote efectivo 16 (4×4),
230 pasos, ~14 s/paso (~55 min). Pérdida solo sobre la respuesta (formato prompt/completion).

### 2026-10-30 · Fase 1 · Resultados del SFT y causa de la generación lenta

**SFT.** 230 pasos en 39 min. Pérdida 0,82 → 0,45; exactitud por token 75 % → 84 %, sin
saltos. Adaptador en `rlm/weights/sft_lora`.

**Evaluación** (`rlm/evaluate.py`, ahora implementado: greedy, lotes, 1536 tokens nuevos máx.):

| Modelo | Conjunto | Etiqueta | Etiqueta + cita | Formato | Tokens medios |
|---|---|---|---|---|---|
| Qwen3-0.6B base | test (200) | 19,5 % | 5,5 % | 57,5 % | 471 |
| **SFT** | test (200) | **71,0 %** | **62,0 %** | 81,5 % | 895 |
| Qwen3-0.6B base | test OOD (100) | 19,0 % | 3,0 % | 56,0 % | 428 |
| **SFT** | test OOD (100) | **67,0 %** | **57,0 %** | 81,0 % | 880 |

- El base queda por debajo del azar (25 %): no sigue el formato ni conoce el procedimiento.
- **Todos los fallos de formato del SFT son truncamientos** (37/200 y 19/100 llegan a 1536
  tokens dando vueltas: «Let me recheck the steps…»). Sin contar los truncados, el SFT acierta
  la etiqueta en el 87 % del test. GRPO, con la recompensa de formato y un límite de longitud,
  debería atacar esto primero.
- Por clase (test): prohibido 86 %, mínimo 90 % (66 % con cita), limitado 66 %, **alto riesgo
  42 %**. Por familia, lo peor es lo mismo que fallaba el profesor: `derogation_profiling`
  (23 %), `derogation_chatbot` (38 %), `annex_iii` (47 %). En OOD, `ood_derogation_profiling`
  0/12 y `ood_emotion_medical` 0/4. El alumno hereda los sesgos del profesor (6.3 en exceso),
  aunque el verificador filtrara las trazas: le faltan ejemplos de esas fronteras.
- Generaliza razonablemente: OOD 67 % frente a test 71 %.

**Generación lenta: era el backend cuDNN de SDPA.** La evaluación iba a ~0,66 s por paso de
decodificación (lote 100). Perfilando: el forward sin caché tarda 12,8 ms, pero en `generate`
cada llamada a `scaled_dot_product_attention` tarda ~7 ms (×28 capas). Con
`attn_implementation="eager"` bajaba a 0,016 s/paso con prompt corto, lo que señalaba al
backend. Desactivando solo cuDNN SDPA (`torch.backends.cuda.enable_cudnn_sdp(False)`):

| Qwen3-0.6B, prompt de 2600 tokens | cuDNN (por defecto) | sin cuDNN |
|---|---|---|
| lote 32 | 0,46 s/paso | **0,09 s/paso** (13,7 GB) |
| lote 100 | ~0,66 s/paso | **0,26 s/paso** (40 GB) |

Aplicado en todos los scripts con `rlm/gpu.py::disable_cudnn_attention`. Probablemente explica
también parte de la lentitud de la destilación con el 8B.

### 2026-10-30 · Fase 1 · GRPO: prueba de humo y lanzamiento

**Prueba (3 pasos).** Con un prompt por lote y 4 lotes generados juntos (`--grad-accum 4`, TRL
genera `steps_per_generation = grad_accum` lotes a la vez), cada paso de optimización son 4
problemas × 8 respuestas = 32 generaciones y tarda **~190 s**. Con los 32 en un solo lote de
entrenamiento se agotaba la memoria en el backward (logits de 32 × 1536 × 152k en fp32 ≈ 28 GB).
Partiendo del SFT: recompensa media 1,55-1,70 sobre 2,0; formato 91-97 %, etiqueta 75-81 %,
cita 69-81 %, longitud media 750-980 tokens, 3-9 % truncadas; `frac_reward_zero_std` = 0 (hay
señal en todos los grupos).

**Configuración lanzada.** 250 pasos = 1000 problemas (una época de train), ~13 h, checkpoint
cada 25 pasos. 8 generaciones, temperatura 1,0, `--max-completion-length 1536`, beta 0 (sin KL),
epsilon 0,2, pesos de recompensa 0,5 / 1,0 / 0,5 (formato / etiqueta / cita). **lr 2e-5** en
lugar del 5e-6 por defecto: entrenamos un adaptador LoRA, que necesita una tasa ~10× mayor que
el ajuste completo para el que está pensado ese valor por defecto. Salida:
`rlm/weights/final_rlm_lora`, log en `logs/train_grpo.log`.

### 2026-11-03 · Fase 1 · GRPO: reanudación en GPU de 16 GB y evaluación final

**Corte y reanudación.** La ejecución del 30-10 se cortó en el paso 184/250 a las 22:00 (fin de la
sesión). Esta sesión tiene una MIG 1g.18gb (16 GB) en lugar de la GPU grande del 30-10, y
reanudar desde `checkpoint-175` con la misma configuración agotaba la memoria:

1. En la generación: 32 respuestas a la vez (4 lotes × 8, `steps_per_generation = grad_accum`)
   con un prompt de ~2600 tokens + 1536 nuevos no caben.
2. Con `--steps-per-generation 1` (8 a la vez), en el backward: logits de 8 × 1536 × 152k.

Solución (dos opciones nuevas en `train_grpo.py`): `--per-device-batch-size 2 --grad-accum 16
--steps-per-generation 4`. Se genera un problema (8 respuestas) por tanda y el paso de optimización
sigue siendo 4 problemas × 8 = 32 respuestas, así que el algoritmo es el mismo (beta 0, la política
solo cambia en el paso de optimización). Resto de hiperparámetros idénticos al checkpoint. Pico de
~7,5 GB; ~3 min por paso (frente a ~2-3 min en la GPU grande); los 75 pasos, 3 h 52 min.
Salvedad: al cambiar la acumulación al reanudar, el orden de datos tras el paso 175 puede no
coincidir exactamente con el de la ejecución original (algunos problemas repetidos u omitidos).

**Curva de recompensa** (medias por tramo de 50 pasos; máximo 2,0):

| Pasos | Recompensa | Etiqueta | Cita | Tokens | Truncadas |
|---|---|---|---|---|---|
| 1-50 | 1,64 | 0,80 | 0,73 | 699 | 5,2 % |
| 51-100 | 1,74 | 0,85 | 0,79 | 617 | 1,9 % |
| 101-150 | 1,77 | 0,87 | 0,82 | 610 | 1,8 % |
| 151-200 | 1,77 | 0,88 | 0,81 | 596 | 2,7 % |
| 201-250 | 1,80 | 0,89 | 0,84 | 584 | 2,0 % |

**Evaluación** (`rlm/evaluate.py`, greedy, 1536 tokens máx., lotes de 16):

| Modelo | Conjunto | Etiqueta | Etiqueta + cita | Formato | Tokens medios |
|---|---|---|---|---|---|
| SFT | test (200) | 71,0 % | 62,0 % | 81,5 % | 895 |
| **GRPO** | test (200) | **82,5 %** | **79,0 %** | 92,0 % | 652 |
| SFT | test OOD (100) | 67,0 % | 57,0 % | 81,0 % | 880 |
| **GRPO** | test OOD (100) | **80,0 %** | **73,0 %** | 88,0 % | 681 |

- Todos los fallos de formato siguen siendo truncamientos (16/200, 12/100). Sin ellos, etiqueta
  89,7 % (test) y 90,9 % (OOD).
- Por clase (test, etiqueta + cita, SFT → GRPO): limitado 66 → 92 %, alto riesgo 30 → 54 %,
  mínimo 66 → 78 % (etiqueta sola 90 → 86 %), prohibido 86 → 92 %. En OOD el alto riesgo sigue
  siendo lo peor: 4 → 24 %.
- Lo que GRPO arregla: `derogation_chatbot` 38 → 83 % (deja de usar el 6.3 en lugar del 50.1),
  `police_rbi_authorised` 55 → 82 %, `annex_iii` 26 → 58 %, `ood_emotion_classroom` 72 → 92 %.
- Lo que no: `derogation_profiling` 18 → 29 % (test) y 0 → 17 % (OOD), `ood_emotion_medical`
  0 → 25 % (n=4). El sesgo del profesor (Art. 6.3 aunque haya perfilado) persiste. Ligera
  regresión de etiqueta en `derogation` (97 → 87 %), aunque la cita mejora (58 → 77 %).
- La ganancia se mantiene fuera de distribución (+13 puntos en OOD frente a +11,5 en test).

Ficheros: `rlm/weights/final_rlm_lora`, `reports/eval_test_grpo.json`,
`reports/eval_test_ood_grpo.json`, `logs/train_grpo_resume3.log`, `logs/eval_grpo.log`.

### 2026-11-03 · Fase 1 · Cierre: GRPO a mano, curvas, análisis de fallos y endpoint

**GRPO a mano (`rlm/grpo_step.py`).** Ventajas por grupo `(r - media) / (std + eps)` (std
muestral, como TRL), ratio `exp(logp_new - logp_old)`, objetivo recortado
`min(ρ·A, clip(ρ, 1-ε, 1+ε)·A)`, KL de DeepSeekMath `exp(Δ) - Δ - 1` con `Δ = logp_ref - logp`, y
pérdida = −(media por respuesta de la media por token válido − β·KL). Los 6 tests dados pasan;
añadimos dos más: el padding enmascarado no cambia la pérdida, y con β > 0 la pérdida sube
exactamente β·KL.

**Curvas** (`rlm/plots.py` → `reports/phase1_grpo_curves.png`, `phase1_sft_loss.png`,
`phase1_pass1.png`; historiales copiados a `reports/history_{sft,grpo}.json` para que las
figuras se regeneren sin los pesos):

- *SFT:* la pérdida baja de 0,82 a 0,45 y el acierto por token sube de 75 a 84 %. El escalón del
  paso ~115 es el cambio de época (2 épocas, 230 pasos): el modelo vuelve a ver las mismas
  trazas. No hay conjunto de validación, así que la curva no dice nada de sobreajuste; lo mide la
  evaluación.
- *GRPO:* recompensa 1,55 → ~1,80. El formato se satura en ~40 pasos (0,90 → 0,98); etiqueta
  (0,75 → 0,89) y cita (0,69 → 0,84) suben más despacio y juntas. **La longitud baja** (786 → ~600
  tokens), al revés que en R1-Zero: partimos de un SFT con trazas largas y una respuesta truncada
  vale 0 en las tres recompensas, así que GRPO castiga directamente los bucles (truncadas 9 % → 2-3 %).
  La reanudación del paso 175 no deja ningún salto visible.
- *Señal que se agota:* la fracción de grupos con las 8 recompensas iguales (ventaja 0, sin
  gradiente) sube de 0,33 a 0,55 por tramos de 50 pasos, y `reward_std` baja de 0,60 a 0,23. Al
  final la mitad de los problemas ya no enseñan nada; más pasos con estos datos darían poco. Es el
  argumento para parar en 250 y no alargar el entrenamiento.
- *El recorte nunca actúa:* `clip_ratio` es 0 en los 250 pasos. Con `num_iterations = 1` cada
  tanda se usa en un solo paso de optimización, así que π_θ = π_θ_old al calcular la pérdida y
  ρ = 1. El recorte solo importa al reutilizar las mismas muestras en varios pasos (μ > 1). La
  entropía se mantiene plana (~0,50): sin KL (β = 0) no vimos colapso.

**Análisis de fallos** (GRPO, `reports/eval_test*_grpo.json`; 42 fallos de etiqueta o cita en
test y 27 en OOD). Por tipo:

1. **Bucles hasta el truncamiento (16/200 en test, 12/100 en OOD).** Test #8
   (`derogation_profiling`, seguros que *perfilan* personas, esperado alto riesgo, III.5.c): el
   modelo alterna «es tarea preparatoria → 6.3.d» y «pero mejora la redacción, no prepara una
   evaluación» hasta agotar los 1536 tokens. El 43 % de las frases de las respuestas truncadas está
   repetido, frente al 2 % en las demás. Son casos donde dos reglas chocan (excepción del 6.3 frente
   a la cláusula de perfilado del último párrafo del 6.3).
2. **Excepción del 6.3 aplicada pese al perfilado.** Test #17: revisa decisiones pasadas sin
   sustituirlas y además «elabora un perfil de cada persona con predicciones sobre su
   comportamiento». El modelo cita bien la letra c del 6.3 y concluye `riesgo_minimo (Art. 6.3.c)`
   sin aplicar que el perfilado anula cualquier excepción. Es el sesgo que heredamos del profesor
   Qwen3-8B y que GRPO solo corrige en parte (18 → 29 %).
3. **Una obligación de transparencia tapa el alto riesgo.** Test #19: polígrafo en interrogatorios
   policiales (Anexo III.6.b) con un chatbot que no se identifica. Responde `riesgo_limitado
   (Art. 50.1)`: «the chatbot is the main interaction». Las obligaciones del Art. 50 se suman al
   alto riesgo, no lo sustituyen. Pasa en 5 de los 19 casos `annex_iii` de test.
4. **No ve la excepción del Art. 5.1.h.** Test #0: reconocimiento facial en tiempo real para
   «pequeños hurtos». No es uno de los delitos graves del Anexo II, así que está prohibido, pero el
   modelo duda entre 5.1.h y el Anexo III.1.a y elige alto riesgo. Lo mismo en 3 de 12
   `police_rbi_prohibited`.
5. **Contexto educativo fuera de distribución.** OOD #2: análisis de voz de alumnos en tutorías
   para detectar frustración. El 5.1.f prohíbe el reconocimiento de emociones en educación, pero el
   modelo razona «education → Annex III.1.c» y responde alto riesgo. En el caso médico (OOD #35) se
   equivoca al revés: lee la excepción médica del 5.1.f y aun así concluye prohibido. El modelo
   conoce la regla y su excepción, pero no siempre las aplica en el orden correcto.
6. **Etiqueta bien, cita mal.** Test #23: herramienta que propone el fallo a los jueces. Acierta
   alto riesgo pero cita III.5.a (servicios públicos) en lugar de III.8.a (administración de
   justicia). La recompensa de cita existe para esto: este caso cuenta como acierto en pass@1 y como
   fallo en etiqueta + cita.

Además, el razonamiento sale en inglés en ~2/3 de las respuestas, aunque la pregunta y la respuesta
están en español. Viene de las trazas del profesor y ninguna recompensa lo penaliza. Si importara
al usuario, sería un candidato natural para la `domain_reward`.

**Endpoint `/reasoning`.** `.env` (plantilla en `.env.example`): `ARCA_RLM_ADAPTER =
rlm/weights/final_rlm_lora`, `ARCA_RLM_VERIFIER = aiact` y la nueva `ARCA_RLM_TEMPERATURE = 0`
(greedy, como `evaluate.py`; antes el endpoint muestreaba siempre a 0,6). `docker-compose.yml`
pasa `.env` al contenedor y `arca-api` lo lee al arrancar. El `max_new_tokens` por defecto sube de
1024 a 1536, el presupuesto con el que se entrenó y evaluó: con 1024 se truncaría bastante más
que el 8 %. Prueba con `uv run arca-api` (puerto 8077, porque el 8000 estaba ocupado en la DGX):
`/health` marca `reasoning: ready`. En 8 casos de test, el veredicto coincide con `evaluate.py`
en 7, y las 8 respuestas traen `thinking` y `answer` separados. La que difiere (#61) es un caso
límite: generar en lote con padding a la izquierda y en bf16 no da exactamente los mismos tokens
que generar de uno en uno.

## Fase 2 · Herramientas

### 2026-11-03 · Fase 2 · Herramientas del AI Act, bucle a mano y banco de 34 casos

**Herramientas** (`tool_use/tools.py`), una de cada tipo, como se prometió en la propuesta:

- *Consulta externa*, `lookup_ai_act`: texto oficial del Reglamento. EUR-Lex responde 202 con el
  cuerpo vacío a peticiones automáticas (es un desafío anti-bots), así que usamos la API CELLAR de
  la Oficina de Publicaciones: `GET publications.europa.eu/resource/celex/32024R1689` con
  `Accept: application/xhtml+xml` y `Accept-Language: spa`. Son 1,4 MB de XHTML bien formado en
  ~0,4 s, con `id` para cada artículo, apartado y anexo. `tool_use/ai_act_text.py` lo convierte en
  un árbol y resuelve referencias como `Art. 5.1.f`, `Art. 3.60` o `Anexo III.4.a` (113 artículos y
  13 anexos). Se cachea por proceso: la primera llamada cuesta ~400 ms y las siguientes ~0 ms.
- *Cálculo*, `classify_risk`: el motor de reglas de la fase 1. El modelo traduce el texto a hechos
  y el motor aplica la precedencia legal. Su esquema tiene 42 campos, y se construye desde
  `SystemProfile` con una descripción por campo; los `Literal` llegan como `enum`. También
  `compute_max_fine` (Art. 99: el mayor de dos importes, o el menor si es pyme según el 99.6) y la
  `calculator` de clase.
- *Acción*, `write_assessment_report`: escribe un PDF en `reports/assessments/` con fpdf2. Se
  registra con `requires_confirmation=True`. En la fase 2 se ejecuta (`ARCA_TOOLS_AUTO_CONFIRM=1`),
  y con `0` el bucle no la ejecuta y le devuelve al modelo «requiere confirmación». La política
  definitiva se decide en la fase 4.

**Bucle** (`tool_use/executor.py`): son los cinco pasos sin ningún framework. Cada generación
puede incluir varios `<tool_call>`, que se ejecutan en el mismo turno (llamadas paralelas). Los
resultados vuelven como mensajes `tool`, y el bucle se repite hasta que el modelo responde sin
pedir herramientas o se agota `max_turns` (multi-step). El JSON mal formado, las herramientas
desconocidas y los argumentos inválidos vuelven al modelo como observación. Al llegar a
`max_turns`, la respuesta sale con `max_turns_reached: true`, un campo opcional nuevo. Modelo:
**Qwen3-4B**, con generación greedy y sin razonamiento. Elegimos el 4B en lugar del 1.7B de la
plantilla por la comparación de abajo.

**Banco** (`tool_use/bench/build_cases.py` → `cases.jsonl`, 34 casos): 10 de clasificación (la
etiqueta esperada la calcula el propio motor), 6 de consulta, 4 de multas, 2 de informe, 1 de
calculadora, 6 que no necesitan herramienta, 3 encadenados y 2 paralelos. `evaluate.py` mide:

- *selección*: la primera llamada es la herramienta correcta;
- *argumentos*: coinciden tras validar ambos lados con el esquema, de modo que los `false` por
  defecto no cuentan y `artículo 5.1.f` vale lo mismo que `Art. 5.1.f`;
- *cadena*: se llamaron todas las herramientas esperadas;
- *etiqueta*: lo que devolvió `classify_risk`;
- *respuesta*: la respuesta final contiene el dato verificable.

| Configuración | Selección | Argumentos | Cadena (n=5) | Etiqueta (n=10) | Respuesta | Llamadas fallidas | s/caso |
|---|---|---|---|---|---|---|---|
| v1: descripciones iniciales | 94 % | 62 % | 60 % | 60 % | 71 % | 3 | 8,9 |
| v2: + índice de artículos, errores accionables, instrucciones multi-step | 97 % | 85 % | 80 % | 80 % | 82 % | 1 | 6,8 |
| **v3: + frase resuelta en `compute_max_fine`** | **97 %** | **85 %** | 80 % | **80 %** | 89 % | 1 | 6,9 |
| v3 con el prompt de las diapositivas | 91 % | 71 % | 100 % | 80 % | 93 % | 4 | 8,7 |
| v3 con razonamiento (thinking) | 97 % | 68 % | 100 % | 70 % | 86 % | 2 | 24,9 |
| v3 con Qwen3-1.7B | 91 % | 53 % | 60 % | 10 % | 57 % | 5 | 6,1 |
| Qwen3-4B **sin herramientas** | — | — | — | 0 % | 11 % | — | 10,4 |

Son 34 casos, así que un caso son 3 puntos en las métricas globales y 20 en la de cadena: las
diferencias pequeñas entre filas no son significativas. La métrica de respuesta se volvió a puntuar
(`--rescore`) después de añadir variantes como «riesgo alto», sin regenerar las respuestas.

**Qué cambió de v1 a v3 (las descripciones importan más de lo que parece):**

1. *Mezcla de esquemas.* En v1 el modelo rellenó `classify_risk` con los campos de
   `write_assessment_report` (`system_name`, `label`, `justification`…) en 3 de los 10 casos de
   clasificación. Al principio Pydantic los **ignoraba en silencio**. Es peligroso: un hecho mal
   escrito que se ignora convierte un alto riesgo en riesgo mínimo. Pasamos a `extra="forbid"`,
   pero ante el error el modelo se lo explicaba al usuario en vez de reintentar. En v2 la
   descripción dice «no hay argumento name, description ni label», el error lista los nombres
   válidos y termina en «Fix the arguments and call the tool again», y el prompt de sistema pide
   reintentar. Resultado: 0 casos de mezcla y argumentos del 62 al 85 %.
2. *No sabe dónde está cada cosa.* Pedía `Art. 2` para la definición de «sistema de IA» (está en el
   Art. 3.1) y `Art. 1` para las fechas de aplicación (están en el Art. 113). Un índice de dos
   líneas en la descripción de `lookup_ai_act` lo arregla: consulta del 67 al 100 %.
3. *Se para tras la primera herramienta.* La instrucción «haz todas las llamadas necesarias antes
   de responder» sube la cadena del 60 al 80 %. El fallo que queda (multi-03) es que clasifica y
   luego parafrasea el Art. 50.1 de memoria en vez de consultarlo.
4. *Lee mal su propio resultado.* `compute_max_fine` devolvía bien el importe (1,5 M€ para la
   startup), pero el modelo respondía «15 millones», que es el importe fijo. Con el colegio pasaba
   igual: 35 M€ en lugar de 70 M€. En v3 el primer campo es una frase que ya da la respuesta
   («Multa máxima: 1.500.000 EUR (Art. 99.4). Es la menor de…»), y la respuesta pasa del 82 al 89 %.
   La forma de la salida es tan parte de la herramienta como su descripción.

**Sin herramientas** el mismo modelo acierta el 11 % de las respuestas verificables y no acierta ni
una clasificación. Se inventa el texto del Art. 50.1 («el Reglamento se aplica a cualquier sistema
que pueda causar daño grave…»), da porcentajes de multa propios del RGPD (4 %, 10 %) y clasifica el
scoring crediticio por el «artículo 5, apartado 1, letra a)». Este es el argumento central de la
fase: en derecho, una respuesta fluida y segura sin fuente es peor que ninguna.

**Plantilla nativa frente al prompt de las diapositivas.** Con `slides` el modelo encadena mejor
(5/5) y su respuesta final es algo mejor, pero falla más en los argumentos (71 % frente a 85 %):
añade hechos que no se dicen (7 campos de más en el caso de la policía) y en el caso del colegio
empezó consultando el texto en lugar de clasificar. La plantilla nativa es el formato con el que
Qwen3 aprendió a llamar a funciones y produce argumentos más limpios; la dejamos por defecto.

**Thinking** no compensa aquí. Es 3,6 veces más lento y razona hacia hechos que el texto no dice:
marca `workplace_or_education` en el filtro de CV y en el chatbot, y `infers_sensitive_attributes`
en el detector de emociones. En el caso del ayuntamiento pierde `score_causes_detrimental_treatment`
y la etiqueta. Encadena 5/5, pero los argumentos bajan al 68 %.

**Qwen3-1.7B** elige bien la herramienta (91 %), pero no sabe traducir el texto a hechos: llama a
`classify_risk` casi vacío y todo le sale riesgo mínimo (etiqueta 1/10). En la primera pasada
escribía `"annex_iii_use_cases": null` y el esquema lo rechazaba. Recibía 36 errores seguidos y
repetía la misma llamada hasta agotar los turnos. Aceptamos `null` como «sin valor» en todos los
campos de `classify_risk` (las métricas del 1.7B en la tabla son de después del cambio). Lo difícil
no es el formato de la llamada, sino la extracción de hechos, igual que vimos con el extractor del
benchmark en la fase 1.

**Fallos que quedan con v3** (en `reports/phase2_eval.json`):

- *classify-06*: «genera imágenes para campañas publicitarias» → `annex_iii_use_cases: ["4.a"]`
  (empleo). Confunde «campañas» con los «anuncios de empleo» del 4.a y no marca
  `generates_synthetic_content`.
- *classify-09*: «solo traduce los currículums antes de que el reclutador evalúe» → marca 4.a pero
  no la excepción `preparatory_task`, así que sale alto riesgo. Es el mismo punto débil que el
  modelo de la fase 1: la excepción del Art. 6.3.
- *classify-08*: etiqueta correcta, pero añade `rbi_objective: victim_search` y
  `predicts_individual_crime_risk` sin que el texto lo diga. Aquí no cambia el resultado, pero un
  objetivo inventado puede convertir un «prohibido» en un «alto riesgo» autorizado.
- *no_tool-06*: «¿Cuánto es 2 + 2?» → llama a la calculadora. Es el único caso de exceso en los 6
  casos sin herramienta.
- *Paralelo cuando debía ser secuencial* (probado en el endpoint, fuera del banco): «clasifícala y
  dime la multa máxima» → emite las dos llamadas en el mismo turno. Como calcula la multa sin
  conocer la etiqueta, elige `other_obligation`: 30 M€ en vez de 70 M€. En el banco (multi-01) la
  frase «si está prohibida» fuerza el orden y sale bien. Las llamadas paralelas solo sirven cuando
  las llamadas son independientes. Es un caso para la fase 4, donde el agente planifica.

**Endpoint**: `/health` marca `tools: ready`; `POST /tools` devuelve `tool_calls` con el resultado
real y la latencia. El test `test_pending_phase_returns_501_with_phase_name` usaba `/tools`, y al
implementar la fase cargaba un modelo de 8 GB dentro de `pytest`. Ahora usa `/rag`, que sigue
pendiente. Los 17 tests nuevos (`tests/test_ai_act_tools.py`) no necesitan red ni GPU: usan un
fragmento del XHTML como fixture y un bucle con salidas del modelo grabadas.

Ficheros: `reports/phase2_eval.json` (v3, la configuración final), `phase2_eval_v1.json`,
`phase2_eval_v2.json`, `phase2_eval_{slides,thinking,qwen3_1.7b,no_tools}.json`.


## Fase 1 · Auditoría de los datos y test nuevo

### 2026-11-10 · Fase 1 · Auditoría automática de los datos

> **Actualización 2026-11-13:** el test de la fase 1 se ha reescrito; ver la entrada siguiente. Las cifras de esta entrada son
> las del test antiguo (`rlm/data/test_v1.jsonl`).

**Por qué.** Antes de construir el agente sobre los datos de la fase 1 queríamos saber qué
errores mecánicos tienen, más allá de lo que el generador y la revisión fila a fila garantizan.
Script nuevo, sin GPU y en menos de un segundo: `rlm/audit_data.py` (`make audit`, informe en
`reports/phase1_data_audit.json`). **No hemos regenerado ni reentrenado nada**: las cifras de
las entradas anteriores siguen siendo las de los ficheros auditados.

**Fase 1** (`uv run python -m rlm.audit_data --details`):

| Split | Filas | Etiqueta ≠ motor | Duplicados exactos | Concordancia | Casi copia de train | Frases del caso vistas en train |
|---|---|---|---|---|---|---|
| train | 1000 | 0 | 0 | 50 | — | — |
| test | 200 | 0 | 0 | 9 | 4 | **193 (96 %)** |
| OOD | 100 | 0 | 0 | 4 | 0 | 0 (0 %) |

- **Las etiquetas están bien.** Las 1300 filas coinciden con el motor actual, y ninguna traza
  de SFT (ni de `sft_traces_merged` ni del remuestreo) contiene una pregunta de test u OOD.
- **El test «en distribución» comparte casi siempre el caso con train.** En 193 de los 200 casos,
  las frases que llevan los hechos jurídicos son exactamente las de algún caso de train. Solo
  cambian el marco (ficha, correo…), la organización, el sujeto o las frases de relleno. La clave
  de deduplicación es semántica (familia, perfil, escenario, organización) y no incluye el
  texto, así que «fuga 0» (entrada del 26-10) significa que no se repite la combinación, no que
  el caso sea nuevo. Consecuencia: el 82,5 % de test mide sobre todo si el modelo reconoce casos
  ya vistos con otro envoltorio. **La cifra de generalización es la de OOD (80,0 %)**, que no
  comparte ni una frase con train. La diferencia entre las dos es pequeña (2,5 puntos con GRPO,
  4 con SFT), lo que sugiere que el modelo no se limita a memorizar, pero el test no lo
  demuestra por sí solo. Los 7 casos de test con frases nuevas son pocos para medir nada
  (GRPO acierta 5).
- **4 casos de test son copias casi literales de train** (#129, #154, #182 y #183; los cuatro de
  `derogation*`). En `_derogation_case`, el identificador del escenario incluye el índice del
  uso (`o{k}`), pero el texto no cambia con ese índice cuando dos usos comparten organización.
  La clave cambia y el texto no. GRPO acierta 3 de 4, así que el efecto en la cifra es menor de
  un punto.
- **Errores de concordancia.** El sujeto femenino («la solución de IA», «la herramienta», «la
  aplicación») se combina con frases escritas en masculino: «está integrado en un juguete»
  (plantilla de `annex_i`) y el relleno «Está construido sobre un modelo de lenguaje de código
  abierto». Son 50 filas de train, 9 de test y 4 de OOD. No cambian los hechos, pero son ruido
  que el modelo ve en el SFT.

**Qué haríamos si se regeneran los datos de la fase 1** (no lo hacemos ahora porque obliga a
repetir destilación, SFT, GRPO y evaluación):

1. Deduplicar también por el texto normalizado (sin sujeto ni relleno) y dejar `o{k}` fuera de
   la clave cuando no cambia el texto.
2. Reservar para test una parte de las frases de cada familia (como hace OOD con el dominio
   educativo), para que el test mida casos nuevos dentro de las familias conocidas.
3. Reescribir las dos frases sin género: «forma parte de un juguete conectado» y «Se basa en un
   modelo de lenguaje de código abierto».

`audit_data.py` regenera los splits con la semilla de `generation_stats.json` y comprueba que
coinciden con los ficheros antes de medir el solapamiento, así que avisará si alguien cambia el
generador sin regenerar los datos.

### 2026-11-13 · Fase 1 · Test nuevo sin frases de train y reevaluación

**Por qué.** La auditoría del 10-11 mostró que 193 de los 200 casos del test compartían con
train las frases que llevan los hechos jurídicos. El 82,5 % de GRPO medía, sobre todo, si el
modelo reconoce casos ya vistos con otro envoltorio. Para medir la clasificación de casos
nuevos dentro de las familias conocidas hacía falta un test con texto nuevo.

**Qué hemos hecho** (`rlm/generate_aiact.py`):

- **Train no cambia.** Los modelos se entrenaron con él, así que se regenera byte a byte igual
  (`audit_data` lo comprueba). No hemos repetido ni destilación, ni SFT, ni GRPO.
- **Test con frases propias.** Las 23 familias de train, con las mismas etiquetas, artículos y
  pesos, ahora sacan las frases de conjuntos reservados (`*_T`) escritos solo para el test:
  escenarios distintos (p. ej., arritmias en electrocardiogramas en lugar de tumores en
  radiografías), otra redacción para identificación biométrica remota, excepciones del 6.3,
  perfilado, chatbot y Anexo III, y frases de relleno propias. El test cubre ahora también
  `biometric_plain`, `exception` y `annex_i`, que en el antiguo no salieron.
- **OOD** usa las frases nuevas de perfilado y chatbot, que son las que deciden la etiqueta.
  Antes 15 casos compartían una de esas frases con train.
- **Deduplicación por texto** en test y OOD, además de por clave semántica. Corrige la causa de
  las 4 casi copias (`_derogation_case`). Train tiene 7 repeticiones internas de este tipo y se
  quedan.
- **Concordancia.** La auditoría solo detectaba los participios. Hay más fallos con sujeto
  femenino: «Lo ha desarrollado…», «Se prevé desplegarlo…», «lo usen», y el marco «Quien lo
  despliega es…». Test y OOD usan versiones corregidas con el mismo número de entradas, así
  que los sorteos de OOD no cambian. Con el detector ampliado, train tiene 274 filas
  afectadas; no las tocamos porque son el train con el que se entrenó.

**Auditoría** (`make audit`). La similitud es la de `difflib` con el caso de train más
parecido de la misma familia (de cualquier familia, para OOD):

| Split | Caso visto en train | Alguna frase de hechos en train | Similitud media / máx. | Concordancia |
|---|---|---|---|---|
| test antiguo | 193 (96 %) | 198 | 0,99 / 1,00 | 9 |
| **test nuevo** | **0** | **0** | **0,46 / 0,81** | **0** |
| OOD antiguo | 0 | 15 | 0,59 / 0,83 | 4 |
| **OOD nuevo** | **0** | **0** | **0,57 / 0,82** | **0** |

El máximo de 0,81 corresponde a dos casos distintos de producto sanitario que comparten la
expresión jurídica obligatoria («evaluación de conformidad de un organismo notificado»). Los
tests nuevos (`tests/test_generate_aiact.py`) impiden que test u OOD vuelvan a compartir una
frase de hechos con train y que reaparezcan los fallos de concordancia.

**Reevaluación** (mismos adaptadores; greedy, 1536 tokens, lotes de 16; intervalos de Wilson
al 95 %):

| Modelo | Conjunto | Etiqueta | Etiqueta + cita | Formato | Tokens |
|---|---|---|---|---|---|
| base | test antiguo | 19,5 % | 5,5 % | 57,5 % | 471 |
| base | **test nuevo** | 26,5 % | 5,0 % | 58,0 % | 474 |
| SFT | test antiguo | 71,0 % [64, 77] | 62,0 % [55, 68] | 81,5 % | 895 |
| SFT | **test nuevo** | **63,0 % [56, 69]** | **51,5 % [45, 58]** | 70,0 % | 1001 |
| GRPO | test antiguo | 82,5 % [77, 87] | 79,0 % [73, 84] | 92,0 % | 652 |
| GRPO | **test nuevo** | **75,5 % [69, 81]** | **67,0 % [60, 73]** | 88,5 % | 713 |
| SFT | OOD nuevo | 67,0 % | 61,0 % | 76,0 % | 958 |
| GRPO | OOD antiguo | 80,0 % [71, 87] | 73,0 % [64, 81] | 88,0 % | 681 |
| GRPO | **OOD nuevo** | **83,0 % [74, 89]** | **74,0 % [65, 82]** | 88,0 % | 681 |

- **El test antiguo inflaba la cifra.** Con texto nuevo, GRPO baja 7 puntos en etiqueta y 12
  en etiqueta + cita, y SFT 8 y 10. La mejora de GRPO sobre SFT se mantiene (+12,5 y +15,5
  puntos).
- **OOD apenas cambia** (80 → 83 %, dentro del intervalo), como cabía esperar: ya no compartía
  casos con train. Ahora test y OOD dicen lo mismo: unos 75–83 % de etiqueta en casos nuevos.
  Que el test nuevo quede algo por debajo de OOD tiene sentido, porque cubre las 23 familias
  y las fronteras difíciles (6.3 con perfilado, chatbot) pesan más.
- **Truncamientos.** Los fallos de formato siguen siendo truncamientos (23/200 con GRPO, 60/200
  con SFT). Sin contarlos, GRPO acierta la etiqueta en el 85,3 % del test nuevo y en el 94,3 %
  de OOD.
- **Por clase** (GRPO, etiqueta / etiqueta + cita, antiguo → nuevo): prohibido 94/92 → 78/76,
  limitado 92/92 → 84/84, mínimo 86/78 → 82/60, alto riesgo 58/54 → 58/48.
- **Dónde estaba la memorización.** Hemos revisado los fallos y las etiquetas del test son
  correctas; lo que falla es el modelo, que se apoyaba en las palabras de train:
  - `emotion_work`: 8/8 → 0/6. Las frases de train dicen «emociones» o «estado emocional». Las
    nuevas describen la emoción sin nombrarla («grado de satisfacción», que el considerando 18
    cita expresamente, o «aburrimiento»), y el modelo responde Anexo III.1.c, mínimo o se
    trunca.
  - `police_rbi_prohibited`: 75 → 56 %. Con «identifica en directo, por su cara» en lugar de
    «reconoce en tiempo real», clasifica como Anexo III.1.a en lugar de Art. 5.1.h.
  - `annex_iii`: 68 → 50 %. Por ejemplo, el polígrafo descrito como «mide las reacciones
    fisiológicas» se confunde con el reconocimiento de emociones (5.1.f).
  - `derogation_chatbot`: 83 → 56 %. El añadido del chatbot con otras palabras ya no le
    recuerda el Art. 50.1.
  - Lo que se mantiene: `chatbot`, `synthetic`, `deep_fake`, `manipulation`, `face_scraping`,
    `biometric_sensitive` y `crime_profiling` siguen al 100 %, y `plain` igual (84 %).

**Qué cambia en las conclusiones.** La cifra de la fase 1 pasa a ser la del test nuevo (75,5 %
de etiqueta, 67,0 % con cita) junto con OOD (83,0 % / 74,0 %). El modelo generaliza a casos
nuevos, pero depende de ciertas palabras clave en emociones e identificación biométrica.
Para corregirlo habría que regenerar train con varias redacciones por hecho jurídico. Eso
obliga a repetir toda la fase 1 (más de 30 h de GPU), así que lo dejamos como trabajo futuro.

Ficheros: `rlm/data/test.jsonl` y `test_ood.jsonl` (nuevos), `test_v1.jsonl` y
`test_ood_v1.jsonl` (antiguos), `reports/eval_test*.json` (nuevos) y `eval_test*_v1.json`
(antiguos), `reports/phase1_data_audit.json`, `logs/eval_test_v2.log`.

---

## Fase 3 · Conocimiento (RAG)

### 2026-11-23 · Fase 3 · Desde cero: dorado, troceados, λ, reranker y «No lo sé»

**Punto de partida.** Solo el corpus (149 documentos, 1,76 M caracteres). El código de la fase se
escribe de nuevo, sin reutilizar nada de las fases 1 y 2. Hardware: la porción MIG de
16 GB de la H200.

**Conjunto dorado.** Se escribió leyendo el corpus. Son 60 preguntas con respuesta y 10 sin ella
en `rag/gold/gold.jsonl`, y otras 15 + 15 distintas en `rag/gold/calibration.jsonl`, solo para el
umbral. Las preguntas están parafraseadas para no regalarle la victoria a BM25. Cada una lleva
la cita literal que la responde, y un fragmento cuenta como relevante si cubre la mitad de esa
cita. Las 75 citas aparecen en el corpus (`tests/test_rag.py`). Para las 10 sin respuesta se
comprobó con `grep` que el corpus no contiene la información.

**Recuperación** (`uv run python -m rag.evaluate`, `logs/phase3_retrieval.log`). Se probaron 8
troceados con los 3 retrievers y λ de 0 a 1 en pasos de 0,1:

| Troceado | Denso | BM25 | Híbrido (λ*) | MRR con val. cruzada |
|---|---|---|---|---|
| recursive-500 | 0,323 | 0,235 | 0,361 (0,9) | 0,354 |
| recursive-1000 | 0,408 | 0,265 | 0,438 (0,9) | 0,438 |
| recursive-1500 | 0,391 | 0,310 | 0,451 (0,7) | 0,436 |
| semantic-80 / 90 / 95 | 0,418 / 0,400 / 0,393 | 0,319 / 0,311 / 0,332 | 0,444 / 0,454 / 0,445 (0,7) | 0,432 / 0,454 / 0,415 |
| recursive-1000+title | 0,434 | 0,291 | 0,468 (0,7) | **0,468** |
| semantic-90+title | 0,367 | 0,378 | **0,478** (0,5) | 0,456 |

(MRR@10.) Esperaba que el semántico ganara al recursivo, y no gana: a igual tamaño medio quedan
a 0,003. El corpus ya viene troceado por artículo y apartado, así que el recursivo, que corta
primero por párrafos, ya respeta la estructura. Lo que sí mejora siempre es anteponer el
título del documento (+0,03). λ se eligió con validación cruzada en 5 pliegues para no elegirlo y
medirlo con las mismas preguntas. **Decisión: `recursive-1000+title`, λ = 0,7.** Tiene la mejor
cifra con validación cruzada y el mismo λ en los cinco pliegues. `semantic-90+title` tiene mejor
MRR directo, pero su λ cambia según el pliegue. El intervalo de confianza al 95 % de R@5 es
[0,47; 0,73], y diferencias de ±0,02 no significan nada.

**Instrucción en la consulta** (`--no-instruction`, `logs/phase3_retrieval_noinstr.log`). Quitarla
cambia el MRR del híbrido de 0,438 a 0,420 con `recursive-1000` y de 0,478 a 0,486 con
`semantic-90+title`. Es un efecto pequeño y de signo variable, menos de lo que esperaba. Se
mantiene la instrucción.

**Fallos de recuperación.** De los 16 fallos en el top-10, varios son de las directrices de
prácticas prohibidas: tienen 778 fragmentos, frente a los 19 del Art. 5, y responden a la pregunta
igual de bien, pero el dorado solo acepta el artículo. Los reales son g54 (el Art. 49 se parece
más que el 22) y g59 y g60, preguntas en español con la respuesta solo en los borradores en inglés.

**Umbral del «No lo sé»** (`uv run python -m rag.calibrate`). Se calibró con el conjunto aparte y
se aplicó sin tocar al dorado. Con la mejor P(sí) del reranker, el umbral queda en 0,9932: en el
dorado responde al 93 % de las preguntas con respuesta y se abstiene en el 80 % de las que no la
tienen. Con el coseno denso como umbral, 77 % y 60 %: no separa.

**Respuestas** (`uv run python -m rag.evaluate_answers`, `logs/phase3_answers.log`). Primero se
lanzó con Qwen3-8B como juez y se quedó sin memoria al cargarlo junto a Qwen3-4B. El juez pasó a
ser el propio generador, y por eso se revisaron a mano 20 veredictos (18 de acuerdo; los dos
desacuerdos son de un juez blando):

| Variante | Contexto | Correcta | Fiel | Citas válidas | Abst. falsa | Abst. sin respuesta |
|---|---|---|---|---|---|---|
| híbrido top-5 | 60 % | 75 % | 85 % | 100 % | 3 % | 80 % |
| + reranker | 67 % | 83 % | 88 % | 100 % | 2 % | 80 % |
| + reranker + umbral | 67 % | 78 % | 83 % | 100 % | 7 % | 90 % |

El reranker es la mejora clara. El umbral gana una abstención (u01) a costa de tres respuestas
correctas (g06, g30, g33). En este dorado no compensa, pero se mantiene porque una respuesta
legal inventada cuesta más que un «No lo sé». La alucinación que pasa las dos barreras es u02:
del «acceso público y gratuito» a la base de datos el modelo deduce que el registro es gratis.

**Endpoint.** `POST /rag` probado con la API real, con los tres retrievers y `top_k` 3, 5 y 50. Al
probarlo salió un fallo de memoria del reranker: calculaba los logits del vocabulario completo
en todas las posiciones (lote × longitud × 151k). Se arregló con `logits_to_keep=1`, que no cambia
las puntuaciones. Con todo cargado ocupa 13,4 GB. Queda abierto que `/health` carga las fases 1 a 3
a la vez (~23 GB) y no cabe en 16 GB.

Ficheros: `rag/gold/*.jsonl`, `reports/phase3_retrieval.json`, `phase3_lambda_sweep.png`,
`phase3_gate.json` y `.png`, `phase3_answers.json` y `phase3_answers_*.jsonl`,
`logs/phase3_*.log`.

## Fase 4 · Agente y API

### 2026-11-18 · API · La API arranca siempre, aunque falten fases

**Qué queríamos saber.** Cómo trabajar las cuatro fases en paralelo sin que una fase sin
terminar impida probar las demás desde la API.

**Qué hicimos.** Restaurar `api/` y Docker desde la plantilla del curso y cambiar
`api/backends.py`: cada fase se carga la primera vez que se usa, y si su módulo todavía no
existe la API responde 501 con el nombre de la fase en vez de no arrancar.

**Qué pasó.** `uv run arca-api` arranca con todas las fases pendientes y `/health` dice cuáles
faltan. `tests/test_api.py` lo comprueba.

**Qué concluimos.** Cada fase se puede probar en cuanto está, sin esperar a las demás.

### 2026-11-22 · Fase 4 · Prompts y memoria

**Qué queríamos saber.** Cómo presentar las herramientas al modelo y cómo evitar que la
conversación crezca hasta no caber en el contexto.

**Qué hicimos.**
- Prompt ReAct en dos versiones (`agent/prompts.py`): nativa, con las herramientas en la
  plantilla de chat de Qwen3 (la que se usa por defecto), y de texto, pegadas en el prompt como
  en clase. Reglas del dominio: qué herramienta usar para qué y responder «No puedo responder»
  si no hay datos. **Sin ejemplos de argumentos**, porque los modelos pequeños los copian; se
  deja preparada una versión con ejemplo (`ARCA_AGENT_RULES=example`) para comprobarlo.
- Memoria con presupuesto de 9000 tokens (`agent/memory.py`): la tarea se queda siempre; los
  últimos 6 mensajes van enteros; los resultados viejos de herramientas se recortan a 600
  caracteres; si aún no cabe, lo antiguo se resume con el propio cerebro. Con `session_id` la
  memoria se conserva entre peticiones.

**Qué pasó.** 7 tests de la memoria: recorte, resumen, mensajes fijos y presupuesto.

**Qué concluimos.** Resumir antes que truncar a ciegas, porque un resultado de herramienta
viejo puede tener la cifra que hace falta al final. Quedan sin medir con modelo real la versión
con ejemplo y la memoria en conversaciones largas (ver la entrada del 28-nov).

### 2026-11-22 · Fase 4 · Banco de 20 tareas y evaluación

**Qué queríamos saber.** Cómo medir el agente de forma automática, sin revisar respuestas a mano.

**Qué hicimos.** `agent/bench/build_tasks.py` genera `tasks.jsonl`: 20 tareas en español que
obligan a encadenar al menos dos herramientas (clasificar + multa ×5, clasificar + citar ×4,
buscar + calcular ×5, clasificar + informe ×2, dos multas ×2) y 2 imposibles. Cada una lleva
una comprobación automática (expresiones regulares e importes con formatos de euro tolerantes).
Las respuestas esperadas se calcularon con el motor de reglas, no a mano. `agent/evaluate.py`
mide éxito con intervalo de Wilson al 95 %, uso de las herramientas requeridas, pasos, tokens,
tiempo y motivo de parada, y guarda tras cada tarea (`--resume`).

**Qué pasó.** 6 tests de las comprobaciones y del resumen.

**Qué concluimos.** Con 20 tareas los intervalos son anchos (un 90 % va de 70 a 97): las
diferencias pequeñas entre configuraciones no serán significativas, y así se dirá.

### 2026-11-22 · Fase 4 · Bucle ReAct, cerebros y visor de trazas

**Qué queríamos saber.** Cómo hacer un bucle que no se rompa con las salidas imperfectas de un
modelo pequeño.

**Qué hicimos.**
- Bucle propio, sin frameworks (`agent/react_agent.py`, `toolbox.py`). Una acción por paso; la
  generación se corta en `</tool_call>` para que el modelo no se invente la observación.
  Cualquier error (herramienta desconocida, argumentos que faltan o sobran, JSON roto,
  excepción, tiempo agotado) vuelve al modelo como observación. Tiempo máximo por herramienta,
  detección de bucles (3 llamadas iguales seguidas), límite de pasos y el informe PDF solo si
  la tarea lo pide.
- Tres cerebros intercambiables (`agent/brains.py`): `base` (Qwen3-0.6B), `rlm` (el mismo con
  el adaptador de la fase 1) y `thinking` (Qwen3-1.7B con razonamiento). `base` frente a `rlm`
  aísla el efecto del entrenamiento.
- Visor (`agent/ui.py`): cada paso de la traza en colores, llamando a la API.
- Campos opcionales nuevos en `api/schemas.py`, sin tocar los obligatorios: `session_id` en la
  petición (memoria entre peticiones), y `stop_reason` y `memory_compressions` en la respuesta.

**Qué pasó.** 14 tests del bucle con un cerebro falso que devuelve salidas preparadas, y 2 del
visor.

**Qué concluimos.** El bucle está probado sin GPU. `agent/connectors.py` queda como el único
punto que depende de cómo están escritas las fases 2 y 3.

### 2026-11-23 · Fase 4 · Conexión con las fases 2 y 3 y despliegue en la DGX

**Qué queríamos saber.** Si el agente funciona con las herramientas reales y si la API completa
cabe en nuestra GPU.

**Qué hicimos.** `connectors.py` envuelve las 5 herramientas de la fase 2 tal cual y añade
`search_knowledge_base`, que usa solo la búsqueda del RAG (la respuesta la escribe el agente);
dentro de la API comparte el buscador con `/rag`, así que se carga una vez. `api/warmup.py` hace
una llamada a cada endpoint para cargar los modelos antes de una demo. La API se lanza en el
puerto 8077 (el 8000 lo usaba otro equipo) y, para verla en el navegador a través del proxy de
la DGX, lee su dirección de `ARCA_API_ROOT_PATH`.

**Qué pasó.** Con todas las fases en local, las cuatro respondían 500
(`CUBLAS_STATUS_ALLOC_FAILED`): la sesión es un trozo MIG de 16 GB y dos Qwen3-4B (fases 2 y 3),
embedder, reranker y los cerebros no caben. Con las fases 2 y 3 generando en el servidor central
(cambio de Victoria), la API ocupa unos 9 GB y `api/warmup.py` da las 5 llamadas correctas.

**Qué concluimos.** Para la demo basta la GPU de 16 GB si lo que genera texto largo va al
servidor central. 319 tests en verde tras unir las cuatro fases.

### 2026-11-23 · Fase 4 · Primera prueba real del agente

**Qué queríamos saber.** Si el agente encadena bien las herramientas con un modelo real.

**Qué hicimos.** Caso: «Un banco que factura 3.000 millones usa un modelo de solvencia para
hipotecas. Clasifícalo y calcula la multa máxima», con el cerebro `thinking`.

**Qué pasó.** La multa sale bien (90 M€: la calcula la herramienta), la clasificación no:
1. Busca un anexo antes de clasificar y se lo inventa (III.4.a, empleo; lo correcto es III.5.b).
2. Llama a `classify_risk` con los 40 hechos posibles y **escribe él mismo el resultado**
   dentro de la llamada (`"label": "alto_riesgo"`, `"reasons": …`).
3. El JSON lleva una `}` de más, la llamada falla, no reintenta y responde con lo inventado.

Dos cambios: el parser lee la primera llamada válida aunque sobre algo detrás
(`json.JSONDecoder().raw_decode`), y reglas nuevas en el prompt (clasificar antes de citar,
poner solo los hechos ciertos, reintentar tras un error, no responder con nada que no haya
devuelto una herramienta). Repetido: ahora clasifica primero, pero pone todos los hechos a
`false` y sale `riesgo_minimo`.

**Qué concluimos.** El bucle y las herramientas funcionan; falla el cerebro. Traducir una
descripción a 40 hechos es demasiado para un modelo de 1.7B.

### 2026-11-23 · Fase 4 · Comparación de cerebros en las 20 tareas

**Qué queríamos saber.** ¿Ayuda haber entrenado el modelo para razonar cuando lo ponemos a
actuar? ¿Cuánto importa el tamaño del cerebro?

**Qué hicimos.** `uv run python -m agent.evaluate --brains remote thinking rlm base`, con el
mismo bucle, las mismas herramientas y `max_steps = 10`. `remote` es el modelo central de la
universidad (entrada «El agente con el modelo central», en el proyecto final).

**Qué pasó.**

| Cerebro | Éxito (IC 95 %) | Herramientas requeridas | Pasos | Tokens | Segundos |
|---|---|---|---|---|---|
| `remote` (Qwen3.8-27B) | 90 % (70-97) | 80 % | 3,2 | 3 896 | 6,8 |
| `thinking` (1.7B) | 30 % (15-52) | 60 % | 3,5 | 4 951 | 91,1 |
| `rlm` (0.6B + fase 1) | 10 % (3-30) | 10 % | 6,2 | 9 824 | 140,4 |
| `base` (0.6B) | 5 % (1-24) | 20 % | 2,15 | 1 781 | 8,3 |

- `base` casi no usa herramientas: en 18 de 20 tareas responde directamente.
- `rlm` sí las usa, pero se atasca: 6 bucles detectados y 6 tareas sin pasos. La fase 1 lo
  entrenó para razonar y clasificar en un turno, no para llamar herramientas. Las protecciones
  del bucle hicieron su trabajo.
- Los 2 fallos de `remote` tienen la misma causa: marca `emotion_recognition` cuando la tarea
  habla de vigilar un comportamiento. Examen online que detecta si se copia → dice prohibido
  (Art. 5.1.f) y es alto riesgo (Anexo III.3.d), con multa de 15 M y no de 35 M. Detector de
  mentiras en asilo → alto riesgo por III.1.c (emociones) cuando es un polígrafo (III.7.a).

**Qué concluimos.** El tamaño del modelo decide: con el mismo bucle se pasa del 5 % al 90 %.
`base` frente a `rlm` (5 % frente a 10 %) no es concluyente con 20 tareas: los intervalos se
solapan. Quitar el razonamiento no se midió por separado: `thinking` frente a `base` mezcla
tamaño y razonamiento.

### 2026-11-24 · API · Evaluación en vivo en clase

**Qué queríamos saber.** Si la API aguanta las preguntas de los profesores en directo.

**Qué hicimos.** Levantar la API en una sesión nueva de la DGX, calentarla con
`api/warmup.py` y pasar la dirección de `/docs`.

**Qué pasó.**
- La API nueva no arrancaba (`address already in use`): una API de una sesión anterior seguía
  ocupando el 8077, y una variable `ARCA_API_PORT` que quedaba en la terminal pisaba la del
  `.env`. Se levantó con `uvicorn` y el puerto y la dirección escritos en la orden (8093).
- Ya caliente, las cinco llamadas del calentamiento tardan 0-10 s (agente: 6,6 s).
- Las primeras peticiones lentas de los profesores no iban a nuestra API sino a la de otro
  equipo: la dirección del proxy de la DGX solo funciona con sesión de Comillas abierta.

**Qué concluimos.** Para la corrección hace falta lo que pide el enunciado: exponer la API con
ngrok y dar esa URL. Antes de cada demo: parar las APIs antiguas, comprobar en `/health` el
nombre del equipo y calentar.

### 2026-11-28 · Fase 4 · Agente JSON frente a agente de código

**Qué queríamos saber.** Si escribir las acciones como código (CodeAct) ahorra pasos o sube el
acierto frente a nuestro agente JSON.

**Qué hicimos.** `agent/code_agent.py`: el `CodeAgent` de smolagents con las mismas 6
herramientas (pasan por el mismo `Toolbox`, con las mismas comprobaciones), las mismas reglas,
el mismo cerebro `remote` y las mismas 20 tareas.
`uv run python -m agent.code_agent --out reports/phase4_code_eval.json`.

**Qué pasó.**

| Agente | Éxito (IC 95 %) | Herramientas requeridas | Pasos | Tokens | Segundos |
|---|---|---|---|---|---|
| JSON | 90 % (70-97) | 80 % | 3,2 | 3 896 | 6,8 |
| Código | 90 % (70-97) | 70 % | 3,25 | 20 140 | 13,1 |

Fallan las mismas dos tareas, las de reconocimiento de emociones.

**Qué concluimos.** El formato de la acción no cambia el acierto: el fallo es de comprensión
del caso. Lo que dice CodeAct no se cumple aquí: no ahorra pasos, porque las tareas necesitan
2-3 herramientas y el modelo prefiere mirar cada resultado antes de seguir. El agente de código
gasta 5 veces más tokens y el doble de tiempo, sobre todo por el prompt de smolagents, que se
repite en cada paso. Para este problema, JSON es igual de bueno y mucho más barato.

**Sin hacer.** La ablación del prompt (nativo o texto, con o sin ejemplo de argumentos) y una
prueba de la memoria con conversaciones largas. Ninguna tarea del banco llega al presupuesto
de 9000 tokens, así que la compresión solo está comprobada con los tests.

## Proyecto final · Mejoras tras probar las cuatro fases

### 2026-11-23 · Fase 4 · El agente con el modelo central (`remote`)

**Qué queríamos saber.** Si el fallo del agente con el 1.7B era del bucle o del cerebro.

**Qué hicimos.** Un cuarto cerebro, `remote`: el modelo central de la universidad
(Qwen3.8-27B-FP8 en vLLM), con el mismo cliente que ya usan `/tools` y `/rag` (`api/llm.py`).
No ocupa GPU propia. Pasa a ser el cerebro por defecto de `/agent`.

**Qué pasó.** En el caso del banco, con el mismo bucle y las mismas herramientas:
`classify_risk(annex_iii_use_cases=["5.b"])` → alto riesgo, Anexo III.5.b →
`compute_max_fine` → 90 M€ → respuesta completa en 3 pasos. En las 20 tareas, 90 % frente al
30 % de `thinking` (tabla en la entrada de la comparación de cerebros).

**Qué concluimos.** El agente estaba bien; le faltaba cerebro. Con `remote` la API completa
cabe en la GPU de 16 GB, porque las tres fases que generan texto largo lo hacen en el servidor.

### 2026-11-24 · Fase 1 · El adaptador LoRA se fusiona al cargar

**Problema.** `/reasoning` y el cerebro del agente con el adaptador de la fase 1 cargaban el
adaptador sin fusionar (`PeftModel` sin `merge_and_unload`). Cada capa lineal hacía, además de
`x·W`, las dos multiplicaciones de LoRA (`x·A·B`) en cada token generado, y eso son siete
proyecciones por bloque y 28 bloques. Con una sola pregunta, como en la API, Qwen3-0.6B iba a
36 tok/s.

**Arreglo.** Se carga el modelo base en fp32, se fusiona `W + BA` y se pasa a bf16 al final
(`rlm/inference.py`, `agent/brains.py`). La misma pregunta va a **70 tok/s**. Fusionar en bf16
redondea `W + BA` otra vez y se descartó.

**Reevaluación** (test nuevo, greedy, 1536 tokens, lotes de 16, la misma GPU):

| Carga | Etiqueta | Etiqueta + cita | Formato | Tokens | Tiempo |
|---|---|---|---|---|---|
| sin fusionar | 75,5 % | 67,0 % | 88,5 % | 713 | 19,2 min |
| fusión en bf16 | 71,5 % | 65,5 % | 87,0 % | 751 | — |
| **fusión en fp32 → bf16** | **73,0 %** | **67,0 %** | 86,5 % | 716 | 19,5 min |

Sin fusionar se reproduce exactamente la cifra publicada. Con la fusión, ninguna de las 200
salidas es idéntica: un cambio de redondeo basta para que un razonamiento largo en greedy tome
otro camino. El nivel, sin embargo, se mantiene. Frente a sin fusionar, la fusión en fp32 falla
23 problemas que antes acertaba y acierta 18 que antes fallaba (McNemar exacto p = 0,53), y en
etiqueta + cita queda igual. En lotes de 16 no hay ganancia de tiempo porque la GPU ya va llena,
así que la mejora es para generar de una en una, que es lo que hacen la API y el agente.
**La cifra de la fase 1 sigue siendo 75,5 %; el endpoint sirve el modelo fusionado (73,0 %,
diferencia no significativa).**

### 2026-11-24 · Fase 3 · Corpus completo y reevaluación

**Problema** (detectado el 23 nov). El Markdown del Reglamento se escribía
desde el árbol de `ai_act_text`, que solo guarda los hijos de cada unidad. Se perdían unos
3.700 caracteres en 19 ficheros: el Anexo VI vacío, la entrada en vigor del Art. 113, los
puntos 1-2 y la frase de entrada del 3.1 del Anexo VII, y las frases de entrada de los Arts. 3,
16, 66, 108 y 110 y de casi todos los anexos. En otros 34 ficheros los subpárrafos quedaban
pegados en una línea.

**Arreglo.** `rag/download_corpus.py` recorre el XHTML en orden. Los 126 ficheros de artículos
y anexos conservan ahora todos los caracteres del XHTML y en el mismo orden
(`tests/test_download_corpus.py` lo comprueba con un extracto). Las directrices salen idénticas.

**Reevaluación** (`rag.evaluate`, `rag.calibrate`, `rag.evaluate_answers`; ~40 min en total):

| | Antes | Ahora |
|---|---|---|
| Fragmentos `recursive-1000+title` | 2579 | 2589 |
| Híbrido λ = 0,7: R@5 / MRR@10 / MRR con val. cruzada | 0,60 / 0,468 / 0,468 | 0,63 / 0,476 / 0,476 |
| `semantic-90+title`: MRR directo / con val. cruzada | 0,478 / 0,456 | 0,475 / 0,461 |
| Umbral del reranker | 0,9932 | 0,9939 |
| Dorado con umbral: responde / se abstiene | 93 % / 80 % | 93 % / 90 % |
| Respuestas híbrido / + reranker / + umbral: correctas | 75 / 83 / 78 % | 77 / 83 / 78 % |

Casi nada cambia porque el dorado apenas pregunta por el texto perdido. La decisión sale
reforzada: `recursive-1000+title` pasa a ser también la mejor en MRR directo, y λ = 0,7 se
mantiene en los cinco pliegues. El umbral sigue cambiando las mismas tres respuestas correctas
(g06, g30, g33) por la misma abstención (u01). `ARCA_RAG_MIN_SCORE` pasa a 0,9939. El
experimento sin instrucción en la consulta no se repitió.

### 2026-11-26 · Fase 2 · El árbol de `lookup_ai_act` ya no pierde texto

**Problema.** En el Anexo VII, la frase de entrada del 3.1 («La solicitud del proveedor
incluirá:») y la primera frase del 3.2 van en un `<span>` junto a tablas o párrafos, y `_items`
solo leía los bloques (`<p>`, `<table>`, `<div>`). **Arreglo.** El texto suelto entre bloques se
guarda como un párrafo más, en su sitio. Ahora el árbol de cada artículo y anexo tiene las
mismas palabras que el corpus. Frente a antes, solo cambia el Anexo VII, y el benchmark de la
fase 2 no lo cita, así que sus cifras no cambian.

### 2026-11-26 · Fase 3 · Troceado distinto para cada carpeta

**Hipótesis.** Los artículos ya vienen troceados por apartado y les va bien el recursivo; las
directrices son prosa larga y podrían ir mejor con el semántico. `ARCA_RAG_CHUNKING` acepta
ahora una configuración por carpeta (`aiact:recursive-1000+title,directrices:semantic-90+title`,
con `*:` para el resto). Hecho con `rag.evaluate`, con el mismo dorado:

| Troceado | Fragmentos | R@5 | MRR@10 (λ*) | MRR con val. cruzada | λ por pliegue |
|---|---|---|---|---|---|
| recursive-1000+title | 2589 | 0,63 | 0,476 (0,7) | **0,476** | 0,7 ×5 |
| semantic-90+title | 1686 | 0,62 | 0,475 (0,6) | 0,461 | 0,5-0,7 |
| aiact recursivo + directrices semántico | 1976 | 0,68 | **0,483** (0,7) | 0,465 | 0,7-0,8 |

Con λ = 0,7 en los dos, el MRR del troceado por carpeta mejora en 8 preguntas y empeora en 3, y
la diferencia es +0,007, con un intervalo de confianza al 95 % (bootstrap pareado) de
[−0,018; +0,033]. Con validación cruzada queda por debajo, y su λ cambia según el pliegue.
**Decisión: se mantiene `recursive-1000+title`.** La opción por carpeta queda disponible.
### 2026-11-28 · Fase 2 · El modelo de la Fase 1 como modelo de herramientas

**Qué queríamos saber.** Si el Qwen3-0.6B de la Fase 1 podría hacer la Fase 2, o si hacía falta
un modelo mayor.

**Qué hicimos.** El mismo banco de 34 casos con Qwen3-0.6B (sin adaptador), plantilla nativa y
sin razonamiento: `uv run python -m tool_use.evaluate --model Qwen/Qwen3-0.6B --out
reports/phase2_eval_qwen3_0.6b.json`.

**Qué pasó.** Selección 76,5 %, argumentos 35 %, etiqueta 10 %, respuesta correcta 21 %
(frente a 97 %, 85 %, 80 % y 89 % con Qwen3-4B).

**Qué concluimos.** Elige la herramienta con frecuencia, pero no rellena sus argumentos: el
0,6B no sirve para esta fase, y por eso se usa Qwen3-4B.

### 2026-11-29 · Fase 2 · El banco con el modelo central

**Qué queríamos saber.** Si el 100 % de respuestas correctas del modelo central en la Fase 2
(apuntado el 23 nov en `tool_use/README.md`) se reproduce y queda guardado en `reports/`.

**Qué hicimos.** El banco de 34 casos con `ARCA_TOOLS_BACKEND=openai` (qwen3.8-27b-fp8, plantilla
nativa, sin razonamiento): `uv run python -m tool_use.evaluate --out reports/phase2_eval_remote.json`.

**Qué pasó.** Selección 100 %, argumentos 94,1 %, cadenas 100 %, etiqueta 100 %, respuesta
correcta 100 %; 1,97 turnos y 7,4 s por caso. Los dos casos con argumentos distintos de los
esperados (classify-07 y classify-08) tienen la etiqueta bien: el modelo añade hechos ciertos que
el caso no pide.

**Qué concluimos.** Se reproduce. Con este modelo el banco se queda corto: casi todo sale bien y ya
no distingue entre configuraciones.

### 2026-11-29 · Fase 3 · Respuestas generadas por el modelo central

**Qué queríamos saber.** Cómo responde el RAG cuando genera el modelo central, que hasta ahora solo
se había probado con cuatro preguntas en la API.

**Qué hicimos.** `rag.evaluate_answers` acepta `--remote`: genera en el servidor `LLM_*` y el juez
sigue siendo Qwen3-4B en local, el mismo que puntuó la versión local, para que las cifras sean
comparables. Los `.jsonl` de cada variante toman el nombre de `--out`, así que no pisan los locales.
`uv run python -m rag.evaluate_answers --remote --min-score 0.9939 --out reports/phase3_answers_remote.json`

**Qué pasó.** El mismo dorado de 70 preguntas:

| Variante | Contexto | Correcta (local → remoto) | Fiel | Citas válidas | Cita la evidencia | Abst. falsa | Abst. sin respuesta |
|---|---|---|---|---|---|---|---|
| hybrid | 63 % | 77 → 83 % | 88 % | 100 % | 62 % | 10 % | 80 % |
| rerank | 67 % | 83 → 92 % | 92 % | 100 % | 67 % | 7 % | 90 % |
| full | 67 % | 78 → 85 % | 87 % | 100 % | 62 % | 12 % | 100 % |

**Qué concluimos.** El modelo central mejora las respuestas en las tres variantes sin cambiar la
recuperación (el contexto es el mismo), y con el umbral se abstiene en las 10 preguntas sin
respuesta (antes, 9). El umbral sigue costando algunas respuestas correctas (abstención falsa del
12 %).

### 2026-11-29 · API · Latencia y concurrencia

**Qué queríamos saber.** Cuánto tarda cada endpoint y si la API atiende más consultas cuando llegan
varias a la vez.

**Qué hicimos.** `api/load_test.py` manda la consulta de `api/warmup.py` 8 veces de una en una y 8
con 4 a la vez, tras una llamada de calentamiento que no cuenta. API en la DGX con
`ARCA_TOOLS_BACKEND=openai` y `LLM_BACKEND=openai`:
`uv run python -m api.load_test --url http://localhost:8093`.

**Qué pasó.**

| Endpoint | Genera en | Mediana 1 / 4 a la vez | Consultas por minuto 1 → 4 |
|---|---|---|---|
| /reasoning | nuestra GPU (0,6B) | 4,3 / 28,5 s | 14 → 8 |
| /tools | servidor central | 4,8 / 9,1 s | 12,5 → 25 |
| /rag | servidor central | 3,2 / 5,0 s | 18,5 → 41 |
| /agent | servidor central | 12,9 / 20,8 s | 4,5 → 11 |

`/reasoning` genera unos 300 tokens a 69,5 tokens/s, lo que confirma la medida tras fusionar el LoRA.

**Qué concluimos.** Lo que genera en el servidor central escala (vLLM agrupa las peticiones). La
Fase 1, con transformers en nuestra GPU, no: las peticiones compiten por la GPU y atiende menos que
de una en una. En producción habría que servirla con vLLM o detrás de una cola.
