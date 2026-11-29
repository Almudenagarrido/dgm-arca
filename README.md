# ARCA

**Agente con Razonamiento, Conocimiento y Acción** para la clasificación de sistemas de IA según
el AI Act (Reglamento (UE) 2024/1689). Proyecto final de Modelos Generativos Profundos (MIA,
ICAI).

A partir de la descripción de un sistema en lenguaje natural, ARCA lo clasifica como prohibido,
de alto riesgo, de riesgo limitado o de riesgo mínimo, citando el artículo o el punto del anexo
que lo justifica. También consulta el texto del reglamento, responde preguntas sobre él y sobre
las directrices de la Comisión, y calcula la multa máxima por un incumplimiento.

**Usuario.** Responsables de *compliance* y abogados que evalúan los sistemas de IA de su
empresa, una tarea que hoy se hace leyendo a mano el reglamento y las directrices de la Comisión.

**Demo.** Durante la evaluación, la API está disponible en
<https://chalice-oasis-landowner.ngrok-free.dev/docs>, donde cada endpoint se puede probar desde
el navegador. Las instrucciones para levantarla en local están en [Levantarlo](#levantarlo).

**Informe técnico.** [`docs/informe.pdf`](docs/informe.pdf) recoge el problema, la arquitectura,
los resultados de cada fase y las mejoras del proyecto final.

![Arquitectura de ARCA](docs/arquitectura.svg)

| Fase | Endpoint | Resultado principal |
|---|---|---|
| 1 · Razonamiento | `POST /reasoning` | Etiqueta correcta: base 26,5 % → SFT 63 % → **GRPO 75,5 %** (fuera de distribución, 83 %) |
| 2 · Herramientas | `POST /tools` | Respuesta correcta: **89 %** con herramientas, 11 % sin ellas (34 casos) |
| 3 · Conocimiento | `POST /rag` | **78 %** de respuestas correctas, 100 % de citas válidas, «No lo sé» en el 90 % de las preguntas sin respuesta |
| 4 · Agente | `POST /agent` | **90 %** de 20 tareas de varias herramientas con el modelo central; 5-30 % con los modelos pequeños |

Con el modelo central (Qwen3.8-27B), la Fase 2 alcanza el **100 %** y la Fase 3 el **85 %** (ver
[Proyecto final](#proyecto-final--mejoras)). Todas las cifras proceden de los informes de
[`reports/`](reports/), y su evolución está documentada en el cuaderno de experimentos,
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## La pieza común: el motor de reglas

`rlm/aiact_rules.py` aplica la precedencia del reglamento sobre la descripción estructurada de un
sistema (`SystemProfile`):

1. Art. 5, prácticas prohibidas → `prohibido`.
2. Art. 6.1 y Anexo I, componente de seguridad de un producto regulado → `alto_riesgo`.
3. Anexo III, salvo las excepciones del Art. 6.3 (que nunca se aplican si hay elaboración de
   perfiles) → `alto_riesgo`.
4. Art. 50, obligaciones de transparencia (chatbots, deepfakes, contenido generado) →
   `riesgo_limitado`.
5. Todo lo demás → `riesgo_minimo`.

Devuelve la etiqueta y los artículos que la justifican. Se usa tres veces: genera y etiqueta los
datos de la fase 1, hace de verificador en sus recompensas y es la herramienta `classify_risk` de
la fase 2. Ninguna etiqueta del proyecto se anota a mano: todas salen de este código, que tiene
sus propios tests.

---

## Fase 1 · Razonamiento (`/reasoning`)

El objetivo es que un modelo pequeño, Qwen3-0.6B, razone antes de responder: primero escribe su
razonamiento entre `<think>…</think>` y después da la etiqueta y el artículo entre
`<answer>…</answer>`. Se sigue el camino de DeepSeek-R1 a pequeña escala: arranque en frío con
trazas de un profesor (SFT) y después aprendizaje por refuerzo con recompensas verificables (GRPO).

Cada prueba y cada decisión, con sus cifras, está en el cuaderno
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

### Cómo se construye

```
generate_aiact.py ──► train / test / test_ood  (etiquetados por el motor de reglas)
        │
distill.py  Qwen3-8B (thinking) genera 4 trazas por problema ──► el verificador descarta las malas
        │
train_sft.py   LoRA sobre las trazas que sobreviven      ──► adaptador SFT
        │
train_grpo.py  GRPO desde el SFT con 3 recompensas       ──► adaptador final (ARCA_RLM_ADAPTER)
        │
evaluate.py / plots.py   pass@1 base vs SFT vs GRPO, curvas de recompensa y longitud
```

`rlm/generate_aiact.py` genera 1000 problemas de entrenamiento, 200 de test y 100 fuera de
distribución (OOD), repartidos a partes iguales entre las cuatro etiquetas. Cada problema sale de
un perfil del sistema y una plantilla de redacción. La primera versión del test compartía frases
con train en el 96 % de los casos y daba resultados inflados, así que se reescribió para que no
comparta ninguna. El OOD es de educación, un dominio que no aparece en el entrenamiento.

`rlm/distill.py` pide a Qwen3-8B 4000 trazas y se queda con las que tienen el formato, la
etiqueta y el artículo correctos, que son el 77,5 %. Como mucho se guardan 2 por problema, para
que los fáciles no dominen, y quedan 1758. Un segundo pase con 8 muestras sobre los 79 problemas
sin ninguna traza válida rescata 44 más, y el SFT se entrena con 1825 trazas de 965 problemas.

GRPO usa tres recompensas (`rlm/rewards.py` y `rlm/aiact_rewards.py`). La de formato comprueba
que la respuesta respeta `<think>` y `<answer>`. La de exactitud compara la etiqueta con la del
motor de reglas. La tercera, propia del dominio, premia citar el artículo que justifica la
etiqueta: a un responsable de compliance una etiqueta sin su base legal no le sirve de mucho.

`rlm/grpo_step.py` implementa a mano, sin TRL, un paso del algoritmo: ventajas normalizadas por
grupo, ratio de políticas, recorte y penalización KL. `tests/test_grpo_step.py` lo comprueba.

### Resultados

Evaluación greedy sobre 200 casos de test y 100 OOD. *Etiqueta + cita* exige además citar el
artículo correcto.

| Modelo | Test: etiqueta | Test: etiqueta + cita | OOD: etiqueta | OOD: etiqueta + cita |
|---|---|---|---|---|
| Qwen3-0.6B base | 26,5 % | 5,0 % | 17,0 % | 0,0 % |
| + SFT | 63,0 % | 51,5 % | 67,0 % | 61,0 % |
| + GRPO | 75,5 % | 67,0 % | 83,0 % | 74,0 % |

El SFT aprende el formato, pero escribe unos 1000 tokens por respuesta, y todos sus fallos de
formato son respuestas que se cortan dando vueltas al mismo paso. GRPO sube la etiqueta 12,5
puntos en test y 16 en OOD, y la cita todavía más. Que mejore más en OOD que en test encaja con
la idea de que el SFT memoriza y el RL generaliza.

Donde más falla es en `alto_riesgo`: 58 % en test y 44 % en OOD. Para acertar ahí hay que
encadenar varias condiciones (las excepciones del Art. 6.3, la elaboración de perfiles) y el
modelo de 0,6B se pierde.

### Pesos

Los adaptadores LoRA no van en git (`rlm/weights/` está en `.gitignore`). Están en el release
[`rlm-weights`](https://github.com/Almudenagarrido/dgm-arca/releases/tag/rlm-weights),
en un archivo de 76 MB con el adaptador final de GRPO (`final_rlm_lora`) y el de SFT
(`sft_lora`), los dos sobre Qwen3-0.6B:

```bash
curl -L -o /tmp/rlm-weights.tar.gz \
  https://github.com/Almudenagarrido/dgm-arca/releases/download/rlm-weights/rlm-weights.tar.gz
mkdir -p rlm/weights && tar -xzf /tmp/rlm-weights.tar.gz -C rlm/weights
```

`.env.example` ya apunta `ARCA_RLM_ADAPTER` a `rlm/weights/final_rlm_lora`. Para entrenarlos de
nuevo hace falta una GPU de 16 GB: ver [`rlm/README.md`](rlm/README.md) y
[`smoke/README.md`](smoke/README.md).

---

## Fase 2 · Herramientas (`/tools`)

Aquí el modelo consulta el texto oficial, calcula multas y escribe informes, cosas que no puede
hacer solo. Es Qwen3-4B con un bucle de tool use escrito a
mano, sin frameworks.

### Las herramientas (`tool_use/tools.py`)

| Herramienta | Tipo | Qué hace |
|---|---|---|
| `lookup_ai_act` | Consulta externa | Descarga el reglamento de la API CELLAR de la UE y devuelve el artículo o el punto del anexo pedido (`Art. 5.1.f`, `Anexo III.4.a`) |
| `classify_risk` | Cálculo | Llama al motor de reglas con los hechos del sistema y devuelve la etiqueta y su base legal |
| `compute_max_fine` | Cálculo | Multa máxima del Art. 99 según el tipo de infracción y la facturación |
| `write_assessment_report` | Acción con efecto | Escribe un informe de evaluación en PDF. Pide confirmación |
| `calculator` | Cálculo | Aritmética acotada (sin `eval`) |

### Cómo funciona el bucle (`tool_use/executor.py`)

1. `registry.py` convierte cada función en un JSON Schema a partir de sus type
   hints y su docstring. Se pasan a la plantilla de chat nativa de Qwen3
   (`apply_chat_template(..., tools=...)`).
2. El modelo responde con texto o con una o varias llamadas
   `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
3. `parser.py` detecta las llamadas, incluidas varias en la misma respuesta
   (paralelas), y separa el `<think>` si lo hay.
4. Pydantic valida los argumentos antes de ejecutar nada. Si fallan,
   el error vuelve al modelo como observación para que se corrija.
5. Cada resultado vuelve como mensaje con rol `tool` y el modelo sigue. Esto se
   repite hasta que da una respuesta final o se alcanza `max_turns` (multi-step).

### Resultados

Banco de 34 casos (`tool_use/bench/cases.jsonl`): clasificar, consultar artículos, calcular
multas, escribir informes, cadenas de varias herramientas y casos que no necesitan ninguna.

| Configuración | Selección | Argumentos | Etiqueta | Respuesta correcta |
|---|---|---|---|---|
| Qwen3-4B con herramientas | 97 % | 85 % | 80 % | 89 % |
| Qwen3-4B con el prompt de las diapositivas | 91 % | 71 % | 80 % | 93 % |
| Qwen3-4B con razonamiento (thinking) | 97 % | 68 % | 70 % | 86 % |
| Qwen3-1.7B con herramientas | 91 % | 53 % | 10 % | 57 % |
| Qwen3-4B sin herramientas | n/a | n/a | 0 % | 11 % |

Sin herramientas, el mismo modelo no acierta ninguna clasificación y solo el 11 % de las
respuestas verificables, porque no se sabe los artículos ni las cuantías de las multas.

Lo que más subió los argumentos fue reescribir las descripciones de las herramientas. Con un
índice de artículos válidos y mensajes de error que explican cómo corregir la llamada, pasaron
del 62 % al 85 %. La plantilla nativa de Qwen3 también da argumentos más precisos que el prompt
de las diapositivas, probablemente porque es el formato con el que se entrenó el modelo.

Son solo 34 casos y cada uno vale 3 puntos, así que las diferencias pequeñas entre filas no son
significativas.

---

## Fase 3 · Conocimiento (`/rag`)

Responde preguntas sobre el reglamento y las directrices de la Comisión con fragmentos del
corpus oficial. Cita cada afirmación y dice «No lo sé» cuando el corpus no tiene la respuesta.
Los detalles y el análisis de fallos están en [`rag/README.md`](rag/README.md).

```
pregunta ─► híbrido 0,7·denso + 0,3·BM25 ─► 30 candidatos ─► Qwen3-Reranker ─► top-k
        ─► ¿P(sí) < 0,9939? ─► «No lo sé» | Qwen3-4B con fragmentos [1]..[k] ─► citas validadas
```

- **Conjunto dorado** escrito leyendo el corpus: 60 preguntas parafraseadas con la cita
  literal que las responde, 10 sin respuesta y otro conjunto de 30 solo para calibrar el
  umbral.
- **Troceado**: el recursivo y el semántico (por distancia entre embeddings de frases
  consecutivas) empatan. El corpus ya viene troceado por artículo y apartado. Lo que sí ayuda
  es anteponer el título del documento. Se usa `recursive-1000+title`.
- **Retrievers**: Qwen3-Embedding-0.6B con instrucción, BM25 e híbrido. λ = 0,7 elegido con
  validación cruzada en 5 pliegues.

| Retriever (`recursive-1000+title`) | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|
| Denso | 0,33 | 0,62 | 0,70 | 0,443 |
| BM25 | 0,17 | 0,48 | 0,57 | 0,296 |
| Híbrido λ = 0,7 | 0,37 | 0,63 | 0,73 | 0,476 |

| Respuestas (70 preguntas) | Correcta | Fiel | Citas válidas | Se abstiene sin respuesta | Abstención falsa |
|---|---|---|---|---|---|
| Híbrido top-5 | 77 % | 80 % | 100 % | 80 % | 3 % |
| + reranker | 83 % | 88 % | 100 % | 80 % | 2 % |
| + reranker + umbral (`/rag`) | 78 % | 85 % | 100 % | 90 % | 7 % |

El reranker es la pieza que más aporta. El umbral, calibrado con su propio conjunto, cambia
tres respuestas correctas por una abstención más. Se mantiene porque una respuesta legal
inventada es peor que un «No lo sé». «Correcta» y «fiel» las decide Qwen3-4B como juez, revisado
a mano en 20 casos (coincide en 18 y peca de blando).

---

## Fase 4 · Agente (`/agent`)

Junta las tres fases en un bucle ReAct: el modelo piensa, llama a una herramienta, lee el
resultado y repite hasta dar la respuesta final. Detalle en [`agent/README.md`](agent/README.md).

```
tarea ─► cerebro ─► <tool_call>{"name": …, "arguments": …}</tool_call> ─► Toolbox ejecuta ─► observación
            ▲                                                                              │
            └──────────────── memoria (presupuesto de 9000 tokens, resumen) ◄──────────────┘
         … hasta final_answer, max_steps o un bucle detectado
```

- **Herramientas**: las 5 de la fase 2 y `search_knowledge_base`, que usa la búsqueda de la
  fase 3 (`agent/connectors.py`).
- **Robustez**: una acción por paso, tiempo máximo por herramienta, todos los errores vuelven
  al modelo como observación, detección de bucles, y el informe PDF solo si se pide.
- **Cuatro cerebros**: `base` (Qwen3-0.6B), `rlm` (el mismo + el adaptador de la fase 1),
  `thinking` (Qwen3-1.7B) y `remote` (Qwen3.8-27B del servicio central, el de por defecto).
- **Banco de 20 tareas** que encadenan al menos dos herramientas, con comprobación automática.

| Agente y cerebro | Éxito (IC 95 %) | Pasos | Tokens | Segundos |
|---|---|---|---|---|
| JSON · `remote` | 90 % (70-97) | 3,2 | 3 896 | 6,8 |
| Código (smolagents) · `remote` | 90 % (70-97) | 3,25 | 20 140 | 13,1 |
| JSON · `thinking` | 30 % (15-52) | 3,5 | 4 951 | 91,1 |
| JSON · `rlm` | 10 % (3-30) | 6,2 | 9 824 | 140,4 |
| JSON · `base` | 5 % (1-24) | 2,15 | 1 781 | 8,3 |

El bucle es el mismo en todas las filas: lo que cambia el resultado es el cerebro. Los modelos
pequeños no saben traducir la descripción a los 40 hechos de `classify_risk`, y `rlm`, entrenado
para clasificar en un turno, se queda en bucles. El agente de código acierta lo mismo que el
JSON, no ahorra pasos y gasta cinco veces más tokens. Los dos fallos de `remote` confunden
vigilar un comportamiento con reconocer emociones.

---

## Proyecto final · Mejoras

Lo que cambió después de cerrar las cuatro fases, cada cosa con su entrada en
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md):

| Mejora | Antes | Después |
|---|---|---|
| Cerebro remoto del agente | 30 % de las tareas (Qwen3-1.7B) | 90 % (Qwen3.8-27B) |
| Fases 2 y 3 en el modelo central | `/rag` ocupa 13,4 GB; la API no cabe en 16 GB | `/rag` ocupa 3,5 GB; respuesta correcta: fase 2, 100 %; fase 3, 85 % |
| LoRA fusionado al cargar | 36 tokens/s | 70 tokens/s, mismo acierto |
| Corpus completo | ~3.700 caracteres perdidos | MRR@10 de 0,468 a 0,476 |
| Troceado por carpeta | — | +0,007 de MRR, no significativo: se descarta |

**Concurrencia** (`api/load_test.py`, la misma consulta 8 veces, de una en una y 4 a la vez):

| Endpoint | Genera en | Latencia, 1 petición | Latencia, 4 simultáneas | Consultas/min (1 → 4) |
|---|---|---|---|---|
| `/reasoning` | nuestra GPU (0,6B) | 4,3 s | 28,5 s | 14 → 8 |
| `/tools` | servidor central | 4,8 s | 9,1 s | 12 → 25 |
| `/rag` | servidor central | 3,2 s | 5,0 s | 18 → 41 |
| `/agent` | servidor central | 12,9 s | 20,8 s | 4 → 11 |

Lo que genera en el servidor central escala, porque vLLM agrupa las peticiones; `/reasoning`,
con transformers en nuestra GPU, no: para producción habría que servirlo también con vLLM o
detrás de una cola.

---

## Levantarlo

Hace falta Python 3.11 o 3.12 y [`uv`](https://docs.astral.sh/uv/), o Docker con
`nvidia-container-toolkit`.

```bash
cp .env.example .env                                 # configuración de las fases
uv sync --extra train --extra rag --extra agent      # las cuatro fases
uv run arca-api                                      # API en http://localhost:8000/docs
```

Con Docker: `docker compose up api`. `GET /health` dice qué fases están listas.

- **Pesos de la fase 1**: ver «Pesos», más arriba.
- **Modelo central**: con `LLM_BACKEND=openai` y `ARCA_TOOLS_BACKEND=openai`, las fases 2 y 3 y
  el cerebro `remote` generan en el servicio de inferencia de la universidad (`LLM_BASE_URL`,
  `LLM_API_KEY` en `.env`). Así la API cabe en una GPU de 16 GB.
- **Antes de una demo**: `uv run python -m api.warmup` hace una llamada a cada endpoint para
  que los modelos ya estén cargados.
- **Para que otros la usen**: `ngrok http 8000` da una URL pública de la API.

```bash
curl -s -X POST localhost:8000/reasoning -H 'Content-Type: application/json' \
  -d '{"question": "Una empresa usa un sistema que filtra currículums para preseleccionar candidatos."}'

curl -s -X POST localhost:8000/tools -H 'Content-Type: application/json' \
  -d '{"query": "¿Qué dice el artículo 5.1.f y qué multa máxima tiene una empresa que factura 50 M€ si lo incumple?"}'

curl -s -X POST localhost:8000/rag -H 'Content-Type: application/json' \
  -d '{"question": "¿En cuántos días hay que notificar un incidente grave si muere una persona?", "retriever": "hybrid"}'

curl -s -X POST localhost:8000/agent -H 'Content-Type: application/json' \
  -d '{"task": "Un banco que factura 3.000 millones usa un modelo de solvencia para hipotecas. Clasifícalo y calcula la multa máxima si incumple sus obligaciones."}'
```

Para ver la traza del agente paso a paso: `uv run python -m agent.ui`.

### Regenerar datos y resultados

```bash
uv run python -m rlm.generate_aiact          # datos de la fase 1
uv run python -m rlm.distill                 # trazas del profesor (GPU)
uv run python -m rlm.train_sft               # SFT (GPU)
uv run python -m rlm.train_grpo              # GRPO (GPU)
uv run python -m rlm.evaluate                # pass@1 base / SFT / GRPO
uv run python -m tool_use.bench.build_cases  # banco de la fase 2
uv run python -m tool_use.evaluate           # métricas de la fase 2, con y sin herramientas
ARCA_TOOLS_BACKEND=openai uv run python -m tool_use.evaluate --out reports/phase2_eval_remote.json
uv run python -m rag.evaluate                # fase 3: Recall@k y MRR, troceados y λ (GPU)
uv run python -m rag.calibrate               # umbral del «No lo sé» (GPU)
uv run python -m rag.evaluate_answers        # respuestas con juez LLM (GPU)
uv run python -m rag.evaluate_answers --remote --out reports/phase3_answers_remote.json
uv run python -m agent.bench.build_tasks     # banco de 20 tareas de la fase 4
uv run python -m agent.evaluate              # fase 4: los cuatro cerebros
uv run python -m agent.code_agent            # fase 4: agente de código, para comparar
uv run python -m rlm.plots                   # figuras de la fase 1
uv run python -m api.load_test --url http://localhost:8000   # latencia y concurrencia (API levantada)
```

Las opciones de cada script están en su `--help` y en el README de cada carpeta.

### Comprobaciones

```bash
uv run pytest    # tests sin GPU ni red
make lint
```

---

## Estructura

| Carpeta | Qué hay |
|---|---|
| [`rlm/`](rlm/README.md) | Fase 1: motor de reglas, generador de datos, verificador, recompensas, destilación, SFT, GRPO (y un paso a mano), evaluación e inferencia |
| [`tool_use/`](tool_use/README.md) | Fase 2: herramientas, registro, parser, bucle de tool use, banco de 34 casos y evaluación |
| [`smoke/`](smoke/README.md) | Comprobación del entorno de GPU y GRPO de prueba |
| [`rag/`](rag/README.md) | Fase 3: corpus oficial, ingesta, troceados, embeddings, retrievers, reranker, conjunto dorado, umbral de «No lo sé», generación con citas y evaluación |
| [`agent/`](agent/README.md) | Fase 4: bucle ReAct, herramientas, cerebros, memoria, banco de 20 tareas, evaluación, agente de código y visor de trazas |
| [`api/`](api/README.md) | API FastAPI con los cuatro endpoints y el script de calentamiento |
| [`reports/`](reports/) | Informes de evaluación que respaldan las cifras de este README |
| [`docs/`](docs/) | Cuaderno de experimentos (`EXPERIMENTS.md`), propuesta aprobada, extracción del corpus y documentos del curso (enunciado, rúbrica, plantillas, guías de la DGX y de GitHub) |

### El corpus

```
rag/corpus/                149 documentos Markdown (~2 MB): AI Act en español + directrices de la Comisión
rag/CORPUS.md              fuentes y licencias
rag/download_corpus.py     regenera el corpus desde las fuentes oficiales
docs/CORPUS_EXTRACCION.md  cómo se descargó y limpió el corpus, y los problemas que hubo
```

```bash
uv run python -m rag.download_corpus              # sobrescribe rag/corpus/
uv run python -m rag.download_corpus --out /tmp/c # o en otra carpeta, para comparar
```
