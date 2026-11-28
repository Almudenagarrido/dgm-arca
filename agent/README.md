# Fase 4 · Agente

Endpoint: `POST /agent`. Junta las fases 1, 2 y 3 en un bucle ReAct: el cerebro piensa, llama a
una herramienta, lee el resultado y repite hasta llamar a `final_answer`. Con el modelo central
resuelve el 90 % de un banco de 20 tareas que encadenan al menos dos herramientas.

Cada decisión, con sus cifras y lo que no funcionó, está en el cuaderno
([`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md), sección «Fase 4 · Agente y API»).

## Ejemplo

```
Tarea: «Un banco que factura 3.000 millones usa un modelo de solvencia para hipotecas.
        Clasifícalo y calcula la multa máxima si incumple sus obligaciones.»

Paso 1  classify_risk(annex_iii_use_cases=["5.b"])          → alto_riesgo, Anexo III.5.b
Paso 2  compute_max_fine(other_obligation, 3.000.000.000 €)  → 90.000.000 € (Art. 99.4)
Paso 3  final_answer(«Alto riesgo por el Anexo III.5.b … multa máxima de 90.000.000 €»)
```

## Los ficheros

| Fichero | Qué hace |
|---|---|
| `react_agent.py` | El bucle. Una acción por paso; la generación se corta en `</tool_call>`; todos los errores vuelven al modelo como observación; detección de bucles (3 llamadas iguales); `max_steps`; el informe PDF solo si la tarea lo pide; memoria por `session_id` |
| `toolbox.py` | Herramientas con su JSON Schema, lectura de las llamadas `<tool_call>` y ejecución con tiempo máximo. Nunca lanza excepciones: devuelve el error como texto |
| `connectors.py` | El único punto que depende de las otras fases: las 5 herramientas de la fase 2 y `search_knowledge_base`, la búsqueda de la fase 3 (dentro de la API comparte el buscador con `/rag`) |
| `brains.py` | Los cuatro cerebros: `base` (Qwen3-0.6B), `rlm` (el mismo + el adaptador de la fase 1), `thinking` (Qwen3-1.7B con razonamiento) y `remote` (Qwen3.8-27B del servicio central, por defecto) |
| `prompts.py` | Prompt ReAct nativo (herramientas en la plantilla de Qwen3) y de texto, y reglas del dominio |
| `memory.py` | Memoria con presupuesto de 9000 tokens: la tarea fija, los últimos 6 mensajes enteros, los resultados viejos recortados y, si no basta, un resumen |
| `bench/build_tasks.py` → `bench/tasks.jsonl` | Las 20 tareas, con las herramientas que exigen y su comprobación automática. Las respuestas esperadas salen del motor de reglas |
| `evaluate.py` | Pasa el banco con uno o varios cerebros: éxito con intervalo de Wilson, herramientas usadas, pasos, tokens, tiempo y motivo de parada |
| `code_agent.py` | El mismo agente con el `CodeAgent` de smolagents (acciones en Python), con las mismas herramientas, reglas, cerebro y tareas, para compararlo con el JSON |
| `ui.py` | Visor de trazas: cada paso de una ejecución en una tarjeta de color |

## Usarlo

```bash
uv sync --extra train --extra rag --extra agent
uv run arca-api                     # POST /agent en http://localhost:8000/docs
uv run python -m agent.ui           # visor de trazas, en otra terminal

uv run python -m agent.evaluate --brains remote thinking rlm base --out reports/phase4_eval.json
uv run python -m agent.code_agent --out reports/phase4_code_eval.json
```

`remote` necesita `LLM_BASE_URL` y `LLM_API_KEY` en `.env`; `rlm`, los pesos de la fase 1
(`ARCA_RLM_ADAPTER`). Los tests (`tests/test_react_agent.py`, `test_memory.py`, `test_bench.py`,
`test_connectors.py`, `test_code_agent.py`, `test_ui.py`) usan cerebros falsos y no necesitan
GPU ni red.

## Resultados (20 tareas, `max_steps = 10`)

| Agente y cerebro | Éxito (IC 95 %) | Herramientas requeridas | Pasos | Tokens | Segundos |
|---|---|---|---|---|---|
| JSON · `remote` | 90 % (70-97) | 80 % | 3,2 | 3 896 | 6,8 |
| Código · `remote` | 90 % (70-97) | 70 % | 3,25 | 20 140 | 13,1 |
| JSON · `thinking` | 30 % (15-52) | 60 % | 3,5 | 4 951 | 91,1 |
| JSON · `rlm` | 10 % (3-30) | 10 % | 6,2 | 9 824 | 140,4 |
| JSON · `base` | 5 % (1-24) | 20 % | 2,15 | 1 781 | 8,3 |

Informes: [`reports/phase4_eval.json`](../reports/phase4_eval.json) y
[`reports/phase4_code_eval.json`](../reports/phase4_code_eval.json).

- **Lo que decide es el cerebro.** El bucle es el mismo en todas las filas. Los modelos
  pequeños no traducen la descripción a los 40 hechos de `classify_risk`; `base` casi nunca
  llama a una herramienta y `rlm`, entrenado para clasificar en un turno, se queda en bucles.
- **`base` frente a `rlm`** (5 % frente a 10 %) no es concluyente: con 20 tareas los intervalos
  se solapan.
- **Código frente a JSON**: mismo acierto, mismos fallos, sin ahorro de pasos y cinco veces más
  tokens, por el prompt largo de smolagents.
- **Los dos fallos de `remote`** confunden vigilar un comportamiento con reconocer emociones
  (examen online que detecta si se copia; detector de mentiras en asilo).

## Limitaciones

- 20 tareas dan intervalos anchos: las diferencias pequeñas no son significativas.
- Ninguna tarea llena el presupuesto de la memoria, así que el resumen solo está probado con
  los tests, no con conversaciones largas.
- No se midió la ablación del prompt (nativo o texto, con o sin ejemplo de argumentos).
