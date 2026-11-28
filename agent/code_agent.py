"""The same agent written as code: smolagents' CodeAgent with our tools and our remote brain.

Phase 4 asks to compare the JSON agent (``agent.react_agent``: one tool call per step, written
as JSON) with a code agent (the model writes Python that calls the tools, so it can chain several
calls in one step and keep results in variables). Everything else is kept equal, so that the
comparison isolates the format of the actions:

* tools: the six of ``agent.connectors.default_toolbox`` (phase 2 tools + phase 3 search), run
  through ``Toolbox.run``, so argument checks, timeouts and errors are the same;
* report confirmation: ``write_assessment_report`` only runs when the task asks for a report,
  the same rule as the JSON agent (``REPORT_WORDS``);
* domain rules: the same ``DOMAIN_RULES`` of ``agent.prompts``, given as instructions;
* brain: the large model of the university server through the client of phases 2 and 3
  (``api.llm``), greedy and without thinking, like the ``remote`` brain;
* tasks and checks: the 20 tasks of ``agent/bench`` and ``agent.evaluate.check_answer``.

    uv run python -m agent.code_agent --out reports/phase4_code_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from smolagents import CodeAgent, Tool
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import LogLevel, TokenUsage

from agent.evaluate import check_answer, load_tasks, summarise
from agent.prompts import DOMAIN_RULES
from agent.react_agent import REPORT_WORDS
from agent.toolbox import Toolbox, ToolSpec

SMOL_TYPES = {"string", "boolean", "integer", "number", "array", "object"}


# ---------------------------------------------------------------------------- brain


class RemoteModel(Model):
    """The university model behind smolagents' ``Model`` interface (no extra dependency)."""

    def __init__(self, client=None, model_id: str = "", max_tokens: int = 1024) -> None:
        super().__init__(flatten_messages_as_text=True)
        if client is None:
            from api.llm import OpenAIClient

            client = OpenAIClient.from_env()
        self.client = client
        self.model_id = client.resolve_model(model_id or os.environ.get("LLM_MODEL", ""))
        self.max_tokens = max_tokens

    def generate(
        self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs
    ) -> ChatMessage:
        prepared = self._prepare_completion_kwargs(messages=messages, stop_sequences=stop_sequences)
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": prepared["messages"],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if prepared.get("stop"):
            body["stop"] = prepared["stop"]
        data = self.client.request("POST", "/chat/completions", json=body)
        usage = data.get("usage") or {}
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=data["choices"][0]["message"].get("content") or "",
            raw=data,
            token_usage=TokenUsage(
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            ),
        )


# ---------------------------------------------------------------------------- tools


def _input_spec(schema: dict, required: bool) -> dict:
    """One argument of a JSON Schema in smolagents' format (type, description, nullable)."""
    options = [s for s in schema.get("anyOf", [schema]) if s.get("type") != "null"]
    kind = options[0].get("type") if len(options) == 1 else None
    description = schema.get("description") or "-"
    allowed = options[0].get("enum") or options[0].get("items", {}).get("enum") if options else None
    if allowed:
        description += f" Allowed values: {', '.join(map(str, allowed))}."
    spec = {"type": kind if kind in SMOL_TYPES else "any", "description": description}
    if not required:
        spec["nullable"] = True
    return spec


def to_smol_tool(spec: ToolSpec, toolbox: Toolbox, allow_report: bool, calls: list[str]) -> Tool:
    """Wrap one toolbox tool as a smolagents ``Tool``; ``calls`` records every use."""
    properties = spec.parameters.get("properties", {})
    required = set(spec.parameters.get("required", []))

    class Wrapped(Tool):
        skip_forward_signature_validation = True
        name = spec.name
        description = spec.description
        inputs = {k: _input_spec(v, k in required) for k, v in properties.items()}
        output_type = "any"

        def forward(self, **kwargs):
            calls.append(spec.name)
            if spec.requires_confirmation and not allow_report:
                raise ValueError(
                    f"{spec.name} needs confirmation: the user did not ask for a report"
                )
            arguments = {k: v for k, v in kwargs.items() if v is not None}
            result = toolbox.run(spec.name, arguments)
            if not result.ok:  # the error goes back to the model as the step's observation
                raise ValueError(result.output)
            try:  # structured results let the code index them: classify_risk(...)["label"]
                return json.loads(result.output)
            except json.JSONDecodeError:
                return result.output

    return Wrapped()


# ---------------------------------------------------------------------------- one task


def run_code_task(task: dict, model: Model, toolbox: Toolbox, max_steps: int = 10) -> dict:
    """Run one benchmark task with a fresh code agent and score it like the JSON agent."""
    calls: list[str] = []
    allow_report = bool(REPORT_WORDS.search(task["task"]))
    tools = [to_smol_tool(s, toolbox, allow_report, calls) for s in toolbox.tools.values()]
    agent = CodeAgent(
        tools=tools,
        model=model,
        instructions=DOMAIN_RULES,
        max_steps=max_steps,
        verbosity_level=LogLevel.OFF,
    )
    start = time.perf_counter()
    try:
        result = agent.run(task["task"], return_full_result=True)
        answer = "" if result.output is None else str(result.output)
        stop_reason = "final_answer" if result.state == "success" else "max_steps"
        tokens = result.token_usage.total_tokens if result.token_usage else 0
    except Exception as exc:  # noqa: BLE001 - a crash counts as a failed task, not a crashed run
        answer, stop_reason, tokens = "", f"error: {type(exc).__name__}", 0
    steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    return {
        "id": task["id"],
        "brain": "code (remote)",
        "success": stop_reason == "final_answer" and check_answer(task, answer),
        "final_answer": answer,
        "tools_used": calls,
        "required_tools_used": set(task["required_tools"]) <= set(calls),
        "steps": len(steps),
        "tokens": tokens,
        "seconds": round(time.perf_counter() - start, 1),
        "stop_reason": stop_reason,
        "trace": [
            {
                "code": s.code_action,
                "observation": (s.observations or "")[:1500],
                "error": str(s.error) if s.error else None,
            }
            for s in steps
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--out", default="reports/phase4_code_eval.json")
    parser.add_argument(
        "--json-results",
        default="reports/phase4_eval.json",
        help="results of the JSON agent, shown next to the code agent",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv

    from agent.connectors import default_toolbox

    load_dotenv()
    model, toolbox = RemoteModel(), default_toolbox()
    rows = []
    for task in load_tasks():
        row = run_code_task(task, model, toolbox, args.max_steps)
        rows.append(row)
        print(
            f"code      {task['id']:<20} {'OK ' if row['success'] else 'NO '} "
            f"{row['steps']} steps  {row['stop_reason']}",
            flush=True,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"summary": summarise(rows), "rows": rows}, indent=2, ensure_ascii=False)
        )
    summary = summarise(rows)
    json_results = Path(args.json_results)
    if json_results.exists():
        json_rows = [
            r for r in json.loads(json_results.read_text())["rows"] if r["brain"] == "remote"
        ]
        if json_rows:
            summary = {"json (remote)": summarise(json_rows)["remote"], **summary}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()