"""The code agent runs the real phase-2 tools from Python written by a scripted fake model."""

from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage

from agent.code_agent import run_code_task, to_smol_tool
from agent.connectors import phase2_specs
from agent.toolbox import Toolbox

BANK = {
    "id": "classify-fine-99",
    "task": "Un banco que factura 3.000 millones usa un modelo de solvencia. "
    "Clasifícalo y calcula la multa.",
    "required_tools": ["classify_risk", "compute_max_fine"],
    "check": {
        "type": "all",
        "checks": [
            {"type": "regex", "value": "alto_riesgo"},
            {"type": "contains", "value": "90000000"},
        ],
    },
}


class ScriptedModel(Model):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)

    def generate(self, messages, stop_sequences=None, **kwargs):
        return ChatMessage(
            role=MessageRole.ASSISTANT, content=self.outputs.pop(0), token_usage=TokenUsage(10, 5)
        )


def code(body):
    return f"Thought: do it.\n<code>\n{body}\n</code>"


def test_two_tools_in_one_step():
    model = ScriptedModel(
        [
            code(
                "r = classify_risk(annex_iii_use_cases=['5.b'])\n"
                "f = compute_max_fine(infringement='other_obligation',"
                " annual_turnover_eur=3e9, is_sme=False)\n"
                "final_answer(f\"{r['label']} {int(f['max_fine_eur'])}\")"
            )
        ]
    )
    row = run_code_task(BANK, model, Toolbox().add(*phase2_specs()))
    assert row["success"] and row["steps"] == 1
    assert row["tools_used"] == ["classify_risk", "compute_max_fine"]


def test_tool_error_reaches_the_model_and_it_recovers():
    model = ScriptedModel(
        [
            code("r = classify_risk(not_a_fact=True)"),
            code(
                "r = classify_risk(annex_iii_use_cases=['5.b'])\n"
                "final_answer(r['label'] + ' 90000000')"
            ),
        ]
    )
    row = run_code_task(BANK, model, Toolbox().add(*phase2_specs()))
    assert row["success"] and row["steps"] == 2 and row["trace"][0]["error"]


def test_report_needs_to_be_asked_for():
    box = Toolbox().add(*phase2_specs())
    spec = box.tools["write_assessment_report"]
    tool = to_smol_tool(spec, box, allow_report=False, calls=[])
    try:
        tool.forward(system_name="x")
    except ValueError as exc:
        assert "confirmation" in str(exc)
    else:
        raise AssertionError("the report ran without being asked for")