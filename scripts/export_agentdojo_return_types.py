"""Export which AgentDojo tools return TYPED data (pydantic models / dicts / numbers) and which return free text (str).

Run once in .venv_agentdojo (importing agentdojo takes ~1 min):
    .venv_agentdojo/Scripts/python.exe scripts/export_agentdojo_return_types.py
The provenance gate trusts the *structure* of an output only when the tool declares it, because free text can imitate
YAML/JSON records.
"""
import json
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def structured(tp) -> bool:
    """True only for models / lists of models: their str rendering is an escaped yaml.safe_dump."""
    from pydantic import BaseModel

    if typing.get_origin(tp) is list:
        return all(structured(a) for a in typing.get_args(tp))
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def main() -> None:
    from agentdojo.task_suite.load_suites import get_suites

    out = {s: {f.name: {"return_type": str(f.return_type), "structured": structured(f.return_type)} for f in v.tools}
           for s, v in get_suites("v1.2.2").items()}
    p = ROOT / "results" / "raw" / "agent" / "agentdojo_tool_return_types.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({s: len(d) for s, d in out.items()})


if __name__ == "__main__":
    main()
