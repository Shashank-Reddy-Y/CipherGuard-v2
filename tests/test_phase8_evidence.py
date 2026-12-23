"""Phase 8 evidence helpers: LaTeX escaping, pending markers, best-value bolding, gate-decision parsing."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evidence_common as E  # noqa: E402


def test_tex_escape_specials():
    assert E.tex_escape("a_b & 5% #1") == r"a\_b \& 5\% \#1"
    assert "$\\pm$" in E.tex_escape("0.79 ± 0.08")


def test_gate_decision_dict_and_repr():
    assert E.gate_decision({"decision": "BLOCK", "steps": []}) == "BLOCK"
    assert E.gate_decision("{'decision': 'REVIEW', 'steps': []}") == "REVIEW"


def test_write_table_bolds_best_and_skips_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "EVID", tmp_path)
    df = pd.DataFrame({"System": ["a", "b", "c"], "AUROC": ["0.900", "0.950", E.PENDING],
                       "FPR": ["0.100", "0.050", E.PENDING]})
    meta = E.write_table(df, "t", "cap", "tab:t", bold={"AUROC": "max", "FPR": "min"})
    tex = (tmp_path / "tables" / "t.tex").read_text(encoding="utf-8")
    assert r"\textbf{0.950}" in tex and r"\textbf{0.050}" in tex
    assert r"\textbf{0.900}" not in tex
    assert r"\textit{[PENDING\_COLAB\_RUN]}" in tex
    assert meta["pending_rows"] == 1
    assert pd.read_csv(tmp_path / "tables" / "t.csv").AUROC.tolist()[2] == E.PENDING
