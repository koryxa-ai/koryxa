"""Phase 4 — Open Source Excellence, P6 Linguistic Closure, Notebook & Governance Verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from koryxa import KoryxaReport, Sana, Vera
from koryxa.reporting import _format_penalty_reason

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_p6_french_report_has_zero_english_sana_penalty_reasons(tmp_path: Path) -> None:
    """P6 closure: all SANA score_breakdown reasons render in pure French when lang='fr'."""
    df = pd.DataFrame(
        {
            "client_id": ["C1", "C1", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
            "const_col": ["X"] * 10,
            "montant": [10.0, 10.0, 10.0, 12.0, 13.0, 14.0, 15.0, 16.0, None, 5000.0],
        }
    )
    Vera(df).visualiser(tmp_path / "fr_p6.html")
    html_fr = (tmp_path / "fr_p6.html").read_text(encoding="utf-8")

    # Zero residual English penalty phrasing anywhere in the French report
    for english_fragment in (
        "outlier(s)",
        "exact duplicate row(s)",
        "duplicate identifier key(s)",
        "missing/blank cell(s)",
        "distinct value",
        "Dataset has zero rows",
    ):
        assert english_fragment not in html_fr

    # Verified French phrasing present
    assert "lignes strictement dupliquées" in html_fr or "ligne strictement dupliquée" in html_fr
    assert "cellule manquante ou vide" in html_fr
    assert "valeurs atypiques" in html_fr or "valeur atypique" in html_fr
    assert "au plus une valeur distincte" in html_fr

    # Empty dataset & fallback coverage for _format_penalty_reason
    empty_diag = Sana(pd.DataFrame()).diagnose()
    rep_empty = KoryxaReport(
        title="Vide", sana_diagnosis=empty_diag, vera_analysis=Vera(pd.DataFrame()).analyze(), lang="fr"
    )
    assert "ne contient aucune ligne ou aucune colonne" in rep_empty.render_html()
    assert (
        _format_penalty_reason(
            "fr", {"reason_code": "unknown_future_code", "reason": "Fallback text"}
        )
        == "Fallback text"
    )
    assert (
        _format_penalty_reason(
            "en", {"reason_code": "duplicates", "reason": "1 exact duplicate row(s) detected."}
        )
        == "1 exact duplicate row(s) detected."
    )


def test_open_source_governance_and_scientific_docs_present() -> None:
    expected_files = [
        ".gitignore",
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
        "CITATION.cff",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "scripts/verify_install.py",
        "docs/getting-started.md",
        "docs/mathematical-foundations.md",
        "docs/merqalor.md",
        "docs/sana.md",
        "docs/vera.md",
        "docs/model-validation.md",
        "docs/limitations.md",
        "docs/benchmarks.md",
        "docs/api-reference.md",
        "examples/koryxa_quickstart.ipynb",
    ]
    for rel in expected_files:
        p = PACKAGE_ROOT / rel
        assert p.is_file(), f"Missing expected release document: {rel}"
        assert p.stat().st_size > 100

    cff = (PACKAGE_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "cff-version: 1.2.0" in cff
    assert "license: Apache-2.0" in cff
    assert "version: 0.1.0" in cff
    assert 'date-released: "2026-12-28"' in cff
    changelog = (PACKAGE_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.1.0] — 2026-12-28" in changelog


def test_quickstart_jupyter_notebook_is_valid_and_executes_cleanly() -> None:
    import re

    nb_path = PACKAGE_ROOT / "examples" / "koryxa_quickstart.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5

    # nbformat 4.5 requires every cell to carry a unique alphanumeric/-/_ id
    cell_ids = [c.get("id") for c in nb["cells"]]
    assert all(isinstance(cid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid) for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids)

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4

    ns: dict[str, Any] = {}
    for cell in code_cells:
        src = "".join(cell["source"])
        exec(compile(src, str(nb_path), "exec"), ns)

    assert "report" in ns
    assert isinstance(ns["report"], KoryxaReport)
    assert '<html lang="fr">' in ns["report"]._repr_html_()
