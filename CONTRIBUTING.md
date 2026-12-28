# Contributing to KORYXA

Thank you for your interest in contributing to **KORYXA**! Contributions of bug fixes, mathematical validations, benchmarks, documentation, and bilingual (EN/FR) improvements are warmly welcomed.

---

## 1. Local Development Setup

```bash
git clone https://github.com/koryxa-ai/koryxa.git
cd koryxa
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## 2. Mandatory Quality Gates

Every pull request must pass all five local verification gates before review:

```bash
ruff check src tests benchmarks
mypy --strict src/koryxa
pytest --cov=koryxa --cov-branch --cov-report=term-missing --cov-fail-under=95
python -m build
twine check --strict dist/*
```

## 3. Scientific & Engineering Standards

1. **Zero network / zero telemetry**: Core modules (`merqalor`, `sana`, `vera`, `reporting`) must remain 100% offline with only `numpy`, `pandas`, and `scipy` as runtime dependencies.
2. **Independent mathematical validation**: Any new statistical or financial estimator must include closed-form or independent reference tests (e.g., `decimal.Decimal`, SciPy parity, exact analytical identities, or Hypothesis property tests).
3. **Strict PEP 561 typing**: Public return dictionaries must define a `TypedDict` in `src/koryxa/types.py` and pass `mypy --strict`.
4. **Domain exceptions**: Raise KORYXA exceptions from `src/koryxa/exceptions.py` (`ValidationError`, `DataTypeError`, `InsufficientDataError`, `DegenerateStatisticError`, `ExportError`).
5. **Bilingual parity**: User-facing reporting text must be cleanly localized in both English (`en`) and French (`fr`) with zero mixed-language strings.
6. **Confidentiality**: Never commit real client datasets, credentials, or proprietary third-party data. Use deterministic synthetic generators only.

## 4. License

By submitting a contribution, you agree that your work will be licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
