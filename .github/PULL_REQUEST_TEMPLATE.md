## Summary
Briefly describe the change and link any related issue.

## Checklist
- [ ] `ruff check src tests benchmarks` passes with 0 errors
- [ ] `mypy --strict src/koryxa` passes with 0 errors
- [ ] `pytest --cov=koryxa --cov-branch --cov-fail-under=95` passes
- [ ] Independent numerical validation / regression tests added for any quantitative change
- [ ] Bilingual EN/FR parity preserved for any user-facing reporting change
- [ ] Zero client data, secrets, or outbound network calls introduced
