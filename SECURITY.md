# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Security Posture of KORYXA

- **100% Local & Offline**: KORYXA runtime code makes zero outbound network calls, collects zero telemetry, and requires zero API keys.
- **No Dynamic Code Execution**: Multi-column business constraints in `Sana.check_constraints()` use a strict regular-expression parser with explicit numeric comparisons — never `eval()` or `exec()`.
- **Safe HTML Rendering**: All titles, column names, and user-supplied text rendered in `KoryxaReport` are escaped via `html.escape()`.
- **Strict RFC 8259 JSON**: Non-finite floats (`NaN`, `Infinity`) are sanitized to `null` and serialized with `allow_nan=False`.
- **Optional External Browser (PDF Export)**: `KoryxaReport.to_pdf()` launches a locally installed Chromium/Edge/Chrome binary with `--headless` and `--disable-background-networking`. If strict air-gap isolation is required, prefer `to_html()` and `to_json()`.

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities in public GitHub issues.

Instead, report suspected vulnerabilities privately through **GitHub Security Advisories** (`Security` → `Advisories` → `Report a vulnerability` on [koryxa-ai/koryxa](https://github.com/koryxa-ai/koryxa/security/advisories)).

Please include:
- A clear description of the vulnerability and potential impact.
- Minimal reproduction steps or proof-of-concept code.
- Affected KORYXA version, Python version, and operating system.

We aim to acknowledge reports within 72 hours and coordinate a verified fix and release timeline.
