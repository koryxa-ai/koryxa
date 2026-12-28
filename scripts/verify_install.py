"""Cross-platform clean-environment install verifier for built wheel and sdist distributions."""

from __future__ import annotations

import glob
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SMOKE_SNIPPET = """
from koryxa import Merqalor, Sana, Vera

df = Merqalor(1000, 0.05, 12).simuler()
diagnosis = Sana(df).diagnose()
analysis = Vera(df).analyze()

assert len(df) == 12, f"Expected 12 installments, got {len(df)}"
assert df.iloc[-1]["remaining_balance"] == 0.0
assert abs(float(df["principal"].sum()) - 1000.0) < 1e-6
assert 0.0 <= diagnosis["quality_score"] <= 100.0
assert analysis["rows"] == 12
assert len(analysis["data_sha256"]) == 64
print("INSTALL_VERIFY_OK", len(df), diagnosis["quality_score"], analysis["data_sha256"][:12])
"""


def _verify_artifact(artifact_path: Path, kind: str, tmp_root: Path) -> None:
    venv_dir = tmp_root / kind
    subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
    bin_dir = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
    pip_exe = str(bin_dir / "pip")
    py_exe = str(bin_dir / "python")
    subprocess.check_call([pip_exe, "install", "-q", str(artifact_path)])
    subprocess.check_call([py_exe, "-c", _SMOKE_SNIPPET])


def main() -> None:
    whls = sorted(glob.glob("dist/*.whl"))
    sdists = sorted(glob.glob("dist/*.tar.gz"))
    if len(whls) != 1 or len(sdists) != 1:
        raise SystemExit(f"Expected exactly 1 wheel and 1 sdist in dist/, got {whls} and {sdists}")

    tmp_root = Path(tempfile.mkdtemp(prefix="koryxa_verify_"))
    try:
        _verify_artifact(Path(whls[0]).resolve(), "whl", tmp_root)
        _verify_artifact(Path(sdists[0]).resolve(), "sdist", tmp_root)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
