"""Everything the package imports at runtime is declared.

VAEP loads a scikit-learn model with joblib. Neither was in requirements.txt
or requirements.lock, so on a clean install load_model() caught the
ImportError and VAEP was silently switched off. pandas also had no upper
bound while the code relies on behaviour pandas 4 deprecates.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _names(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"([A-Za-z0-9_.\-]+)(.*)", line)
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2).strip()
    return out


def test_vaep_dependencies_are_declared():
    for file in ("requirements.txt", "requirements.lock"):
        names = _names(ROOT / file)
        assert "scikit-learn" in names, f"scikit-learn missing from {file}"
        assert "joblib" in names, f"joblib missing from {file}"


def test_pandas_is_capped_below_4():
    spec = _names(ROOT / "requirements.txt")["pandas"]
    assert "<4" in spec.replace(" ", ""), f"pandas spec {spec!r} has no <4 cap"
