"""What a package was built by, as one hash per part of the code and one for the models.

``metric_version`` is typed by hand and stayed at 2.2.0 through many changes,
and the git commit misses uncommitted edits: 37 packages carry the commit
before the one that added the boards they hold. These hashes are taken from the
files themselves, so any edit that can change a value changes one of them.

Python files are hashed by structure: comments, docstrings, layout and line
endings do not count, so reformatting the tree leaves every package current.
"""

from __future__ import annotations

import ast
import hashlib
from functools import lru_cache
from pathlib import Path

from football_analysis.paths import MODELS_DIR

PACKAGE = Path(__file__).resolve().parents[1]
# Files outside metrics/ and xg/ that metrics import their numbers from.
_METRIC_FILES = ("reports/match_report.py", "visuals/player_radar.py")
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _shape(node) -> object:
    """The tree without positions, docstrings and empty fields.

    ``ast.dump`` is not used because its text differs between Python versions;
    leaving out empty fields is what keeps 3.11 and 3.12 alike.
    """
    if isinstance(node, list):
        return [_shape(item) for item in node]
    if not isinstance(node, ast.AST):
        return repr(node)
    fields = dict(ast.iter_fields(node))
    if isinstance(node, _DOCUMENTED) and ast.get_docstring(node, clean=False) is not None:
        fields["body"] = node.body[1:]
    return [type(node).__name__] + [
        [name, _shape(value)] for name, value in fields.items() if value is not None and value != []
    ]


def _source_digest(path: Path) -> bytes:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    return hashlib.sha256(repr(_shape(tree)).encode("utf-8")).digest()


def _model_digest(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).digest()


def _combined(files: list[Path], base: Path, digest) -> str:
    total = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(base).as_posix()):
        total.update(path.relative_to(base).as_posix().encode("utf-8"))
        total.update(digest(path))
    return total.hexdigest()[:16]


@lru_cache(maxsize=4)
def build_id(package: Path = PACKAGE, models: Path = MODELS_DIR) -> dict[str, str]:
    """``collection``, ``metrics``, ``models`` and ``boards``, each a short hash."""
    named = [package / name for name in _METRIC_FILES if (package / name).exists()]
    metrics = [*package.glob("metrics/*.py"), *package.glob("xg/*.py"), *named]
    collection = list(package.glob("pipeline/*.py"))
    # The checks in verify/ read packages and write nothing into them.
    checks = set(package.glob("verify/*.py"))
    rest = set(package.rglob("*.py")) - set(metrics) - set(collection) - checks
    return {
        "collection": _combined(collection, package, _source_digest),
        "metrics": _combined(metrics, package, _source_digest),
        "models": _combined([p for p in models.glob("*") if p.is_file()], models, _model_digest),
        "boards": _combined(list(rest), package, _source_digest),
    }


def stale_parts(recorded: dict | None) -> list[str]:
    """The parts that differ from this checkout; all of them for a package without the record."""
    now = build_id()
    return [part for part, value in now.items() if (recorded or {}).get(part) != value]
