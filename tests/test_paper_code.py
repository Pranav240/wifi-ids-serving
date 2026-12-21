"""The copied code must stay identical to the paper repo. Skipped where that repo is not present (CI)."""
import ast
from pathlib import Path

import pytest

PAPER = Path(r"D:\wifi-ids-repo\scripts")
HERE = Path(__file__).resolve().parents[1] / "src" / "paper_code"


def functions(path):
    return {n.name: ast.dump(n) for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.skipif(not PAPER.exists(), reason="paper repo not on this machine")
@pytest.mark.parametrize("copy, sources", [
    ("noise.py", ["10_split_variance.py"]), ("select_features.py", ["01_select_features.py"]),
    ("nets.py", ["05_train_flattened_ablation.py", "10_split_variance.py"])])
def test_copies_are_identical(copy, sources):
    original = {}
    for s in sources:
        original.update(functions(PAPER / s))
    mine = functions(HERE / copy)
    assert mine and all(original[name] == code for name, code in mine.items())
