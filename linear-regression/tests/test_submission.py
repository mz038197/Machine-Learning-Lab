"""交件檔的檢查，用 docs/交件檔範例/ 的檔案對答案。島的後端也用同一批檔案測試。"""
import json
from pathlib import Path

import pytest

from add_linear_regression.experiment import cabbage

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "交件檔範例"
EXPECTED = json.loads((EXAMPLES / "expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", EXPECTED)
def test_example_files_get_the_documented_result(name: str) -> None:
    errors, warnings = cabbage.check_file(EXAMPLES / name, "cabbage-01")
    assert errors == EXPECTED[name]["errors"]
    assert warnings == EXPECTED[name]["warnings"]
    assert (errors == []) == EXPECTED[name]["can_grade"]


def test_every_example_file_has_an_expected_result() -> None:
    files = {p.name for p in EXAMPLES.glob("*.json")} - {"expected.json"}
    assert files == set(EXPECTED)
