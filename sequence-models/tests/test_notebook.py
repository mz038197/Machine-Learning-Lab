import json

from add_sequence_models.core import NOTEBOOK_NAME, default_source_dir

PAGE = "https://mz038197.github.io/edu-widgets/nn/transformer.html"


def _cells():
    notebook = json.loads((default_source_dir() / NOTEBOOK_NAME).read_text(encoding="utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}


def test_page_link_comes_before_training() -> None:
    ids = list(_cells())
    assert PAGE in _cells()["seq-page-md"], "實驗本要附上互動網頁的網址"
    assert ids.index("seq-page-md") < ids.index("seq-07"), "互動網頁的連結要在訓練之前，不必先訓練就能看"


def test_export_writes_the_format_the_page_reads() -> None:
    code = _cells()["seq-export-code"]
    for field in ('"format": "transformer-weights-v1"', '"cfg"', '"vocab"', '"emb"', '"blocks"', '"norm"', '"head"', '"pca"', '"curve"'):
        assert field in code, f"匯出權重少了 {field}，互動網頁讀不到"
    assert 'here / "weights.json"' in code
