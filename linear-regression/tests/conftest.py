"""照學生的樣子操作 notebook：裝好實驗夾、跑程式格，再按按鈕、拉滑桿、看畫面上的字。"""
import ast
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import ipywidgets as W
import matplotlib
import pytest

from add_linear_regression.core import default_source_dir, materialize

matplotlib.use("Agg")


class Section:
    """notebook 一格的畫面。找東西時只看得到沒有藏起來的。"""

    def __init__(self, box: W.Widget) -> None:
        self.box = box

    def visible(self, kind=W.Widget) -> list:
        def walk(widget):
            if widget.layout.display == "none":
                return
            yield widget
            for child in getattr(widget, "children", ()):
                yield from walk(child)

        return [w for w in walk(self.box) if isinstance(w, kind)]

    def text(self) -> str:
        return "\n".join(w.value for w in self.visible(W.HTML))

    def named(self, name: str):
        return next(w for w in self.visible() if getattr(w, "description", None) == name)

    def click(self, name: str) -> None:
        button = self.named(name)
        assert not button.disabled, f"「{name}」還不能按"
        button.click()


def _refuse(*_, **__):
    raise urllib.error.URLError("no network")


class Kernel:
    """開一個新核心，照順序跑程式格。格子最後一行是畫面時，收在 shown。"""

    def __init__(self) -> None:
        self.names: dict[str, object] = {}
        self.shown: list[Section] = []

    def run(self, sources: list[str]) -> list[Section]:
        self.shown = []
        for source in sources:
            *body, last = ast.parse(source).body or [ast.parse("pass").body[0]]
            if not isinstance(last, ast.Expr):
                body, last = [*body, last], None
            exec(compile(ast.Module(body, []), "<cell>", "exec"), self.names)
            value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), self.names) if last else None
            if isinstance(value, W.Widget):
                self.shown.append(Section(value))
        return self.shown


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    materialize(tmp_path, source_dir=default_source_dir(), run_uv=lambda args: None)
    return tmp_path / "線性回歸"


@pytest.fixture
def kernel(folder: Path, monkeypatch) -> Kernel:
    monkeypatch.setattr(urllib.request, "urlopen", _refuse)
    monkeypatch.chdir(folder)
    monkeypatch.syspath_prepend(str(folder))
    for name in ("market", "cabbage"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield Kernel()
    for name in ("market", "cabbage"):
        sys.modules.pop(name, None)


@pytest.fixture
def code_cells(folder: Path):
    """讀一本的程式格。until 是標題，只讀到那一段以前。"""

    def read(notebook: str, until: str | None = None) -> list[str]:
        sources = []
        for cell in json.loads((folder / notebook).read_text(encoding="utf-8"))["cells"]:
            text = "".join(cell["source"])
            if until and text.startswith(until):
                return sources
            if cell["cell_type"] == "code":
                sources.append(text)
        assert until is None, f"找不到「{until}」"
        return sources

    return read
