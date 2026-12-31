"""照學生的樣子操作入門本：裝好實驗夾、跑每一格，再按按鈕、拉滑桿、看畫面上的字。"""
import asyncio
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import ipywidgets as W
import pytest

from add_linear_regression.core import default_source_dir, materialize

NOTEBOOK = "菜市場入門.ipynb"


class Section:
    """入門本的一節。找東西時只看得到沒有藏起來的。"""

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


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    materialize(tmp_path, source_dir=default_source_dir(), run_uv=lambda args: None)
    return tmp_path / "線性回歸"


@pytest.fixture
def sections(folder: Path, monkeypatch) -> list[Section]:
    monkeypatch.setattr(urllib.request, "urlopen", _refuse)
    monkeypatch.syspath_prepend(str(folder))
    for name in ("market", "cabbage"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    names: dict[str, object] = {}
    shown = []
    for source in code_cells(folder):
        if source.startswith("from "):
            exec(source, names)
        else:
            shown.append(Section(eval(source, names)))
    yield shown
    for name in ("market", "cabbage"):
        sys.modules.pop(name, None)


def _refuse(*_, **__):
    raise urllib.error.URLError("no network")


def code_cells(folder: Path) -> list[str]:
    document = json.loads((folder / NOTEBOOK).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in document["cells"] if c["cell_type"] == "code"]


def let_ai_play(section: Section) -> list[str]:
    """按「讓 AI 來」，等它練完，回傳過程中畫面上的字。"""
    seen = []

    async def play():
        section.click("讓 AI 來")
        while len(asyncio.all_tasks()) > 1:
            seen.append(section.text())
            await asyncio.sleep(0.01)

    asyncio.run(play())
    return seen


def test_every_code_cell_is_one_line(folder: Path) -> None:
    assert all(len(source.splitlines()) == 1 for source in code_cells(folder))


def test_line_challenge_starts_after_a_guess(sections) -> None:
    line = sections[0]
    assert line.visible(W.FloatSlider) == []
    line.click("變多")
    assert len(line.visible(W.FloatSlider)) == 2
    assert line.named("讓 AI 來").disabled


def test_dragging_a_slider_moves_the_line_and_the_score(sections) -> None:
    line = sections[0]
    line.click("變少")
    before = line.text()
    line.named("斜度").value = 1.15
    line.named("高低").value = -3
    assert line.named("斜度").continuous_update
    assert "你的平均差 1.24 萬元" in line.text()
    assert line.text() != before
    assert not line.named("讓 AI 來").disabled


def test_ai_line_gets_closer_step_by_step_and_is_compared(sections) -> None:
    line = sections[0]
    line.click("變多")
    line.named("斜度").value = 0.5
    line.named("高低").value = 0
    assert "說出發現" not in line.text()
    seen = let_ai_play(line)
    assert len(set(seen)) > 10
    assert "AI 的平均差 1.24 萬元" in line.text()
    assert "AI 比較準" in line.text()
    assert "說出發現" in line.text()


def test_best_possible_line_ties_with_the_ai(sections) -> None:
    line = sections[0]
    line.click("變多")
    line.named("斜度").value = 1.15
    line.named("高低").value = -3
    let_ai_play(line)
    assert "你和 AI 一樣準" in line.text()
    assert "你贏了" not in line.text()


# ---- 第二節：高麗菜猜價。平均差的數字是另外寫程式算出來的。 ----

FEATURES = ["今天價格", "近 10 日平均", "今天交易量", "月份"]


def try_setting(section: Section, features: list[str], rounds: int) -> None:
    for name in FEATURES:
        section.named(name).value = name in features
    section.named("訓練次數").value = rounds
    section.click("訓練")


def start_pricing(section: Section) -> Section:
    section.click("準一點")
    return section


def submission(folder: Path) -> dict:
    return json.loads((folder / "交件檔.json").read_text(encoding="utf-8"))


def test_pricing_starts_after_a_guess_and_shows_the_baseline(sections) -> None:
    pricing = sections[1]
    assert pricing.visible(W.Checkbox) == []
    pricing.click("準一點")
    assert [c.description for c in pricing.visible(W.Checkbox)] == FEATURES
    assert "猜跟今天一樣" in pricing.text()
    assert "5.17" in pricing.text()


def test_training_needs_at_least_one_kind_of_data(sections) -> None:
    pricing = start_pricing(sections[1])
    for name in FEATURES:
        pricing.named(name).value = False
    assert pricing.named("訓練").disabled
    pricing.named("月份").value = True
    assert not pricing.named("訓練").disabled


def test_each_try_adds_a_row(sections) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 10)
    assert "14.03" in pricing.text()
    try_setting(pricing, ["今天價格", "今天交易量"], 100)
    assert "4.79" in pricing.text()
    try_setting(pricing, FEATURES, 1000)
    assert "4.77" in pricing.text()
    assert "14.03" in pricing.text()


def test_hand_in_needs_two_different_settings_and_a_choice(sections, folder) -> None:
    pricing = start_pricing(sections[1])
    assert pricing.named("產生交件檔").disabled
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 100)
    pricing.named("第 1 次").click()
    assert pricing.named("產生交件檔").disabled
    try_setting(pricing, ["今天價格"], 1000)
    assert not pricing.named("產生交件檔").disabled
    assert not (folder / "交件檔.json").exists()


def test_a_new_try_keeps_the_choice(sections, folder) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 10)
    assert pricing.named("產生交件檔").disabled
    pricing.click("第 2 次")
    try_setting(pricing, ["月份"], 10)
    pricing.click("產生交件檔")
    assert submission(folder)["model"]["features"][0]["name"] == "今天價格"
    assert submission(folder)["trials"][1]["epochs"] == 10
    assert submission(folder)["chosen"] == 2
    pricing.click("第 1 次")
    pricing.click("產生交件檔")
    assert submission(folder)["chosen"] == 1


def test_choosing_a_worse_setting_warns_but_does_not_block(sections) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 10)
    try_setting(pricing, ["今天價格"], 100)
    pricing.click("第 1 次")
    assert "不是最準的" in pricing.text()
    assert not pricing.named("產生交件檔").disabled
    pricing.click("第 2 次")
    assert "不是最準的" not in pricing.text()


def test_equally_accurate_settings_do_not_warn(sections) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    for name in ("第 1 次", "第 2 次"):
        pricing.click(name)
        assert "不是最準的" not in pricing.text()


def test_hand_in_file_is_complete_and_follows_the_documented_formula(sections, folder) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, FEATURES, 1000)
    pricing.click("第 2 次")
    pricing.visible(W.Text)[0].value = "多看幾種資料比較準"
    pricing.click("產生交件檔")

    import cabbage

    assert cabbage.check_file(folder / "交件檔.json", "cabbage-01") == ([], [])
    data = submission(folder)
    assert data["note"] == "多看幾種資料比較準"
    assert [t["features"] for t in data["trials"]] == [["今天價格"], FEATURES]
    assert [t["epochs"] for t in data["trials"]] == [100, 1000]
    assert [round(t["error"], 2) for t in data["trials"]] == [4.99, 4.77]
    assert "交件檔做好了" in pricing.text()

    def by_the_document(days) -> float:
        prices = [day[1] for day in days]
        values = dict(zip(FEATURES, (prices[-1], sum(prices) / 10, days[-1][2], days[-1][0])))
        return data["model"]["bias"] + sum(
            f["weight"] * (values[f["name"]] - f["mean"]) / f["std"] for f in data["model"]["features"]
        )

    quiz = json.loads((folder / "data" / "cabbage_quiz.json").read_text(encoding="utf-8"))
    for name, days in quiz["questions"].items():
        assert data["predictions"][name] == pytest.approx(by_the_document(days))
    rows = cabbage.read_rows()
    assert data["next_day"]["based_on"] == rows[-1][0]
    assert data["next_day"]["prediction"] == pytest.approx(by_the_document([row[1:] for row in rows[-10:]]))


@pytest.mark.parametrize("note", ["", "  "])
def test_missing_finding_warns_but_still_hands_in(sections, folder, note) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    pricing.visible(W.Text)[0].value = note
    pricing.click("產生交件檔")
    assert "還沒寫發現" in pricing.text()
    assert "沒有寫判斷" not in pricing.text()
    assert (folder / "交件檔.json").exists()


def test_changing_the_finding_after_hand_in_says_to_press_again(sections) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    pricing.click("產生交件檔")
    pricing.visible(W.Text)[0].value = "改寫的發現"
    assert "再按一次" in pricing.text()
    assert "交件檔做好了" not in pricing.text()


def test_failed_hand_in_tells_the_student_and_can_be_retried(sections, folder) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    (folder / "交件檔.json").mkdir()  # 寫不進去
    pricing.click("產生交件檔")
    assert "沒有做出交件檔" in pricing.text()
    (folder / "交件檔.json").rmdir()
    pricing.click("產生交件檔")
    assert "交件檔做好了" in pricing.text()


def test_failed_second_hand_in_says_the_file_in_the_folder_is_old(sections, folder) -> None:
    pricing = start_pricing(sections[1])
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    pricing.click("產生交件檔")
    assert "之前產生的" not in pricing.text()
    pricing.click("第 2 次")
    old = folder / "交件檔.json"
    old.chmod(0o444)  # 唯讀，寫不進去
    try:
        pricing.click("產生交件檔")
    finally:
        old.chmod(0o644)
    assert "沒有做出交件檔" in pricing.text()
    assert "資料夾裡的 交件檔.json 是之前產生的，不是這次的，先不要交" in pricing.text()
    pricing.click("產生交件檔")
    assert "交件檔做好了" in pricing.text()
    assert "之前產生的" not in pricing.text()
