"""《線性回歸.ipynb》：共同實驗自己跑得完，整本也跑得完。另外檢查進階班的交件檔。"""
import asyncio
import json
import shutil
from pathlib import Path

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
import pytest

NOTEBOOK = "線性回歸.ipynb"
TEACHER = Path(__file__).resolve().parents[1] / "teacher" / "高麗菜猜價_進階_老師版.ipynb"
BOSS = "回島上找菜市場老闆"


@pytest.fixture
def common(kernel, code_cells):
    """只跑共同實驗，後面兩段都不跑。"""
    return kernel.run(code_cells(NOTEBOOK, until="# 深入探索"))


@pytest.fixture
def fast(monkeypatch):
    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: sleep(0))


def press(section, name: str) -> list[str]:
    """按一個會動的按鈕，等它跑完，回傳過程中畫面上的字。"""
    seen = []

    async def play():
        section.click(name)
        while len(asyncio.all_tasks()) > 1:
            seen.append(section.text())
            await asyncio.sleep(0)

    asyncio.run(play())
    return seen


def source_of(folder: Path, notebook: str) -> list[dict]:
    return json.loads((folder / notebook).read_text(encoding="utf-8"))["cells"]


# ---- 整本 ----

def test_common_part_runs_alone_and_shows_five_experiments(common) -> None:
    assert len(common) == 5


def test_common_part_needs_no_code_reading(code_cells) -> None:
    assert all(len(source.splitlines()) == 1 for source in code_cells(NOTEBOOK, until="# 深入探索"))


def test_common_part_ends_with_a_code_cell_for_run_above(folder) -> None:
    # VS Code 只在程式格上有「執行以上的儲存格」。
    cells = source_of(folder, NOTEBOOK)
    end = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("# 深入探索"))
    assert cells[end - 1]["cell_type"] == "code"
    assert "執行以上的儲存格" in "".join(cells[end - 1]["source"])
    assert BOSS in "".join(cells[end - 2]["source"])
    assert BOSS in "".join(cells[-1]["source"])


def test_whole_notebook_runs_and_matches_the_expected_numbers(kernel, code_cells, capsys) -> None:
    kernel.run(code_cells(NOTEBOOK))
    plt.close("all")
    assert np.allclose(kernel.names["model"].coef_, kernel.names["w_multi"], atol=0.1)
    assert round(float(kernel.names["w"]), 3) == 1.060
    output = capsys.readouterr().out
    assert "只用來客數：平均差 3.25 萬元，R² 0.63" in output
    assert "來客數加收入：平均差 1.28 萬元，R² 0.94" in output


def test_deep_part_runs_without_the_common_part(kernel, code_cells) -> None:
    sources = code_cells(NOTEBOOK)
    kernel.run(sources[len(code_cells(NOTEBOOK, until="# 深入探索")):])
    plt.close("all")


def test_line_challenge_appears_once_in_all_notebooks(folder) -> None:
    code = ["".join(c["source"]) for path in folder.glob("*.ipynb") for c in source_of(folder, path.name) if c["cell_type"] == "code"]
    assert sum(source.startswith("拉線挑戰()") for source in code) == 1
    assert not any("FloatSlider" in source for source in code)


# ---- 五個實驗 ----

def test_scatter_shows_after_a_guess(common) -> None:
    scatter = common[0]
    assert "<svg" not in scatter.text()
    scatter.click("變多")
    assert scatter.text().count("<circle") == 97


def test_line_challenge_starts_after_a_guess(common) -> None:
    line = common[1]
    assert line.visible(W.FloatSlider) == []
    line.click("一樣準")
    assert [s.description for s in line.visible(W.FloatSlider)] == ["斜率", "截距"]
    assert line.named("讓 AI 來").disabled


def draw_line(line, slope: float, height: float) -> None:
    line.click("一樣準")
    line.named("斜率").value = slope
    line.named("截距").value = height


def test_dragging_a_slider_moves_the_line_and_the_score(common) -> None:
    line = common[1]
    line.click("一樣準")
    before = line.text()
    draw_line(line, 1.15, -3)
    assert line.named("斜率").continuous_update
    assert "你的平均差 1.24 萬元" in line.text()
    assert line.text() != before
    assert not line.named("讓 AI 來").disabled


def test_ai_line_gets_closer_step_by_step_and_is_compared(common, fast) -> None:
    line = common[1]
    draw_line(line, 0.5, 0)
    assert "說出發現" not in line.text()
    assert line.text().count("<line") == 1
    assert len(set(press(line, "讓 AI 來"))) > 10
    assert line.text().count("<line") == 2
    assert "AI 的平均差 1.24 萬元" in line.text()
    assert "AI 比較準" in line.text()
    assert "小數 2 位" in line.text()
    assert "說出發現" in line.text()


def test_best_possible_line_ties_with_the_ai(common, fast) -> None:
    line = common[1]
    draw_line(line, 1.15, -3)
    press(line, "讓 AI 來")
    assert "平手" in line.text()
    assert "AI 比較準，" not in line.text()
    assert "平方誤差，不是平均差" in line.text()


def test_no_slider_position_beats_the_ai(common) -> None:
    import market

    stalls = market._Stalls()
    *_, ai = stalls.train(100)
    mine = [stalls.gap((w, b)) for w in np.arange(-1, 2.01, 0.05) for b in np.arange(-10, 10.1, 0.5)]
    assert round(min(mine), 2) == round(stalls.gap(ai), 2)


def test_errors_cancel_when_added_but_not_when_averaged(common) -> None:
    cancel = common[2]
    assert "直接相加" not in cancel.text()
    cancel.click("很準")
    text = cancel.text()
    assert "+4、0、-4" in text and "+1、0、-1" in text
    assert "2.67 萬元" in text and "10.67" in text
    assert text.count("0.67") == 3  # 乙線兩格，加上 10.67 的後半


@pytest.mark.parametrize("name,gap,told", [
    ("太小", "4.34", "離最好的線還很遠"), ("適當", "1.24", "收斂"), ("來回跳", "1.68", "震盪"), ("爆掉", "1,366", "越跨越遠"),
])
def test_each_learning_rate_shows_its_line_and_error_curve(common, fast, name, gap, told) -> None:
    rate = common[3]
    rate.click("越大越好")
    seen = press(rate, name)
    assert len(set(seen)) > 10
    assert f"平均差 {gap}" in rate.text()
    assert told in rate.text()
    assert "<polyline" in rate.text() and "<line" in rate.text()
    assert not rate.named(name).disabled


def test_learning_rate_buttons_wait_for_the_walk_to_finish(common) -> None:
    rate = common[3]
    rate.click("越大越好")

    async def play():
        rate.click("適當")
        await asyncio.sleep(0)
        disabled = [rate.named(name).disabled for name in ("太小", "適當", "來回跳", "爆掉")]
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        return disabled

    assert asyncio.run(play()) == [True] * 4


def test_adding_income_is_more_accurate(common) -> None:
    income = common[4]
    income.click("更準")
    assert "3.27 萬元" in income.text()
    assert "1.28 萬元" in income.text()


def test_mae_is_introduced_once(folder) -> None:
    mentions = [
        (path.name, "".join(cell["source"]))
        for path in folder.glob("*.ipynb")
        for cell in source_of(folder, path.name)
        if "MAE" in "".join(cell["source"])
    ]
    assert len(mentions) == 1
    notebook, text = mentions[0]
    assert notebook == NOTEBOOK
    assert text.startswith("## 2 拉線挑戰")
    assert text.count("MAE") == 2
    assert text.endswith("英文縮寫是 MAE。  \n  MAE ＝ |猜的獲利 － 真正的獲利| 的總和 ÷ 攤位數")


# ---- 進階班的交件檔 ----

def test_advanced_hand_in_matches_the_chosen_try_and_passes_the_check(kernel, code_cells, folder, capsys) -> None:
    shutil.copy(TEACHER, folder)
    kernel.run(code_cells(TEACHER.name))
    plt.close("all")
    import cabbage

    assert cabbage.check_file(folder / "交件檔.json", "cabbage-01") == ([], [])
    data = json.loads((folder / "交件檔.json").read_text(encoding="utf-8"))
    chosen = data["trials"][data["chosen"] - 1]
    features = data["model"]["features"]
    assert [f["name"] for f in features] == chosen["features"]
    values = {"今天價格": lambda p: p[-1], "近 5 日平均": lambda p: p[-5:].mean(), "近 10 日平均": lambda p: p[-10:].mean()}

    def by_the_document(history) -> float:
        return data["model"]["bias"] + sum(f["weight"] * (values[f["name"]](history["價格"]) - f["mean"]) / f["std"] for f in features)

    for name, history in cabbage.load_quiz()[1].items():
        assert data["predictions"][name] == pytest.approx(by_the_document(history))
    output = capsys.readouterr().out
    assert "提醒" not in output
    assert "三邊都算得出來" in output
    assert "老闆的老方法平均差 5.17 元，R² 0.66" in output
    assert output.count("訓練平均差") == len(data["trials"])
    for line in output.splitlines():
        if "訓練平均差" in line:
            assert line.count("R²") == 3
