"""照學生的樣子操作入門班的委託本。平均差的數字是另外寫程式算出來的。"""
import json
from pathlib import Path

import ipywidgets as W
import pytest

NOTEBOOK = "高麗菜猜價_入門.ipynb"


@pytest.fixture
def pricing_cell(kernel, code_cells):
    return kernel.run(code_cells(NOTEBOOK))[0]


def test_every_code_cell_is_one_line(code_cells) -> None:
    assert all(len(source.splitlines()) == 1 for source in code_cells(NOTEBOOK))


def test_price_chart_is_shown_before_the_guess(pricing_cell) -> None:
    assert "以前的菜價" in pricing_cell.text()
    assert "<polyline" in pricing_cell.text()
    assert "nan" not in pricing_cell.text()


FEATURES = ["今天價格", "近 10 日平均", "今天交易量", "月份"]


def try_setting(section, features: list[str], rounds: int) -> None:
    for name in FEATURES:
        section.named(name).value = name in features
    section.named("訓練次數").value = rounds
    section.click("訓練")


def start_pricing(section):
    section.click("準一點")
    return section


def submission(folder: Path) -> dict:
    return json.loads((folder / "交件檔.json").read_text(encoding="utf-8"))


def test_pricing_starts_after_a_guess_and_shows_the_baseline(pricing_cell) -> None:
    pricing = pricing_cell
    assert pricing.visible(W.Checkbox) == []
    pricing.click("準一點")
    assert [c.description for c in pricing.visible(W.Checkbox)] == FEATURES
    assert "老闆的老方法" in pricing.text()
    assert "5.17" in pricing.text()


def test_training_needs_at_least_one_kind_of_data(pricing_cell) -> None:
    pricing = start_pricing(pricing_cell)
    for name in FEATURES:
        pricing.named(name).value = False
    assert pricing.named("訓練").disabled
    pricing.named("月份").value = True
    assert not pricing.named("訓練").disabled


def test_each_try_adds_a_row(pricing_cell) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 10)
    assert "14.03" in pricing.text()
    try_setting(pricing, ["今天價格", "今天交易量"], 100)
    assert "4.79" in pricing.text()
    try_setting(pricing, FEATURES, 1000)
    assert "4.77" in pricing.text()
    assert "14.03" in pricing.text()


def test_hand_in_needs_two_different_settings_and_a_choice(pricing_cell, folder) -> None:
    pricing = start_pricing(pricing_cell)
    assert pricing.named("產生交件檔").disabled
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 100)
    pricing.named("第 1 次").click()
    assert pricing.named("產生交件檔").disabled
    try_setting(pricing, ["今天價格"], 1000)
    assert not pricing.named("產生交件檔").disabled
    assert not (folder / "交件檔.json").exists()


def test_a_new_try_keeps_the_choice(pricing_cell, folder) -> None:
    pricing = start_pricing(pricing_cell)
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


def test_choosing_a_worse_setting_warns_but_does_not_block(pricing_cell) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 10)
    try_setting(pricing, ["今天價格"], 100)
    pricing.click("第 1 次")
    assert "不是最準的" in pricing.text()
    assert not pricing.named("產生交件檔").disabled
    pricing.click("第 2 次")
    assert "不是最準的" not in pricing.text()


def test_equally_accurate_settings_do_not_warn(pricing_cell) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    for name in ("第 1 次", "第 2 次"):
        pricing.click(name)
        assert "不是最準的" not in pricing.text()


def test_hand_in_file_is_complete_and_follows_the_documented_formula(pricing_cell, folder) -> None:
    pricing = start_pricing(pricing_cell)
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
        prices = [day[2] for day in days]
        values = dict(zip(FEATURES, (prices[-1], sum(prices) / 10, days[-1][3], days[-1][1])))
        return data["model"]["bias"] + sum(
            f["weight"] * (values[f["name"]] - f["mean"]) / f["std"] for f in data["model"]["features"]
        )

    quiz = json.loads((folder / "data" / "cabbage_quiz.json").read_text(encoding="utf-8"))
    past = cabbage.read_rows(cabbage.PAST_CSV)
    for name, today in quiz["questions"].items():
        end = [row[0] for row in past].index(today) + 1
        assert data["predictions"][name] == pytest.approx(by_the_document(past[end - 10 : end]))
    rows = cabbage.read_rows()
    assert data["next_day"]["based_on"] == rows[-1][0]
    assert data["next_day"]["prediction"] == pytest.approx(by_the_document(rows[-10:]))


def test_hand_in_does_not_send_the_student_to_a_section_this_notebook_does_not_have(pricing_cell) -> None:
    two_tries(pricing_cell)
    pricing_cell.click("產生交件檔")
    assert "交件檔做好了" in pricing_cell.text()
    assert "當今天算的" not in pricing_cell.text()
    assert "第 5 節" not in pricing_cell.text()


@pytest.mark.parametrize("note", ["", "  "])
def test_missing_finding_warns_but_still_hands_in(pricing_cell, folder, note) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    pricing.visible(W.Text)[0].value = note
    pricing.click("產生交件檔")
    assert "還沒寫發現" in pricing.text()
    assert "沒有寫判斷" not in pricing.text()
    assert (folder / "交件檔.json").exists()


def test_changing_the_finding_after_hand_in_says_to_press_again(pricing_cell) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    pricing.click("產生交件檔")
    pricing.visible(W.Text)[0].value = "改寫的發現"
    assert "再按一次" in pricing.text()
    assert "交件檔做好了" not in pricing.text()


def test_failed_hand_in_tells_the_student_and_can_be_retried(pricing_cell, folder) -> None:
    pricing = start_pricing(pricing_cell)
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, ["今天價格"], 1000)
    pricing.click("第 1 次")
    (folder / "交件檔.json").mkdir()  # 寫不進去
    pricing.click("產生交件檔")
    assert "沒有做出交件檔" in pricing.text()
    (folder / "交件檔.json").rmdir()
    pricing.click("產生交件檔")
    assert "交件檔做好了" in pricing.text()


def test_failed_second_hand_in_says_the_file_in_the_folder_is_old(pricing_cell, folder) -> None:
    pricing = start_pricing(pricing_cell)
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


def two_tries(pricing):
    start_pricing(pricing)
    try_setting(pricing, ["今天價格"], 100)
    try_setting(pricing, FEATURES, 1000)
    pricing.click("第 2 次")
    pricing.visible(W.Text)[0].value = "多看幾種資料比較準"


def test_running_the_cells_again_keeps_tries_choice_and_finding(pricing_cell, kernel, code_cells, folder) -> None:
    two_tries(pricing_cell)
    again = kernel.run(code_cells(NOTEBOOK))[0]
    assert "4.99" in again.text() and "4.77" in again.text()
    assert again.visible(W.Text)[0].value == "多看幾種資料比較準"
    again.click("產生交件檔")
    data = submission(folder)
    assert data["chosen"] == 2
    assert [t["epochs"] for t in data["trials"]] == [100, 1000]
    assert data["note"] == "多看幾種資料比較準"
    try_setting(again, ["月份"], 10)
    assert again.named("第 3 次")


def test_a_hand_in_before_the_rerun_still_goes_stale_when_the_choice_changes(pricing_cell, kernel, code_cells) -> None:
    two_tries(pricing_cell)
    pricing_cell.click("產生交件檔")
    again = kernel.run(code_cells(NOTEBOOK))[0]
    assert "交件檔做好了" in again.text()
    again.click("第 1 次")
    assert "再按一次" in again.text()


def test_clear_forgets_tries_and_choice_but_keeps_finding_and_file(pricing_cell, kernel, code_cells, folder) -> None:
    assert two_tries(pricing_cell) is None
    pricing_cell.click("產生交件檔")
    before = submission(folder)
    pricing_cell.click("清除紀錄")
    assert "4.77" not in pricing_cell.text()
    assert "之前產生的" in pricing_cell.text()
    assert pricing_cell.visible(W.Text)[0].value == "多看幾種資料比較準"
    assert pricing_cell.named("產生交件檔").disabled
    assert pricing_cell.named("清除紀錄").disabled
    assert submission(folder) == before
    again = kernel.run(code_cells(NOTEBOOK))[0]
    assert "4.77" not in again.text()
    try_setting(again, ["今天價格"], 10)
    assert "第 1 次" in again.text() and "第 2 次" not in again.text()


def test_clear_does_not_mention_a_file_that_is_not_there(pricing_cell) -> None:
    two_tries(pricing_cell)
    pricing_cell.click("清除紀錄")
    assert "紀錄清掉了" in pricing_cell.text()
    assert "之前產生的" not in pricing_cell.text()
