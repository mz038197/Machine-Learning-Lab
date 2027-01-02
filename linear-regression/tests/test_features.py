"""欄位只寫一次：練習資料、考題、下一個交易日都用同一段程式算，而且只拿得到今天為止的菜價。"""
import json
import urllib.error
from datetime import date, timedelta

import numpy as np
import pytest

from add_linear_regression.experiment import cabbage

PASSED = "三邊都算得出來：練習資料、20 題考題、下一個交易日。可以往下訓練。\n"
FAILED = "還不能用，先修好這些地方："


def _refuse(*_, **__):
    raise urllib.error.URLError("no network")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(cabbage.urllib.request, "urlopen", _refuse)


@pytest.fixture
def check(capsys):
    """檢查「今天價格」加上一個欄位，回傳印出來的每一行。"""

    def run(feature, name="我的欄位"):
        capsys.readouterr()  # 前面印過的不算
        cabbage.check_features(lambda history: [history["價格"][-1], feature(history)], ["今天價格", name])
        return capsys.readouterr().out.splitlines()

    return run


def _today(history):
    return history["日期"][-1]


def _all_todays():
    sides = [*cabbage.load_practice()[0], *cabbage.load_quiz()[1].values(), cabbage.latest_days()[1]]
    return [_today(history) for history in sides]


# ---- 三邊拿到的資料 ----

def test_practice_only_uses_days_and_answers_from_2024() -> None:
    histories, y = cabbage.load_practice()
    rows = cabbage.read_rows()
    assert rows[0][0] >= "2024-01-01"
    assert [_today(h).isoformat() for h in histories] == [row[0] for row in rows[9:-1]]
    assert y.tolist() == [row[2] for row in rows[10:]]


def test_past_prices_cover_2021_to_2023_and_join_the_table() -> None:
    past = [date.fromisoformat(row[0]) for row in cabbage.read_rows(cabbage.PAST_CSV)]
    assert (past[0], past[-1].year) == (date(2021, 1, 1), 2023)
    days = past + [date.fromisoformat(row[0]) for row in cabbage.read_rows()]
    assert days == sorted(set(days))
    assert max(b - a for a, b in zip(past, past[1:])) < timedelta(days=14)  # 過年連休，不是缺資料


def test_every_question_can_look_back_400_days() -> None:
    for history in cabbage.load_quiz()[1].values():
        assert len(history["價格"]) >= 400


def test_no_side_can_see_prices_after_today() -> None:
    quiz = json.loads(cabbage.QUIZ_JSON.read_text(encoding="utf-8"))["questions"]
    prices = {row[0]: row[2] for row in cabbage.read_rows(cabbage.PAST_CSV) + cabbage.read_rows()}
    today, latest = cabbage.latest_days()
    practice = cabbage.load_practice()[0]
    expected = [row[0] for row in cabbage.read_rows()[9:-1]] + list(quiz.values()) + [today]
    for day, history in zip(expected, [*practice, *cabbage.load_quiz()[1].values(), latest], strict=True):
        assert history["日期"][-1].isoformat() == day == max(history["日期"]).isoformat()
        assert history["價格"][-1] == prices[day]
        assert len({len(values) for values in history.values()}) == 1
        # 切片會留著原本的資料（.base），從那裡看得到後面的日子。
        assert all(values.base is None for values in history.values())


def test_changing_one_history_does_not_change_the_others() -> None:
    histories, _ = cabbage.load_practice()
    before = histories[1]["價格"].copy()
    histories[0]["價格"][:] = 0
    assert np.array_equal(histories[1]["價格"], before)


# ---- 通過 ----

HOLIDAYS = {date(2022, 9, 9), date(2023, 10, 9), date(2024, 2, 8)}


@pytest.mark.parametrize("feature", [
    lambda h: _today(h).year,
    lambda h: _today(h).weekday(),
    lambda h: h["價格"][-30:].mean(),
    lambda h: h["價格"][-400:].mean(),
    lambda h: _today(h) + timedelta(days=1) in HOLIDAYS,
    lambda h: h["價格"][h["日期"] <= _today(h) - timedelta(days=365)][-1],
    lambda h: h["價格"][h["月份"] == h["月份"][-1]].mean(),
    lambda h: h["價格"].max(),
    lambda h: h["價格"].min(),
    lambda h: len(h["價格"]),
    lambda h: (h["價格"] < h["價格"][-1]).mean(),
    lambda h: np.diff(h["價格"]).max(),
    lambda h: (h["價格"] / h["交易量"]).mean(),
    lambda h: np.corrcoef(h["價格"], h["交易量"])[0, 1],
    lambda h: max(p for p, m in zip(h["價格"], h["月份"]) if m == h["月份"][-1]),
    lambda h: np.sort(h["價格"])[-10:].mean(),
    lambda h: np.sort(h["價格"])[:10].mean(),
    lambda h: float(np.dot(h["價格"][::-1], 0.02 * 0.98 ** np.arange(len(h["價格"])))),
    lambda h: sum(list(h["價格"])[-400:]) / 400,
    lambda h: next((i for i, p in enumerate(h["價格"][::-1]) if p > 90), 999),
], ids=["年份", "星期幾", "近 30 天平均", "近 400 天平均", "連假前", "去年同一天", "歷年同月平均", "到今天為止最高", "到今天為止最低", "第幾天",
        "比過去幾成的日子貴", "最大的漲幅", "價格除以交易量的平均", "價格和交易量的相關", "歷年同月最高", "最貴的 10 天", "最便宜的 10 天", "越近越重要的平均", "清單寫的近 400 天平均",
        "離上次超過 90 元幾天"])
def test_any_feature_known_today_passes(check, feature) -> None:
    assert check(feature) == [PASSED.strip()]


def test_outside_data_that_covers_every_side_passes(check) -> None:
    temperature = {day.isoformat(): 25.0 + day.month for day in _all_todays()}
    assert check(lambda h: temperature[_today(h).isoformat()], "氣溫") == [PASSED.strip()]


# ---- 沒過 ----

def test_outside_data_that_only_covers_practice_names_the_other_sides(check) -> None:
    temperature = {_today(h).isoformat(): 25.0 for h in cabbage.load_practice()[0]}
    lines = check(lambda h: temperature.get(_today(h).isoformat()), "氣溫")
    quiz = list(json.loads(cabbage.QUIZ_JSON.read_text(encoding="utf-8"))["questions"].values())
    listed = "、".join(f"第 {i} 題（{day}）" for i, day in enumerate(quiz[:5], start=1))
    today = cabbage.read_rows()[-1][0]
    assert lines == [
        FAILED,
        f" - 考題：「氣溫」有 20 題算不出來：{listed}……共 20 題。這幾天可能沒有資料。",
        f" - 下一個交易日：「氣溫」在今天（{today}）算不出來。這一天可能還沒有資料。",
    ]


@pytest.mark.parametrize("empty", [None, float("nan"), np.nan, float("inf")])
def test_a_few_missing_practice_days_are_all_listed(check, empty) -> None:
    gone = {"2024-03-05", "2024-03-06", "2024-03-07"}
    lines = check(lambda h: empty if _today(h).isoformat() in gone else 1.0, "氣溫")
    assert lines == [FAILED, " - 練習資料：「氣溫」有 3 天算不出來：2024-03-05、2024-03-06、2024-03-07。這幾天可能沒有資料。"]


def test_outside_data_looked_up_without_a_default_says_which_side_stopped(check) -> None:
    temperature = {_today(h).isoformat(): 25.0 for h in cabbage.load_practice()[0]}
    lines = check(lambda h: temperature[_today(h).isoformat()], "氣溫")
    first = json.loads(cabbage.QUIZ_JSON.read_text(encoding="utf-8"))["questions"]["Q01"]
    today = cabbage.read_rows()[-1][0]
    assert lines == [
        FAILED,
        f" - 考題：有 20 題算到一半出錯，第一題是第 1 題（{first}）。錯誤是：KeyError: '{first}'。",
        f" - 下一個交易日：在今天（{today}）算到一半出錯。錯誤是：KeyError: '{today}'。",
    ]


def _questions_shorter_than(days):
    return sum(len(history["價格"]) < days for history in cabbage.load_quiz()[1].values())


@pytest.mark.parametrize("feature", [
    lambda h: h["價格"][-600:].mean(),
    lambda h: h["價格"][-600:].max(),
    lambda h: h["價格"][-600:].min(),
    lambda h: h["價格"][-600:-590].mean(),
])
def test_looking_back_too_far_is_not_silently_shortened(check, feature) -> None:
    assert check(feature, "近 600 天") == [FAILED, f" - 考題：「近 600 天」歷史不夠長，有 {_questions_shorter_than(600)} 題翻到資料的開頭了。請少翻幾天。"]


def test_looking_back_too_far_in_outside_data_is_named(check) -> None:
    temperature = {row[0]: 25.0 for row in cabbage.read_rows(cabbage.PAST_CSV) + cabbage.read_rows()}
    lines = check(lambda h: np.mean([temperature[day.isoformat()] for day in h["日期"][-600:]]), "近 600 天氣溫")
    assert lines == [FAILED, f" - 考題：「近 600 天氣溫」歷史不夠長，有 {_questions_shorter_than(600)} 題翻到資料的開頭了。請少翻幾天。"]


def test_looking_back_too_far_by_date_is_reported(check) -> None:
    lines = check(lambda h: h["價格"][h["日期"] >= _today(h) - timedelta(days=900)].mean(), "近 900 天")
    assert lines[-1].startswith(" - 考題：「近 900 天」歷史不夠長，有 ")
    lines = check(lambda h: h["價格"][h["日期"] <= _today(h) - timedelta(days=365 * 3)][-1])
    assert any("考題：歷史不夠長" in line for line in lines)


def test_only_the_feature_that_looks_back_too_far_is_named(capsys) -> None:
    cabbage.check_features(
        lambda h: [h["價格"][-1], h["價格"][-5:].mean(), h["價格"][-600:].max(), h["價格"].mean()],
        ["今天價格", "近 5 日平均", "近 600 天最高", "到今天為止的平均"],
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "考題：「近 600 天最高」歷史不夠長" in lines[1]


@pytest.mark.parametrize("feature", [
    lambda h: np.mean(list(h["價格"])[-600:]),
    lambda h: np.mean(h["價格"].tolist()[-600:]),
    lambda h: np.array(h["價格"])[-600:].mean(),
    lambda h: h["價格"][::-1][:600].mean(),
    lambda h: h["價格"][max(0, len(h["價格"]) - 600):].mean(),
    lambda h: np.mean([p for p in h["價格"]][-600:]),
])
def test_looking_back_too_far_through_a_list_is_not_silently_shortened(check, feature) -> None:
    assert check(feature, "近 600 天") == [FAILED, f" - 考題：「近 600 天」歷史不夠長，有 {_questions_shorter_than(600)} 題翻到資料的開頭了。請少翻幾天。"]


def test_looking_back_too_far_with_a_date_loop_is_reported(check) -> None:
    lines = check(lambda h: np.mean([p for d, p in zip(h["日期"], h["價格"]) if d >= _today(h) - timedelta(days=900)]), "近 900 天")
    assert lines[1].startswith(" - 考題：「近 900 天」歷史不夠長，有 ")


def test_looking_back_too_far_by_position_is_not_reported_as_a_code_error(check) -> None:
    assert check(lambda h: h["價格"][-600]) == [FAILED, f" - 考題：歷史不夠長，有 {_questions_shorter_than(600)} 題翻到資料的開頭了。請少翻幾天。"]


def test_looking_back_past_the_start_names_every_side(check) -> None:
    lines = check(lambda h: h["價格"][-3000:].mean())
    assert [line.split("：")[0] for line in lines[1:]] == [" - 練習資料", " - 考題", " - 下一個交易日"]
    assert "有 861 天翻到資料的開頭了" in lines[1]


def test_code_error_names_the_first_practice_day(check) -> None:
    lines = check(lambda h: h["價錢"][-1])
    assert lines[1] == " - 練習資料：有 861 天算到一半出錯，第一天是 2024-01-12。錯誤是：KeyError: '價錢'。"
    assert len(lines) == 4


@pytest.mark.parametrize("value", ["很熱", [1.0, 2.0]])
def test_a_feature_that_is_not_one_number_is_explained(check, value) -> None:
    assert "錯誤是：ValueError: 第 2 個欄位不是一個數字。" in check(lambda h: value)[1]


def test_counts_and_first_column_are_checked(capsys) -> None:
    cabbage.check_features(lambda h: [h["價格"][-5:].mean(), h["價格"][-1], 1.0], ["近 5 日平均", "今天價格"])
    assert capsys.readouterr().out.splitlines() == [
        FAILED,
        " - 算出 3 個欄位，feature_names 有 2 個名稱，要一樣多。",
        " - 第一個欄位要是今天價格。",
    ]


def test_check_hides_what_the_student_code_prints_and_warns(check, recwarn) -> None:
    def noisy(history):
        print("偵錯")
        return np.array([]).mean()

    assert not any("偵錯" in line for line in check(noisy))
    assert not recwarn.list
