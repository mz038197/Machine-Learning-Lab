import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from add_linear_regression.experiment import cabbage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import cabbage_quiz  # noqa: E402


def _season(year: int) -> list[tuple]:
    # 價格用流水號，才看得出每一題拿的是哪一天。
    first = date(year, 6, 1)
    days = [first + timedelta(days=i) for i in range(153) if i % 7]
    return [(d.isoformat(), d.month, year * 1000.0 + i, 5.0) for i, d in enumerate(days)]


SEASONS = [_season(2022), _season(2023)]


def test_draw_gives_the_date_of_today_and_the_answer_is_the_next_trading_day() -> None:
    questions, answers = cabbage_quiz.draw(SEASONS, "測試用")
    assert list(questions) == list(answers) == list(cabbage.QUESTIONS)
    prices = {row[0]: row[2] for season in SEASONS for row in season}
    for q, today in questions.items():
        assert answers[q]["today_price"] == prices[today]
        assert answers[q]["price"] == prices[today] + 1 == prices[answers[q]["date"]]


def test_questions_are_at_least_10_days_and_an_answer_apart() -> None:
    for seed in range(50):
        _, answers = cabbage_quiz.draw(SEASONS, str(seed))
        used = [a["price"] - back for a in answers.values() for back in range(11)]
        assert len(used) == len(set(used)) == 220


def test_questions_are_not_in_date_order_and_change_with_the_seed() -> None:
    first, answers = cabbage_quiz.draw(SEASONS, "1")
    dates = [a["date"] for a in answers.values()]
    assert dates != sorted(dates)
    assert first == cabbage_quiz.draw(SEASONS, "1")[0]
    assert first != cabbage_quiz.draw(SEASONS, "2")[0]


def test_score_compares_with_guessing_the_same_as_today() -> None:
    answers = {q: {"price": 30.0, "today_price": 26.0, "date": "2022-06-01"} for q in cabbage.QUESTIONS}
    predictions = {q: 33.0 for q in cabbage.QUESTIONS}
    assert cabbage_quiz.score(predictions, answers) == (3.0, 4.0)


def test_shipped_quiz_has_only_the_date_of_today() -> None:
    quiz = json.loads(cabbage.QUIZ_JSON.read_text(encoding="utf-8"))
    assert set(quiz) == {"quiz_id", "questions"}
    assert quiz["quiz_id"] == "cabbage-01"
    assert tuple(quiz["questions"]) == cabbage.QUESTIONS
    for today in quiz["questions"].values():
        assert today[:4] in ("2022", "2023")
        assert date.fromisoformat(today).month in range(6, 11)


def test_written_quiz_can_be_read_back(monkeypatch, tmp_path) -> None:
    today = json.loads(cabbage.QUIZ_JSON.read_text(encoding="utf-8"))["questions"]
    monkeypatch.setattr(cabbage_quiz.cabbage, "QUIZ_JSON", tmp_path / "quiz.json")
    cabbage_quiz._write_quiz("cabbage-99", today)
    quiz_id, questions = cabbage.load_quiz(tmp_path / "quiz.json")
    assert quiz_id == "cabbage-99"
    assert {q: h["日期"][-1].isoformat() for q, h in questions.items()} == today


@pytest.mark.parametrize("name", ["build_briefs.py", "cabbage_quiz.py", "update_cabbage.py"])
def test_tools_do_not_contain_a_seed(name: str) -> None:
    source = (Path(cabbage_quiz.__file__).parent / name).read_text(encoding="utf-8")
    assert not re.search(r"seed\s*=\s*[\"'\d]", source)
