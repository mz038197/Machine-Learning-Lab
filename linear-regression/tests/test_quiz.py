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


def test_draw_gives_20_questions_of_10_days_and_the_answer_is_the_next_trading_day() -> None:
    questions, answers = cabbage_quiz.draw(SEASONS, "測試用")
    assert list(questions) == list(answers) == list(cabbage.QUESTIONS)
    prices = {row[2]: row[0] for season in SEASONS for row in season}
    for q in questions:
        window = [day[1] for day in questions[q]]
        assert window == [window[0] + i for i in range(10)]
        assert answers[q]["price"] == window[-1] + 1
        assert answers[q]["today_price"] == window[-1]
        assert answers[q]["date"] == prices[window[-1] + 1]


def test_no_day_is_used_twice_so_no_question_shows_another_answer() -> None:
    for seed in range(50):
        questions, answers = cabbage_quiz.draw(SEASONS, str(seed))
        used = [day[1] for q in questions for day in questions[q]] + [a["price"] for a in answers.values()]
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


def test_shipped_quiz_has_20_questions_without_dates_or_answers() -> None:
    text = cabbage.QUIZ_JSON.read_text(encoding="utf-8")
    assert set(json.loads(text)) == {"quiz_id", "columns", "questions"}
    assert not re.search(r"20\d\d|11[0-9]\.", text)
    quiz_id, questions = cabbage.load_quiz()
    assert quiz_id == "cabbage-01"
    assert tuple(questions) == cabbage.QUESTIONS
    for days in questions.values():
        assert days.shape == (10, 3)
        assert set(days[:, 0]) <= {6, 7, 8, 9, 10}


def test_shipped_quiz_days_are_not_in_the_training_data() -> None:
    known = {row[1:] for row in cabbage.read_rows()}
    _, questions = cabbage.load_quiz()
    for days in questions.values():
        # 單獨一天可能剛好同價同量，連續兩天都一樣就是同一段日子。
        same = [tuple(day) in known for day in days.tolist()]
        assert not any(a and b for a, b in zip(same, same[1:]))


@pytest.mark.parametrize("name", ["build_briefs.py", "cabbage_quiz.py", "update_cabbage.py"])
def test_tools_do_not_contain_a_seed(name: str) -> None:
    source = (Path(cabbage_quiz.__file__).parent / name).read_text(encoding="utf-8")
    assert not re.search(r"seed\s*=\s*[\"'\d]", source)
