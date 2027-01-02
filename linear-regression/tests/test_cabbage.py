import json
import urllib.error
from datetime import date

import numpy as np
import pytest

from add_linear_regression.experiment import cabbage

ALL = {f"Q{i:02d}": np.float64(20 + i) for i in range(1, 21)}


def _save(tmp_path, **changes):
    values = dict(
        predictions=ALL,
        next_day=("2026-12-31", np.array([34.1])),
        feature_names=["今天價格", "近 5 日平均"],
        w=np.array([8.9, 8.1]), b=np.float64(26.0), mu=np.array([26.0, 26.5]), sigma=np.array([17.7, 17.1]),
        trials=[{"features": ["今天價格"], "epochs": None, "error": np.float64(4.99)}],
        note="一句判斷", folder=tmp_path,
    )
    return cabbage.save_submission(**(values | changes))


def test_saved_submission_passes_the_check_and_keeps_the_values(tmp_path) -> None:
    path = _save(tmp_path)
    assert cabbage.check_file(path, "cabbage-01") == ([], [])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["predictions"]["Q20"] == 40
    assert data["next_day"] == {"based_on": "2026-12-31", "prediction": 34.1}
    assert data["model"]["features"][1] == {"name": "近 5 日平均", "weight": 8.1, "mean": 26.5, "std": 17.1}
    assert data["model"]["bias"] == 26.0
    assert data["trials"] == [{"features": ["今天價格"], "epochs": None, "error": 4.99}]


def test_chosen_is_written_only_when_given(tmp_path) -> None:
    assert "chosen" not in json.loads(_save(tmp_path).read_text(encoding="utf-8"))
    path = _save(tmp_path, chosen=np.int64(1))
    assert json.loads(path.read_text(encoding="utf-8"))["chosen"] == 1
    assert cabbage.check_file(path, "cabbage-01") == ([], [])


@pytest.mark.parametrize("chosen,message", [
    (1, "第 1 組用的欄位是 今天價格，交的模型用的是 今天價格、近 5 日平均"),
    (0, "第幾組"),
    (2, "第幾組"),
    ("第 1 組", "第幾組"),
])
def test_choice_that_does_not_fit_the_model_warns_but_still_saves(tmp_path, capsys, chosen, message) -> None:
    path = _save(tmp_path, chosen=chosen)
    assert cabbage.check_file(path, "cabbage-01") == ([], [])
    assert message in capsys.readouterr().out


def test_choice_that_fits_the_model_does_not_warn(tmp_path, capsys) -> None:
    trials = [{"features": ["今天價格"]}, {"features": ["今天價格", "近 5 日平均"]}]
    _save(tmp_path, trials=trials, chosen=2)
    assert "提醒" not in capsys.readouterr().out


def test_model_without_scaling_gets_mean_0_and_std_1(tmp_path) -> None:
    data = json.loads(_save(tmp_path, mu=None, sigma=None).read_text(encoding="utf-8"))
    assert [(f["mean"], f["std"]) for f in data["model"]["features"]] == [(0, 1), (0, 1)]


def test_saved_submission_says_which_day_the_prediction_is_from(tmp_path, capsys) -> None:
    _save(tmp_path)
    assert "下一個交易日的預測，是用 2026-12-31 當今天算的。隔天才交，請從第 5 節重跑。" in capsys.readouterr().out
    _save(tmp_path, next_day=None)
    assert "當今天算的" not in capsys.readouterr().out


def test_missing_answers_are_named_and_no_file_is_written(tmp_path, capsys) -> None:
    predictions = {q: v for q, v in ALL.items() if q not in ("Q05", "Q12")} | {"Q03": float("nan")}
    assert _save(tmp_path, predictions=predictions) is None
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "第 5 題、第 12 題沒有答案" in out
    assert "第 3 題的答案不是數字" in out


def test_bad_optional_numbers_only_warn(tmp_path, capsys) -> None:
    path = _save(tmp_path, next_day=("2026-12-31", float("nan")), note="")
    assert path is not None
    out = capsys.readouterr().out
    assert "下一個交易日的預測內容不對" in out
    assert "沒有寫判斷" in out


def _record(day, code="LA1", price=30.0, volume=12345.0):
    return {"交易日期": day, "作物代號": code, "市場名稱": "台北二", "平均價": price, "交易量": volume}


class _Response:
    def __init__(self, records):
        self.body = json.dumps(records).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.body


def test_latest_days_skips_closed_days_and_puts_today_last(monkeypatch) -> None:
    # 農業部新的在前，休市那天是代號 rest。
    records = [_record(f"116.01.{d:02d}", price=float(d)) for d in range(31, 18, -1)]
    records[3] = _record("116.01.28", code="rest", price=0.0, volume=0.0)
    monkeypatch.setattr(cabbage.urllib.request, "urlopen", lambda *a, **k: _Response(records))
    monkeypatch.setattr(cabbage, "read_rows", _rows_until("2026-12-31"))
    today, history = cabbage.latest_days()
    assert today == "2027-01-31" == history["日期"][-1].isoformat()
    assert [history[name][-1] for name in ("月份", "價格", "交易量")] == [1, 31.0, 12.35]
    assert history["價格"][-10:].tolist() == [21, 22, 23, 24, 25, 26, 27, 29, 30, 31]


def _rows_until(last):
    real = cabbage.read_rows
    return lambda *path: [row for row in real(*path) if row[0] <= last]


def test_latest_prices_replace_the_same_days_and_leave_no_gap(monkeypatch) -> None:
    asked = []

    def fetch(start, end):
        asked.append(start)
        return [(f"2026-12-{d}", 12, 99.0, 1.0) for d in range(18, 31)]

    monkeypatch.setattr(cabbage, "read_rows", _rows_until("2026-06-30"))
    monkeypatch.setattr(cabbage, "fetch_rows", fetch)
    _, history = cabbage.latest_days()
    assert asked == [date(2026, 6, 30)]  # 從菜價表的最後一天開始抓
    days = history["日期"].tolist()
    assert days == sorted(set(days))
    monkeypatch.setattr(cabbage, "read_rows", _rows_until("2026-12-31"))
    _, history = cabbage.latest_days()
    days = history["日期"].tolist()
    assert days == sorted(set(days))
    assert history["價格"][days.index(date(2026, 12, 30))] == 99.0


def _refuse(*_, **__):
    raise urllib.error.URLError("no network")


def test_latest_days_reads_the_csv_when_the_site_is_unreachable(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cabbage.urllib.request, "urlopen", _refuse)
    today, history = cabbage.latest_days()
    rows = cabbage.read_rows()
    assert today == rows[-1][0]
    assert history["價格"][-10:].tolist() == [row[2] for row in rows[-10:]]
    assert history["日期"][0] == date(2021, 1, 1)
    assert "連不上農業部" in capsys.readouterr().out


@pytest.mark.parametrize("day,expected", [(date(2026, 12, 31), "115.12.31"), (date(2022, 6, 1), "111.06.01")])
def test_requests_use_roc_dates(monkeypatch, day, expected) -> None:
    seen = []
    monkeypatch.setattr(cabbage.urllib.request, "urlopen", lambda url, **k: (seen.append(url), _Response([]))[1])
    cabbage.fetch_rows(day, day)
    assert f"StartDate={expected}&EndDate={expected}" in seen[0]


@pytest.mark.parametrize("broken,message", [
    ({"feature_names": ["今天價格"]}, "欄位名稱有 1 個，權重有 2 個"),
    ({"mu": np.array([26.0])}, "縮放用的平均和標準差"),
    ({"b": None}, "沒有模型的權重"),
    ({"trials": [{"features": ["今天價格"]}, "壞掉的一筆"]}, "寫好了"),
    ({"next_day": 34.1}, "下一個交易日的預測內容不對"),
])
def test_broken_optional_parts_do_not_block_the_submission(tmp_path, capsys, broken, message) -> None:
    path = _save(tmp_path, **broken)
    assert path is not None
    assert cabbage.check_file(path, "cabbage-01")[0] == []
    assert message in capsys.readouterr().out


def test_last_notebook_cell_writes_the_file_from_the_names_in_the_hints(tmp_path, monkeypatch, capsys) -> None:
    notebook = json.loads((cabbage.HERE / "高麗菜猜價_進階.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    names = dict(predictions=ALL, today="2026-12-31", next_prediction=34.1, chosen_names=["今天價格"], w=[8.9], b=26.0,
                 mu=None, sigma=None, chosen=1, note="一句判斷",
                 trials=[{"features": ["今天價格"], "epochs": None, "error": 4.99}])
    for name in names:
        assert name in "".join(code[:-1])
    real = cabbage.save_submission
    monkeypatch.setitem(__import__("sys").modules, "cabbage", cabbage)
    monkeypatch.setattr(cabbage, "save_submission", lambda **values: real(**values, folder=tmp_path))
    exec(code[-1], names)
    assert cabbage.check_file(tmp_path / cabbage.SUBMISSION_NAME, "cabbage-01") == ([], [])
    assert json.loads((tmp_path / cabbage.SUBMISSION_NAME).read_text(encoding="utf-8"))["chosen"] == 1
    assert "提醒" not in capsys.readouterr().out


def test_feature_names_can_be_a_numpy_array(tmp_path) -> None:
    names = np.array(["今天價格", "近 5 日平均"])
    path = _save(tmp_path, feature_names=names, trials=[{"features": names, "epochs": None, "error": 4.89}])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [f["name"] for f in data["model"]["features"]] == ["今天價格", "近 5 日平均"]
    assert data["trials"][0]["features"] == ["今天價格", "近 5 日平均"]
    assert cabbage.check_file(path, "cabbage-01") == ([], [])
