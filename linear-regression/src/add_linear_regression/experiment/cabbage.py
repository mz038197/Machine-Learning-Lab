"""高麗菜猜價的小工具：給練習資料、考題和最近的菜價，檢查欄位，檢查和產生交件檔。

已經寫好，不用改。進階班的委託本會用到這五個：

    from cabbage import load_practice, check_features, load_quiz, latest_days, save_submission

一份 history 是到某一個「今天」為止的全部菜價，舊的在前，最後一筆是今天。用名稱取資料：

    history["日期"]     每一天的日期，可以用 .year、.month、.weekday()（星期一是 0）、.isoformat()
    history["月份"]     1 到 12
    history["價格"]     平均批發價（元/公斤）
    history["交易量"]   噸

練習資料、考題和下一個交易日拿到的 history 格式都一樣，所以欄位只要寫一次。
每一份都是獨立的，裡面沒有今天以後的菜價。

價格與交易量來自農業部「農產品交易行情」（https://data.gov.tw/dataset/8066），
採用政府資料開放授權條款第 1 版（https://data.gov.tw/license）。
"""
import contextlib
import csv
import functools
import http.client
import io
import json
import math
import ssl
import urllib.parse
import urllib.request
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRICE_CSV = HERE / "data" / "taipei2_cabbage.csv"
PAST_CSV = HERE / "data" / "taipei2_cabbage_past.csv"  # 2021 到 2023 年，只用來往前翻，不拿來訓練
QUIZ_JSON = HERE / "data" / "cabbage_quiz.json"
SUBMISSION_NAME = "交件檔.json"
STALE_HINT = "下一個交易日的預測，是用 "

COLUMNS = ("日期", "月份", "平均批發價（元/公斤）", "交易量（噸）")
WINDOW = 10
VERSION = 1
QUESTIONS = tuple(f"Q{i:02d}" for i in range(1, 21))

API = "https://data.moa.gov.tw/Service/OpenData/FromM/FarmTransData.aspx"
CROP_NAME, CROP_CODE, MARKET = "甘藍-初秋", "LA1", "台北二"


# ---- 讀資料 ----

def load_practice():
    """回傳 (histories, y)：練習用的每一個今天，和它的下一個交易日的價格。舊的在前。

    今天和答案都在 2024 年起的菜價表裡。history 往前可以翻到舊菜價。
    """
    past, rows = read_rows(PAST_CSV), read_rows()
    columns = _columns(past + rows)
    histories = [_until(columns, len(past) + i) for i in range(WINDOW, len(rows))]
    return histories, np.array([row[2] for row in rows[WINDOW:]], dtype=float)


def load_quiz(path=QUIZ_JSON):
    """回傳 (考題編號, {"Q01": history, …})。題目檔只寫每題的今天是哪一天。"""
    quiz = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = read_rows(PAST_CSV) + read_rows()
    columns, days = _columns(rows), [row[0] for row in rows]
    return quiz["quiz_id"], {q: _until(columns, days.index(today) + 1) for q, today in quiz["questions"].items()}


def latest_days():
    """回傳 (今天的日期, history)。從農業部取得最近的菜價，接在 data/ 的菜價後面。連不上時只用 data/ 裡的。"""
    rows = read_rows()
    try:
        end = date.today()
        # 過年會連休好幾天，多抓一些才湊得到 10 個交易日。菜價表很久沒更新時，從它的最後一天開始抓，中間才不會缺。
        start = min(end - timedelta(days=45), date.fromisoformat(rows[-1][0]))
        latest = fetch_rows(start, end)
        if len(latest) < WINDOW:
            raise ValueError("資料不到 10 個交易日")
        rows = sorted({row[0]: row for row in rows + latest}.values())
        print(f"從農業部取得最近 {WINDOW} 個交易日，今天是 {rows[-1][0]}。")
    except (OSError, ValueError, KeyError, http.client.HTTPException) as problem:
        print(f"連不上農業部（{problem}），改讀 {PRICE_CSV.name}，今天是 {rows[-1][0]}。")
        print("想用更新的資料，請老師給你新的 CSV，換掉 data/ 裡的檔案，再跑一次。")
    rows = read_rows(PAST_CSV) + rows
    return rows[-1][0], _until(_columns(rows), len(rows))


def _columns(rows):
    days, months, prices, volumes = zip(*rows)
    return {
        "日期": np.array([date.fromisoformat(day) for day in days], dtype=object),
        "月份": np.array(months),
        "價格": np.array(prices, dtype=float),
        "交易量": np.array(volumes, dtype=float),
    }


def _until(columns, end):
    """前 end 天的一份 history。一定要複製：切片會連著原本的資料，看得到今天以後的菜價。"""
    return {name: values[:end].copy() for name, values in columns.items()}


def read_rows(path=PRICE_CSV):
    """讀 CSV，回傳 [(日期, 月份, 價格, 交易量), …]，舊的在前。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [
            (r[COLUMNS[0]], int(r[COLUMNS[1]]), float(r[COLUMNS[2]]), float(r[COLUMNS[3]]))
            for r in csv.DictReader(f)
        ]


def fetch_rows(start, end):
    """從農業部取得 start 到 end 的交易日，格式和 read_rows 相同。休市的日子不算。"""
    query = urllib.parse.urlencode(
        {"StartDate": _roc(start), "EndDate": _roc(end), "Crop": CROP_NAME, "Market": MARKET}
    )
    context = ssl.create_default_context()
    # 農業部的憑證少一個欄位，Python 3.13 起的嚴格檢查會擋下來。只關這一項，憑證照樣要驗證。
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    with urllib.request.urlopen(f"{API}?{query}", timeout=20, context=context) as response:
        records = json.loads(response.read().decode("utf-8"))
    rows = []
    for r in records:
        if r["作物代號"] != CROP_CODE or r["市場名稱"] != MARKET:
            continue
        year, month, day = (int(n) for n in r["交易日期"].split("."))
        rows.append((f"{year + 1911}-{month:02d}-{day:02d}", month, r["平均價"], round(r["交易量"] / 1000, 2)))
    return sorted(rows)


def _roc(day):
    return f"{day.year - 1911}.{day.month:02d}.{day.day:02d}"


# ---- 三邊檢查 ----

def check_features(make_features, feature_names):
    """用 make_features 把練習資料、考題和下一個交易日都算一次，印出哪一邊、哪幾天算不出來。"""
    names = [str(name) for name in feature_names]
    with contextlib.redirect_stdout(io.StringIO()):  # 這裡只看算不算得出來，不用印今天是哪一天
        sides = [
            _Side("練習資料", "天", [(_day(h), h) for h in load_practice()[0]]),
            _Side("考題", "題", [(f"{_names([q])}（{_day(h)}）", h) for q, h in load_quiz()[1].items()]),
            _Side("下一個交易日", None, [(_day(h), h) for h in [latest_days()[1]]]),
        ]
        for side in sides:
            side.run(make_features)
    good = [(h, values) for side in sides for h, values in side.good]
    problems = []
    counts = [len(values) for _, values in good if len(values) != len(names)]
    if counts:
        problems.append(f"算出 {counts[0]} 個欄位，feature_names 有 {len(names)} 個名稱，要一樣多。")
    if any(not values or (math.isfinite(values[0]) and not math.isclose(values[0], h["價格"][-1])) for h, values in good):
        problems.append("第一個欄位要是今天價格。")
    for side in sides:
        problems += side.problems(names)
    if not problems:
        print("三邊都算得出來：練習資料、20 題考題、下一個交易日。可以往下訓練。")
        return
    print("還不能用，先修好這些地方：")
    for message in problems:
        print(" -", message)


class _Side:
    """三邊的其中一邊。days 是 [(哪一天或哪一題, history), …]，unit 是 None 時只有一天。"""

    def __init__(self, name, unit, days):
        self.name, self.unit, self.days = name, unit, days
        self.good = []     # [(history, 欄位的數字), …]
        self.errors = []   # [(哪一天, 原因), …]
        self.missing = {}  # 第幾個欄位 → 算不出來的日子
        self.short = {}    # 第幾個欄位 → 翻到資料開頭的日子。整段出錯時不知道是哪一個欄位，寫 None

    def run(self, make_features):
        look_back = True
        # 從歷史最短的開始。練習資料有八百多天，遇到夠長的那一天，後面更長的就不用再查。
        for label, history in sorted(self.days, key=lambda day: len(day[1]["價格"])):
            values, error = _try(make_features, history)
            short = _too_short(make_features, history, values) if look_back else []
            look_back = bool(short) or self.unit != "天"
            for i in short:
                self.short.setdefault(i, []).append(label)
            if values is None:
                if not short:
                    self.errors.append((label, error))
                continue
            self.good.append((history, values))
            for i, value in enumerate(values):
                if not math.isfinite(value) and i not in short:
                    self.missing.setdefault(i, []).append(label)

    def problems(self, names):
        def column(i):
            return f"「{names[i]}」" if i < len(names) else f"第 {i + 1} 個欄位"

        order = [label for label, _ in self.days]
        found = []
        if self.errors:
            label, error = min(self.errors, key=lambda item: order.index(item[0]))
            where = f"在今天（{label}）算到一半出錯"
            if self.unit:
                space = "" if label.startswith("第") else " "
                where = f"有 {len(self.errors)} {self.unit}算到一半出錯，第一{self.unit}是{space}{label}"
            found.append(f"{where}。錯誤是：{type(error).__name__}: {error}。")
        for i, labels in sorted(self.missing.items()):
            if self.unit is None:
                found.append(f"{column(i)}在今天（{labels[0]}）算不出來。這一天可能還沒有資料。")
                continue
            labels = sorted(labels, key=order.index)
            listed = "、".join(labels[:5]) + (f"……共 {len(labels)} {self.unit}" if len(labels) > 5 else "")
            found.append(f"{column(i)}有 {len(labels)} {self.unit}算不出來：{listed}。這幾天可能沒有資料。")
        for i, labels in self.short.items():
            count = f"有 {len(labels)} {self.unit}" if self.unit else ""
            found.append(f"{'' if i is None else column(i)}歷史不夠長，{count}翻到資料的開頭了。請少翻幾天。")
        return [f"{self.name}：{message}" for message in found]


def _day(history):
    return history["日期"][-1].isoformat()


def _try(make_features, history):
    """算一天的欄位，回傳 (數字, None) 或 (None, 錯誤)。缺的寫成 nan。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = make_features(_until(history, None))
            return [_feature(i, value) for i, value in enumerate(result, start=1)], None
    except Exception as error:  # 學生的程式什麼錯都可能有，全部換成一句話告訴他
        return None, error


def _feature(i, value):
    value = math.nan if value is None else _number(value)
    if not isinstance(value, (int, float)):
        raise ValueError(f"第 {i} 個欄位不是一個數字")
    return float(value)


def _too_short(make_features, history, values):
    """哪幾個欄位要翻到資料的開頭以前。不知道是哪一個時回傳 [None]，沒有就回傳 []。

    price[-600:] 在只有 500 天時不會出錯，只會悄悄少算，所以要看程式有沒有去拿開頭以前的資料。
    「到今天為止的平均」這種有多少用多少的欄位，不會去拿，所以不算。
    """
    asked = []
    _try(make_features, {name: _Watched.watch(values, asked) for name, values in history.items()})
    if not asked:  # list(price)[-600:] 這種先換成別的東西再拿的，上面看不到
        return _changed_by_more_days(make_features, history, values)
    if values is None:
        return [None]
    if len(values) == 2:  # 第一個是今天價格，只剩一個可能
        return [1]
    # 有好幾個欄位時，在開頭以前接上假的菜價再算。接了會變、接更多就不再變的，就是翻太多天的那一個。
    found = set()
    for sign in (1, -1):  # 假的菜價很高和很低各試一次，最高價和最低價才都查得到
        padded, more = (_try(make_features, _with_fake_past(history, days, sign))[0] for days in (4000, 4500))
        if padded and more and len(padded) == len(more):
            found |= {i for i, (now, a, b) in enumerate(zip(values, padded, more)) if _same(a, b) and not _same(now, a)}
    return sorted(found) or [None]


def _changed_by_more_days(make_features, history, values):
    """在開頭以前接上同一段歷史的重複。回傳接了答案會變、而且和更早的日子無關的欄位。

    用全部歷史的欄位，例如平均、最高價、比過去幾成的日子貴，接上重複的日子不會變，或是跟著更早的日子變。
    """
    times = math.ceil(4000 / len(history["價格"]))
    longer, high, low = (_try(make_features, _with_repeats(history, times, far))[0] for far in ((), (3, 3), (0.1, 0.1)))
    if longer is None or high is None or low is None or not len(longer) == len(high) == len(low):
        return []
    if values is None:
        return [None]
    return [
        i for i, (now, a, b, c) in enumerate(zip(values, longer, high, low))
        if a == b == c and not _same(now, a)
    ]


def _with_repeats(history, times, far):
    """前面接 times 份一樣的歷史，再往前接價格和交易量乘上 far 的幾份。"""
    days = history["日期"]
    shift = timedelta(days=364 * ((days[-1] - days[0]).days // 364 + 1))  # 一年差不多 364 天，星期幾也不變
    scales = [*far, *[1] * times, 1]
    copies = range(len(scales) - 1, -1, -1)
    return {
        "日期": np.concatenate([days - shift * i for i in copies]),
        "月份": np.tile(history["月份"], len(scales)),
        **{name: np.concatenate([history[name] * scale for scale in scales]) for name in ("價格", "交易量")},
    }


class _Watched(np.ndarray):
    """和一般的陣列一樣用，另外記下有沒有人要拿資料開頭以前的日子。"""

    @classmethod
    def watch(cls, values, asked):
        watched = values.copy().view(cls)
        watched.asked, watched.days, watched.first = asked, len(values), values[0]
        return watched

    def __array_finalize__(self, source):
        for name in ("asked", "days", "first"):
            setattr(self, name, getattr(source, name, None))

    def __getitem__(self, key):
        ends = (key.start, key.stop) if isinstance(key, slice) else (key,)
        if self.asked is not None and any(isinstance(end, (int, np.integer)) and end < -self.days for end in ends):
            self.asked.append(key)
        return super().__getitem__(key)

    def _compare(self, other, compare):
        # 用日期找，例如 history["日期"] >= 三年前的今天
        if self.asked is not None and isinstance(other, date) and isinstance(self.first, date) and other < self.first:
            self.asked.append(other)
        return compare(other)

    def __lt__(self, other): return self._compare(other, super().__lt__)
    def __le__(self, other): return self._compare(other, super().__le__)
    def __gt__(self, other): return self._compare(other, super().__gt__)
    def __ge__(self, other): return self._compare(other, super().__ge__)
    def __eq__(self, other): return self._compare(other, super().__eq__)


def _with_fake_past(history, count, sign):
    fake = _fake_past(history["日期"][0], count, sign)
    return {name: np.concatenate([fake[name], values]) for name, values in history.items()}


@functools.lru_cache(maxsize=4)  # 每一天都接同一段，不用重做
def _fake_past(first, count, sign):
    days = [first - timedelta(days=i) for i in range(count, 0, -1)]
    numbers = sign * (300 + np.arange(count, 0, -1) / 10)  # 越早越極端，而且每天都不同
    return {"日期": np.array(days, dtype=object), "月份": np.array([day.month for day in days]), "價格": numbers, "交易量": numbers}


def _same(a, b):
    return math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-6)


# ---- 交件檔 ----

def save_submission(*, predictions, next_day=None, feature_names=None, w=None, b=None,
                    mu=None, sigma=None, trials=None, chosen=None, note="", folder=HERE):
    """檢查過再寫出 交件檔.json。不能評分時不寫檔，印出每一個要修的地方，回傳 None。

    chosen 是交 trials 的第幾組，從 1 開始，可以不給。那一組的欄位和 feature_names 不同時提醒，不擋。
    """
    quiz_id, _ = load_quiz()
    data = {
        "version": VERSION,
        "quiz_id": quiz_id,
        "predictions": {q: _number(v) for q, v in dict(predictions).items()},
    }
    if next_day is not None:
        based_on, prediction = next_day if isinstance(next_day, (tuple, list)) and len(next_day) == 2 else (None, None)
        data["next_day"] = {"based_on": str(based_on), "prediction": _optional(prediction)}
    problem = None
    if w is not None and b is not None:
        data["model"], problem = _model(feature_names, w, b, mu, sigma)
    if trials:
        data["trials"] = [
            {"features": [str(n) for n in t.get("features", [])], "epochs": _optional(t.get("epochs")), "error": _optional(t.get("error"))}
            for t in trials if isinstance(t, dict)
        ]
    if chosen is not None:
        data["chosen"] = _optional(chosen)
    data["note"] = note

    errors, warnings = check_submission(data, quiz_id)
    if problem:
        warnings.append(problem)
    if chosen is not None:
        warnings += _chosen_problems(data.get("trials", []), data["chosen"], feature_names)
    path = Path(folder) / SUBMISSION_NAME
    if errors:
        print("還不能交，先修好這些地方：")
        for message in errors:
            print(" -", message)
        if path.exists():
            print(f"資料夾裡的 {SUBMISSION_NAME} 是之前產生的，這次沒有更新。")
        return None
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"寫好了：{path}")
    if _next_day_works(data.get("next_day")):
        print(f"{STALE_HINT}{data['next_day']['based_on']} 當今天算的。隔天才交，請從第 5 節重跑。")
    for message in warnings:
        print(" - 提醒：", message, sep="")
    return path


def check_file(path, quiz_id):
    """檢查一個交件檔，回傳 (不能評分的原因, 提醒)。沒有原因就可以評分。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=_not_json)
    except ValueError:
        return ["檔案不是 JSON，或是內容壞掉了"], []
    return check_submission(data, quiz_id)


def check_submission(data, quiz_id):
    """規則寫在 repo 的 docs/交件檔格式.md，島的後端也照同一套。"""
    data = data if isinstance(data, dict) else {}
    errors, warnings = [], []
    if not _is_number(data.get("version")) or data["version"] != VERSION:
        errors.append(f"格式版本不對，應該是 {VERSION}")
    if data.get("quiz_id") != quiz_id:
        errors.append(f"考題編號不對，應該是 {quiz_id}")
    predictions = data.get("predictions")
    predictions = predictions if isinstance(predictions, dict) else {}
    missing = [q for q in QUESTIONS if q not in predictions]
    if missing:
        errors.append(f"{_names(missing)}沒有答案")
    broken = [q for q in QUESTIONS if q in predictions and not _is_number(predictions[q])]
    if broken:
        errors.append(f"{_names(broken)}的答案不是數字")

    next_day = data.get("next_day")
    if next_day is None:
        warnings.append("沒有下一個交易日的預測，這次不參加揭曉")
    elif not _next_day_works(next_day):
        warnings.append("下一個交易日的預測內容不對，這次不參加揭曉")
    if not isinstance(data.get("model"), dict):
        warnings.append("沒有模型的權重")
    note = data.get("note")
    if not isinstance(note, str) or not note.strip():
        warnings.append("沒有寫判斷")
    return errors, warnings


def _next_day_works(next_day):
    return isinstance(next_day, dict) and _is_date(next_day.get("based_on")) and _is_number(next_day.get("prediction"))


def _model(names, w, b, mu, sigma):
    """回傳 (模型, 問題)。權重只留作紀錄，個數對不上時不附上，不擋交件。"""
    weights = np.ravel(w)
    names = [] if names is None else list(names)
    means = np.zeros(len(weights)) if mu is None else np.ravel(mu)
    stds = np.ones(len(weights)) if sigma is None else np.ravel(sigma)
    if len(names) != len(weights):
        return None, f"欄位名稱有 {len(names)} 個，權重有 {len(weights)} 個，要一樣多才能附上權重"
    if not len(means) == len(stds) == len(weights):
        return None, "縮放用的平均和標準差，要跟權重一樣多才能附上權重"
    features = [
        {"name": str(n), "weight": _optional(k), "mean": _optional(m), "std": _optional(s)}
        for n, k, m, s in zip(names, weights, means, stds)
    ]
    return {"features": features, "bias": _optional(b)}, None


def _chosen_problems(trials, chosen, names):
    """交的是第幾組，要和模型用的欄位對得上。"""
    if not isinstance(chosen, int) or not 1 <= chosen <= len(trials):
        return [f"chosen 要寫交 trials 的第幾組，從 1 開始算，現在 trials 有 {len(trials)} 組"]
    tried, used = trials[chosen - 1]["features"], [str(n) for n in ([] if names is None else names)]
    if tried != used:
        return [f"第 {chosen} 組用的欄位是 {'、'.join(tried)}，交的模型用的是 {'、'.join(used)}，兩邊不一樣"]
    return []


def _number(value):
    """numpy 的數字換成一般數字，才能寫進 JSON。不是單一數字就原樣留下，讓檢查指出來。"""
    if isinstance(value, (np.ndarray, np.generic)) and np.size(value) == 1:
        return np.ravel(value)[0].item()
    return value


def _optional(value):
    """選填的數字。壞掉的（例如 nan）寫成 null，不擋交件。"""
    value = _number(value)
    return value if _is_number(value) else None


def _is_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_date(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _names(questions):
    return "、".join(f"第 {int(q[1:])} 題" for q in questions)


def _not_json(constant):
    raise ValueError(constant)
