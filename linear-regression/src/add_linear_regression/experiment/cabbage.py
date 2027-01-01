"""高麗菜猜價的小工具：讀考題、拿最近 10 個交易日、檢查和產生交件檔。

已經寫好，不用改。進階班的委託本會用到這三個：

    from cabbage import load_quiz, latest_days, save_submission

一段 days 是連續 10 個交易日，形狀 10×3，最後一列是今天。
三欄依序是月份、平均批發價（元/公斤）、交易量（噸）。

價格與交易量來自農業部「農產品交易行情」（https://data.gov.tw/dataset/8066），
採用政府資料開放授權條款第 1 版（https://data.gov.tw/license）。
"""
import csv
import http.client
import json
import math
import ssl
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRICE_CSV = HERE / "data" / "taipei2_cabbage.csv"
QUIZ_JSON = HERE / "data" / "cabbage_quiz.json"
SUBMISSION_NAME = "交件檔.json"

COLUMNS = ("日期", "月份", "平均批發價（元/公斤）", "交易量（噸）")
WINDOW = 10
VERSION = 1
QUESTIONS = tuple(f"Q{i:02d}" for i in range(1, 21))

API = "https://data.moa.gov.tw/Service/OpenData/FromM/FarmTransData.aspx"
CROP_NAME, CROP_CODE, MARKET = "甘藍-初秋", "LA1", "台北二"


# ---- 讀資料 ----

def load_quiz(path=QUIZ_JSON):
    """回傳 (考題編號, {"Q01": days, …})。每題的 days 形狀是 10×3。"""
    quiz = json.loads(Path(path).read_text(encoding="utf-8"))
    return quiz["quiz_id"], {q: np.array(days, dtype=float) for q, days in quiz["questions"].items()}


def latest_days():
    """回傳 (今天的日期, days)。從農業部取得最近 10 個交易日，連不上時改讀 data/ 裡的 CSV。"""
    try:
        end = date.today()
        # 過年會連休好幾天，多抓一些才湊得到 10 個交易日。
        rows = fetch_rows(end - timedelta(days=45), end)
        if len(rows) < WINDOW:
            raise ValueError("資料不到 10 個交易日")
        print(f"從農業部取得最近 {WINDOW} 個交易日，今天是 {rows[-1][0]}。")
    except (OSError, ValueError, KeyError, http.client.HTTPException) as problem:
        rows = read_rows()
        print(f"連不上農業部（{problem}），改讀 {PRICE_CSV.name}，今天是 {rows[-1][0]}。")
        print("想用更新的資料，請老師給你新的 CSV，換掉 data/ 裡的檔案，再跑一次。")
    return rows[-1][0], np.array([row[1:] for row in rows[-WINDOW:]], dtype=float)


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
    elif not (isinstance(next_day, dict) and _is_date(next_day.get("based_on")) and _is_number(next_day.get("prediction"))):
        warnings.append("下一個交易日的預測內容不對，這次不參加揭曉")
    if not isinstance(data.get("model"), dict):
        warnings.append("沒有模型的權重")
    note = data.get("note")
    if not isinstance(note, str) or not note.strip():
        warnings.append("沒有寫判斷")
    return errors, warnings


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
