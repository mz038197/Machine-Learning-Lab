"""共同實驗和入門班委託本的畫面、計算。已經寫好，不用改。

《線性回歸.ipynb》的共同實驗：

    from market import 來客數和獲利, 拉線挑戰, 誤差抵消, 學習率實驗, 加上收入

《高麗菜猜價_入門.ipynb》：

    from market import 高麗菜猜價
"""
import asyncio
import contextlib
import html
import io
import itertools
from datetime import date
from pathlib import Path

import ipywidgets as W
import numpy as np

from cabbage import STALE_HINT, SUBMISSION_NAME, WINDOW, latest_days, load_practice, load_quiz, read_rows, save_submission

HERE = Path(__file__).resolve().parent
ME, AI = "#1565c0", "#e65100"


# ---- 共用 ----

def _train(X, y, rounds, alpha=0.1):
    """梯度下降，從 0 開始。每訓練一次交出一組 (w, b)。X 要先縮放。"""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(rounds):
        errors = X @ w + b - y
        w, b = w - alpha * X.T @ errors / len(y), b - alpha * np.mean(errors)
        yield w, b


def _gap(predictions, answers):
    """平均差。"""
    return float(np.mean(np.abs(predictions - answers)))


def _card(html):
    """白底的一塊，VS Code 用深色主題也看得清楚。"""
    return f'<div style="background:#fff;color:#333;padding:4px 10px;border-radius:6px;line-height:1.6">{html}</div>'


def _rows(head, rows):
    """表格。每一列是一串字，最後一欄用粗體。"""
    cell = "padding:2px 12px;text-align:left;border-bottom:1px solid #e6e6e6"
    top = "".join(f'<th style="{cell}">{t}</th>' for t in head)
    body = "".join(
        "<tr>" + "".join(f'<td style="{cell}">{t}</td>' for t in row[:-1]) + f'<td style="{cell}"><b>{row[-1]}</b></td></tr>'
        for row in rows
    )
    return f'<table style="border-collapse:collapse;color:#333;background:#fff"><tr>{top}</tr>{body}</table>'


def _show(widget, visible):
    widget.layout.display = "" if visible else "none"


def _guess(question, answers, then, memory=None):
    """先猜：按一個答案，才出現後面的 then。memory 記得猜過什麼，同一格再跑一次就不用重猜。"""
    memory = {} if memory is None else memory
    buttons = [W.Button(description=text) for text in answers]

    def draw():
        for b in buttons:
            b.button_style = "info" if b.description == memory.get("guess") else ""
        _show(then, "guess" in memory)

    def chosen(button):
        memory["guess"] = button.description
        draw()

    for b in buttons:
        b.on_click(chosen)
    draw()
    return W.VBox([W.HTML(f"<b>先猜：{question}</b>"), W.HBox(buttons), then])


def _finding(value=""):
    return W.Text(value=value, placeholder="我發現……", layout=W.Layout(width="520px"))


def _ask_ai(question):
    return W.HTML(f"<small>想知道更多，可以問 AI：「{question}」</small>")


class _Plot:
    """一張圖：座標軸先畫好，再把點和線放進 svg()。超出範圍的線會切掉。"""

    LEFT, TOP, RIGHT, BOTTOM = 48, 14, 14, 46
    _ids = itertools.count()

    def __init__(self, x, y, xticks, yticks, xlabel, ylabel, width=640, height=380):
        self.x, self.y, self.width, self.height = x, y, width, height
        self.right, self.bottom = width - self.RIGHT, height - self.BOTTOM
        self.clip = f"market-plot-{next(self._ids)}"  # 同一本的圖在同一頁，名字不能重複
        parts = [f'<rect width="{width}" height="{height}" rx="8" fill="#fff"/>']
        for value in yticks:
            color = "#999" if value == 0 else "#e6e6e6"
            parts.append(f'<path d="M{self.LEFT} {self.py(value):.1f}H{self.right}" stroke="{color}"/>')
            parts.append(f'<text x="{self.LEFT - 8}" y="{self.py(value) + 4:.1f}" text-anchor="end">{value}</text>')
        for value, text in xticks:
            parts.append(f'<text x="{self.px(value):.1f}" y="{self.bottom + 18}" text-anchor="middle">{text}</text>')
        parts.append(f'<text x="{(self.LEFT + self.right) / 2}" y="{height - 8}" text-anchor="middle">{xlabel}</text>')
        parts.append(f'<text x="{self.LEFT + 6}" y="{self.TOP + 12}">{ylabel}</text>')
        self.axes = "".join(parts)

    def px(self, x):
        return self.LEFT + (x - self.x[0]) / (self.x[1] - self.x[0]) * (self.width - self.RIGHT - self.LEFT)

    def py(self, y):
        return self.bottom - (y - self.y[0]) / (self.y[1] - self.y[0]) * (self.bottom - self.TOP)

    def dots(self, xs, ys):
        return "".join(f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="4" fill="#78909c" fill-opacity=".6"/>'
                       for x, y in zip(xs, ys))

    def line(self, w, b, color, width=4, dash=""):
        (x0, x1) = self.x
        return (f'<line x1="{self.px(x0):.1f}" y1="{self.py(w * x0 + b):.1f}" x2="{self.px(x1):.1f}" y2="{self.py(w * x1 + b):.1f}" '
                f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" clip-path="url(#{self.clip})"/>')

    def curve(self, xs, ys, color, width=3):
        points = " ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in zip(xs, ys))
        return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" clip-path="url(#{self.clip})"/>'

    def svg(self, *parts):
        return (f'<svg viewBox="0 0 {self.width} {self.height}" style="width:100%;max-width:{self.width}px;display:block" '
                f'font-size="13" fill="#444" font-family="sans-serif">'
                f'<clipPath id="{self.clip}"><rect x="{self.LEFT}" y="{self.TOP}" width="{self.right - self.LEFT}" '
                f'height="{self.bottom - self.TOP}"/></clipPath>{self.axes}{"".join(parts)}</svg>')


# ---- 共同實驗 ----

def _load(name):
    return np.loadtxt(HERE / "data" / name, delimiter=",", skiprows=1, encoding="utf-8")


class _Stalls:
    """每個市場的來客數（萬人）和攤位獲利（萬元），加上畫好點的圖。"""

    def __init__(self, **size):
        self.visitors, self.profit = _load("ex1data1.csv").T
        self.mean, self.std = self.visitors.mean(), self.visitors.std()
        self.plot = _Plot((0, 24), (-5, 27), [(x, x) for x in range(0, 25, 4)], range(-5, 26, 5), "來客數（萬人）", "獲利（萬元）", **size)
        self.dots = self.plot.dots(self.visitors, self.profit)

    def chart(self, *lines):
        """lines 是 ((w, b), 顏色)。"""
        return self.plot.svg(self.dots, *(self.plot.line(*line, color) for line, color in lines))

    def gap(self, line):
        return _gap(line[0] * self.visitors + line[1], self.profit)

    def squared(self, line):
        return float(np.mean((line[0] * self.visitors + line[1] - self.profit) ** 2))

    def train(self, rounds, alpha=0.1):
        """每訓練一次交出一條線，換算回沒有縮放的來客數。"""
        scaled = ((self.visitors - self.mean) / self.std).reshape(-1, 1)
        for w, b in _train(scaled, self.profit, rounds, alpha):
            yield w[0] / self.std, b - w[0] * self.mean / self.std


def 來客數和獲利():
    stalls = _Stalls()
    after = W.VBox([
        W.HTML(stalls.chart()),
        W.HTML(_card(f"一個點是一個市場的攤位，一共 {len(stalls.visitors)} 個。獲利在 0 以下是虧錢。跟你猜的一樣嗎？")),
        W.HTML("<b>說出發現</b>"), _finding(),
    ])
    return _guess("來客數變多，攤位的獲利會？", ("變多", "變少", "差不多"), after)


def 拉線挑戰():
    stalls = _Stalls()
    state = {"ai": None, "rounds": 0, "running": False}

    wide = W.Layout(width="420px")
    slope = W.FloatSlider(value=0, min=-1, max=2, step=0.05, description="斜率", layout=wide)
    height = W.FloatSlider(value=5, min=-10, max=10, step=0.5, description="截距", layout=wide)
    chart, score, result = W.HTML(), W.HTML(), W.HTML()
    button = W.Button(description="讓 AI 來", button_style="warning", disabled=True)
    after = W.VBox([W.HTML("<b>說出發現</b>"), _finding(), _ask_ai("AI 是怎麼一步一步找到這條線的？")])

    def draw():
        me, ai = (slope.value, height.value), state["ai"]
        chart.value = stalls.chart((me, ME), *([(ai, AI)] if ai else []))
        text = f'<b style="color:{ME}">你的平均差 {stalls.gap(me):.2f} 萬元</b>'
        if ai:
            text += f'　<b style="color:{AI}">AI 的平均差 {stalls.gap(ai):.2f} 萬元（訓練 {state["rounds"]} 次）</b>'
        else:
            text += "　越小越準"
        score.value = _card(text)
        done = ai is not None and not state["running"]
        result.value = verdict(stalls.gap(me), stalls.gap(ai)) if done else ""
        _show(after, done)

    def verdict(me, ai):
        # 滑桿最好的位置細算比 AI 小一點點，四捨五入到小數 2 位剛好一樣，所以沒有「你比較準」。
        behind = round(me, 2) - round(ai, 2)
        title = f"AI 比較準，差 {behind:.2f} 萬元。再拉拉看，能不能追到平手？" if behind > 0 else "平手！你和 AI 一樣準。"
        return f"<h3 style='margin:4px 0'>{title}</h3>" + _card(
            "怎麼算輸贏：平均差四捨五入到小數 2 位，小的贏，一樣就是平手。"
            "平手時就算還有差別，也不到 0.01 萬元，也就是不到 100 元，不算誰比較準。"
            "AI 訓練時縮小的是平方誤差，不是平均差，所以它的平均差不一定是最小的。下一節會說明。"
        )

    def moved(_):
        button.disabled = state["running"]
        draw()

    async def train():
        state["running"], button.disabled = True, True
        for rounds, line in enumerate(stalls.train(100), start=1):
            state["ai"], state["rounds"] = line, rounds
            draw()
            await asyncio.sleep(0.02)
        state["running"], button.disabled = False, False
        draw()

    def start(_):
        # 留住 task，不然可能跑到一半被回收
        state["task"] = asyncio.ensure_future(train())

    slope.observe(moved, "value")
    height.observe(moved, "value")
    button.on_click(start)
    draw()
    play = W.VBox([W.HTML("<b>拉兩個滑桿，讓藍線靠近這些點</b>"), slope, height, chart, score, button, result, after])
    return _guess("你拉的線，會比 AI 訓練出來的線準嗎？", ("我比較準", "一樣準", "AI 比較準"), play)


def 誤差抵消():
    answers = np.array([4, 6, 8])
    lines = {"甲": np.array([8, 6, 4]), "乙": np.array([5, 6, 7])}

    def row(name):
        errors = lines[name] - answers
        each = "、".join(f"{e:+d}" if e else "0" for e in errors)
        return (f"{name}線", each, f"{errors.sum()}", f"{np.mean(np.abs(errors)):.2f} 萬元", f"{np.mean(errors ** 2):.2f}")

    table = _rows(("", "三個攤位的誤差（萬元）", "直接相加", "平均差", "平方再平均"), map(row, lines))
    after = W.VBox([
        W.HTML(_card(
            f"{table}"
            "<b>直接相加：</b>猜太多的和猜太少的互相抵消，兩條線都是 0，看不出乙線比較準。<br>"
            "<b>平均差：</b>先拿掉正負號，再平均。單位還是萬元，給人看最清楚。畫面上比輸贏都用它。<br>"
            "<b>平方再平均：</b>也不會抵消，而且差越多，算得越重。AI 訓練時，就是一步一步把它變小。"
        )),
        W.HTML("<b>說出發現</b>"), _finding(), _ask_ai("訓練的時候，為什麼用平方誤差，不直接用平均差？"),
    ])
    return _guess("甲線猜三個攤位的獲利，誤差是 +4、0、-4 萬元，加起來是 0。甲線很準嗎？", ("很準", "不準"), after)


# 按鈕、學習率、走完以後的說明
STEPS = {
    "太小": (0.01, "走完 30 步，離最好的線還很遠。步伐太小，要走非常多步才會到。"),
    "適當": (0.3, "很快就靠近最好的線，後面幾乎不動了。這叫收斂。"),
    "來回跳": (1.95, "線在兩邊跳來跳去，30 步還停不下來。每一步都跨過頭，這叫震盪。"),
    "爆掉": (2.2, "每一步都跨過頭，而且越跨越遠。誤差越來越大，再走下去也不會變好。"),
}
STEP_ROUNDS = 30


def 學習率實驗():
    size = {"width": 420, "height": 300}  # 兩張圖並排，才能同時看
    stalls = _Stalls(**size)
    curve = _Plot((0, STEP_ROUNDS), (0, 150), [(x, x) for x in range(0, STEP_ROUNDS + 1, 5)], range(0, 151, 50),
                  "第幾步", "平方誤差（每個誤差平方，再平均）", **size)
    state = {}
    buttons = [W.Button(description=name) for name in STEPS]
    line_chart, curve_chart, score, result = W.HTML(), W.HTML(), W.HTML(), W.HTML()
    after = W.VBox([W.HTML("<b>說出發現</b>"), _finding(), _ask_ai("學習率要怎麼選？")])

    def draw(lines):
        line_chart.value = stalls.chart((lines[-1], AI))
        curve_chart.value = curve.svg(curve.curve(range(len(lines)), [stalls.squared(line) for line in lines], AI))

    async def walk(name):
        alpha, told = STEPS[name]
        for b in buttons:
            b.disabled, b.button_style = True, "info" if b.description == name else ""
        result.value = ""
        lines = [(0.0, 0.0)]
        for line in stalls.train(STEP_ROUNDS, alpha):
            lines.append(line)
            draw(lines)
            score.value = _card(f"<b>{name}</b>：學習率 {alpha}，第 {len(lines) - 1} 步，平均差 {stalls.gap(line):,.2f} 萬元")
            await asyncio.sleep(0.1)
        result.value = _card(told)
        for b in buttons:
            b.disabled = False
        _show(after, True)

    def start(button):
        # 留住 task，不然可能跑到一半被回收
        state["task"] = asyncio.ensure_future(walk(button.description))

    for b in buttons:
        b.on_click(start)
    draw([(0.0, 0.0)])
    _show(after, False)
    play = W.VBox([W.HTML(f"<b>四種步伐都按按看，每次從頭走 {STEP_ROUNDS} 步</b>"), W.HBox(buttons),
                   score, result,
                   W.HBox([line_chart, curve_chart], layout=W.Layout(flex_flow="row wrap")), after])
    return _guess("訓練時每一步跨得越大，學得越好嗎？", ("越大越好", "越小越好", "剛剛好最好"), play)


def 加上收入():
    table = _load("ex1data2.csv")
    X, profit = table[:, :2], table[:, 2]
    scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    rows, charts = [], []
    for name, columns in (("只用來客數", [0]), ("來客數＋收入", [0, 1])):
        for w, b in _train(scaled[:, columns], profit, 1000):
            pass
        predictions = scaled[:, columns] @ w + b
        rows.append((name, f"{_gap(predictions, profit):.2f} 萬元"))
        plot = _Plot((0, 32), (0, 32), [(v, v) for v in range(0, 31, 10)], range(0, 31, 10), "真正的獲利（萬元）", f"{name}：猜的獲利", 310, 310)
        charts.append(W.HTML(plot.svg(plot.line(1, 0, "#999", 2, "6 5"), plot.dots(profit, predictions))))
    after = W.VBox([
        W.HBox(charts, layout=W.Layout(flex_flow="row wrap")),
        W.HTML(_card(
            _rows(("用的資料", "平均差"), rows)
            + "點越靠近虛線，猜得越準。兩次用同一批市場、同樣的訓練次數，才能比。<br>"
            f"這裡的 {len(profit)} 個市場和前面不是同一批，不要拿來跟拉線挑戰的平均差比。"
        )),
        W.HTML("<b>說出發現</b>"), _finding(), _ask_ai("多用一種資料，一定會比較準嗎？"),
    ])
    return _guess("除了來客數，再告訴 AI 附近居民的收入，會猜得更準嗎？", ("更準", "差不多", "更不準"), after)


# ---- 高麗菜猜價（入門班的委託本） ----

# 每種資料怎麼從到今天為止的菜價算出來。
FEATURES = {
    "今天價格": lambda history: history["價格"][-1],
    "近 10 日平均": lambda history: history["價格"][-WINDOW:].mean(),
    "今天交易量": lambda history: history["交易量"][-1],
    "月份": lambda history: history["月份"][-1],
}


class _Market:
    """高麗菜的歷史資料，依日期先後切開：前 80% 訓練，最後 20% 測試。"""

    def __init__(self):
        self.histories, self.answers = load_practice()
        self.cut = int(len(self.answers) * 0.8)
        today = np.array([history["價格"][-1] for history in self.histories])
        self.baseline = _gap(today[self.cut:], self.answers[self.cut:])

    def train(self, names, rounds):
        X = np.array([[FEATURES[n](history) for n in names] for history in self.histories])
        mu, sigma = X[: self.cut].mean(axis=0), X[: self.cut].std(axis=0)
        scaled = (X - mu) / sigma
        for w, b in _train(scaled[: self.cut], self.answers[: self.cut], rounds):
            pass
        error = _gap(scaled[self.cut:] @ w + b, self.answers[self.cut:])
        return _Model(names, rounds, w, b, mu, sigma, error)


class _Model:
    def __init__(self, names, rounds, w, b, mu, sigma, error):
        self.names, self.rounds, self.error = names, rounds, error
        self.w, self.b, self.mu, self.sigma = w, b, mu, sigma

    def predict(self, history):
        x = np.array([FEATURES[n](history) for n in self.names])
        return float((x - self.mu) / self.sigma @ self.w + self.b)


def _hand_in(tried, chosen, note):
    """交 tried 的第 chosen 個（從 0 開始）。算出考題和下一個交易日的預測，寫出交件檔。回傳 (有沒有寫成, 給學生看的字)。"""
    model = tried[chosen]
    said = io.StringIO()  # cabbage.py 用 print 說話，按鈕裡的 print 在 VS Code 看不到，改放到畫面上
    with contextlib.redirect_stdout(said):
        today, history = latest_days()
        next_price = model.predict(history)
        path = save_submission(
            predictions={q: model.predict(h) for q, h in load_quiz()[1].items()},
            next_day=(today, next_price),
            feature_names=model.names, w=model.w, b=model.b, mu=model.mu, sigma=model.sigma,
            trials=[{"features": m.names, "epochs": m.rounds, "error": m.error} for m in tried],
            chosen=chosen + 1,
            note=note,
        )
    lines = [f"今天是 {today}，下一個交易日猜 {next_price:.1f} 元/公斤。"] if path else []
    # 「從第 5 節重跑」是給進階班看的，入門班的實驗本沒有分節。
    return path is not None, lines + [line for line in said.getvalue().splitlines() if not line.startswith(STALE_HINT)]


def _table(market, tried):
    rows = [("", "老闆的老方法：今天賣多少，就猜下次也賣多少", "", f"{market.baseline:.2f}")]
    rows += [(f"第 {i} 次", "、".join(m.names), m.rounds, f"{m.error:.2f}") for i, m in enumerate(tried, start=1)]
    return _card(_rows(("", "用的資料", "訓練次數", "平均差（元/公斤）"), rows) + "平均差越小越準")


def _price_chart():
    rows = [(date.fromisoformat(row[0]), row[2]) for row in read_rows()]
    days = [day.toordinal() for day, _ in rows]
    years = [(date(year, 1, 1).toordinal(), f"{year} 年") for year in range(rows[0][0].year + 1, rows[-1][0].year + 1)]
    top = 20 * (int(max(price for _, price in rows)) // 20 + 1)
    plot = _Plot((days[0], days[-1]), (0, top), [(days[0] + 30, f"{rows[0][0].year} 年"), *years], range(0, top + 1, 20),
                 "日期", "平均批發價（元/公斤）", height=260)
    return plot.svg(plot.curve(days, [price for _, price in rows], ME, 1.5))


# 學生這次開核心以後做過的事。放在模組裡，同一格再跑一次還在，重開核心才清空。
_session = {"tried": [], "chosen": None, "finding": "", "handed_in": False, "result": ""}


def 高麗菜猜價():
    market = _Market()
    session = _session
    tried = session["tried"]

    boxes = [W.Checkbox(value=name == "今天價格", description=name, indent=False,
                        layout=W.Layout(width="130px")) for name in FEATURES]
    rounds = W.ToggleButtons(options=[10, 100, 1000], description="訓練次數",
                             style={"button_width": "80px"})
    train = W.Button(description="訓練", button_style="warning")
    table = W.HTML()
    choices, choice_hint = W.HBox(layout=W.Layout(flex_flow="row wrap")), W.HTML()
    clear = W.Button(description="清除紀錄")
    finding = _finding(session["finding"])
    submit = W.Button(description="產生交件檔", button_style="success")
    submit_hint, result = W.HTML(), W.HTML()

    def draw():
        chosen = session["chosen"]
        table.value = _table(market, tried)
        while len(choices.children) < len(tried):
            button = W.Button(description=f"第 {len(choices.children) + 1} 次", layout=W.Layout(width="80px"))
            button.on_click(choose)
            choices.children += (button,)
        choices.children = choices.children[: len(tried)]
        for i, button in enumerate(choices.children):
            button.button_style = "info" if i == chosen else ""
        errors = [round(m.error, 2) for m in tried]
        worse = chosen is not None and errors[chosen] > min(errors)
        choice_hint.value = _card(f"提醒：第 {chosen + 1} 次不是最準的，也可以交。") if worse else ""
        different = len({(tuple(m.names), m.rounds) for m in tried})
        missing = "試過兩種不同的設定，才能交件。" if different < 2 else "先選要交哪一次。" if chosen is None else ""
        submit.disabled = bool(missing)
        submit_hint.value = _card(missing) if missing else ""
        clear.disabled = not tried
        result.value = session["result"]

    def changed():
        """交件檔做好以後又改了選擇或發現，檔案就舊了。"""
        if session["handed_in"]:
            session["handed_in"] = False
            session["result"] = _card("你改過了，再按一次「產生交件檔」才會更新。")
        draw()

    def ticked(_):
        train.disabled = not any(box.value for box in boxes)

    def choose(button):
        session["chosen"] = choices.children.index(button)
        changed()

    def run(_):
        tried.append(market.train([box.description for box in boxes if box.value], rounds.value))
        changed()

    def wrote(_):
        session["finding"] = finding.value
        changed()

    def forget(_):
        tried.clear()
        session["chosen"], session["handed_in"] = None, False
        lines = ["紀錄清掉了，可以重新試。你寫的發現還在。"]
        if (HERE / SUBMISSION_NAME).is_file():
            lines.append(f"資料夾裡的 {SUBMISSION_NAME} 也還在，那是之前產生的。要更新，就選好再按一次「產生交件檔」。")
        session["result"] = _card("<br>".join(lines))
        draw()

    def hand_in(_):
        submit.disabled = True
        result.value = _card("正在產生交件檔……")
        try:
            done, lines = _hand_in(tried, session["chosen"], finding.value.strip())
        except Exception as problem:  # 按鈕裡的錯誤在 VS Code 看不到，一定要寫在畫面上
            done, lines = False, [str(problem)]
            if (HERE / SUBMISSION_NAME).is_file():
                lines.insert(0, f"資料夾裡的 {SUBMISSION_NAME} 是之前產生的，不是這次的，先不要交。")
        if done and not finding.value.strip():
            lines = [line for line in lines if "沒有寫判斷" not in line]  # 換成下面這句，入門班叫「發現」
            lines.append("提醒：還沒寫發現。寫好再按一次，就會放進交件檔。")
        title = "交件檔做好了，拿到島上交。" if done else "沒有做出交件檔。"
        session["result"] = _card("<br>".join([f"<b>{title}</b>", *map(html.escape, lines)]))
        session["handed_in"] = done
        draw()

    for box in boxes:
        box.observe(ticked, "value")
    finding.observe(wrote, "value")
    train.on_click(run)
    clear.on_click(forget)
    submit.on_click(hand_in)
    draw()
    play = W.VBox([
        W.HTML("<b>選要用的資料和訓練次數，按「訓練」</b>"), W.HBox(boxes, layout=W.Layout(flex_flow="row wrap")), rounds, train,
        W.HTML("<b>比較：哪一次最準？選一次來交</b>"), table, choices, choice_hint, clear,
        W.HTML("<b>說出發現</b>"), finding,
        submit, submit_hint, result, _ask_ai("為什麼多用一種資料，不一定比較準？"),
    ])
    return W.VBox([
        W.HTML("<b>以前的菜價</b>"), W.HTML(_price_chart()),
        _guess("訓練過的模型，會比老闆的老方法準嗎？老方法是：今天賣多少，就猜下次也賣多少。", ("準很多", "準一點", "不會"), play, session),
    ])
