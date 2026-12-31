"""菜市場入門的畫面和計算。入門本會用到這兩個，每格只要一行：

    from market import 拉線挑戰, 高麗菜猜價

已經寫好，不用改。
"""
import asyncio
import contextlib
import html
import io
from pathlib import Path

import ipywidgets as W
import numpy as np

from cabbage import SUBMISSION_NAME, WINDOW, latest_days, load_quiz, read_rows, save_submission

HERE = Path(__file__).resolve().parent
ME, AI = "#1565c0", "#e65100"


# ---- 兩節共用 ----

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


def _show(widget, visible):
    widget.layout.display = "" if visible else "none"


def _guess(question, answers, then):
    """先猜：按一個答案，才出現後面的 then。"""
    buttons = [W.Button(description=text) for text in answers]

    def chosen(button):
        for b in buttons:
            b.button_style = "info" if b is button else ""
        _show(then, True)

    for b in buttons:
        b.on_click(chosen)
    _show(then, False)
    return W.VBox([W.HTML(f"<b>先猜：{question}</b>"), W.HBox(buttons), then])


def _finding():
    return W.Text(placeholder="我發現……", layout=W.Layout(width="520px"))


def _ask_ai(question):
    return W.HTML(f"<small>想知道更多，可以問 AI：「{question}」</small>")


# ---- 第一節：拉線挑戰 ----

# 圖的範圍：來客數 0 到 24 萬人，獲利 -5 到 27 萬元
WIDTH, HEIGHT, LEFT, TOP, RIGHT, BOTTOM = 640, 380, 48, 14, 626, 334
X0, X1, Y0, Y1 = 0, 24, -5, 27


def _px(x):
    return LEFT + (x - X0) / (X1 - X0) * (RIGHT - LEFT)


def _py(y):
    return BOTTOM - (y - Y0) / (Y1 - Y0) * (BOTTOM - TOP)


def _background(visitors, profit):
    parts = [f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="#fff"/>']
    for y in range(-5, 26, 5):
        color = "#999" if y == 0 else "#e6e6e6"
        parts.append(f'<path d="M{LEFT} {_py(y):.1f}H{RIGHT}" stroke="{color}"/>')
        parts.append(f'<text x="{LEFT - 8}" y="{_py(y) + 4:.1f}" text-anchor="end">{y}</text>')
    for x in range(0, 25, 4):
        parts.append(f'<text x="{_px(x):.1f}" y="{BOTTOM + 18}" text-anchor="middle">{x}</text>')
    parts.append(f'<text x="{(LEFT + RIGHT) / 2}" y="{HEIGHT - 8}" text-anchor="middle">來客數（萬人）</text>')
    parts.append(f'<text x="{LEFT + 6}" y="{TOP + 12}">獲利（萬元）</text>')
    parts += [f'<circle cx="{_px(x):.1f}" cy="{_py(y):.1f}" r="4" fill="#78909c" fill-opacity=".6"/>'
              for x, y in zip(visitors, profit)]
    return "".join(parts)


def _line(line, color):
    w, b = line
    return (f'<line x1="{_px(X0)}" y1="{_py(w * X0 + b):.1f}" x2="{_px(X1)}" y2="{_py(w * X1 + b):.1f}" '
            f'stroke="{color}" stroke-width="4" clip-path="url(#plot)"/>')


def _svg(background, me, ai):
    lines = _line(me, ME) + (_line(ai, AI) if ai else "")
    return (f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" style="width:100%;max-width:{WIDTH}px;display:block" '
            f'font-size="13" fill="#444" font-family="sans-serif">'
            f'<clipPath id="plot"><rect x="{LEFT}" y="{TOP}" width="{RIGHT - LEFT}" height="{BOTTOM - TOP}"/></clipPath>'
            f'{background}{lines}</svg>')


def 拉線挑戰():
    visitors, profit = np.loadtxt(HERE / "data" / "ex1data1.csv", delimiter=",", skiprows=1, encoding="utf-8").T
    mean, std = visitors.mean(), visitors.std()
    background = _background(visitors, profit)
    state = {"ai": None, "rounds": 0, "running": False}

    wide = W.Layout(width="420px")
    slope = W.FloatSlider(value=0, min=-1, max=2, step=0.05, description="斜度", layout=wide)
    height = W.FloatSlider(value=5, min=-10, max=10, step=0.5, description="高低", layout=wide)
    chart, score, result = W.HTML(), W.HTML(), W.HTML()
    button = W.Button(description="讓 AI 來", button_style="warning", disabled=True)
    after = W.VBox([W.HTML("<b>說出發現</b>"), _finding(), _ask_ai("AI 是怎麼一步一步找到這條線的？")])

    def gap(line):
        return _gap(line[0] * visitors + line[1], profit)

    def draw():
        me, ai = (slope.value, height.value), state["ai"]
        chart.value = _svg(background, me, ai)
        text = f'<b style="color:{ME}">你的平均差 {gap(me):.2f} 萬元</b>'
        if ai:
            text += f'　<b style="color:{AI}">AI 的平均差 {gap(ai):.2f} 萬元（訓練 {state["rounds"]} 次）</b>'
        else:
            text += "　越小越準"
        score.value = _card(text)
        done = ai is not None and not state["running"]
        result.value = f"<h3 style='margin:4px 0'>{verdict(gap(me), gap(ai))}</h3>" if done else ""
        _show(after, done)

    def verdict(me, ai):
        # 滑桿一格一格動，最好的一條線四捨五入後剛好和 AI 一樣，不會更準。
        behind = round(me, 2) - round(ai, 2)
        return f"AI 比較準，差 {behind:.2f} 萬元。" if behind > 0 else "你和 AI 一樣準！"

    def moved(_):
        button.disabled = state["running"]
        draw()

    async def train():
        state["running"], button.disabled = True, True
        scaled = ((visitors - mean) / std).reshape(-1, 1)
        for rounds, (w, b) in enumerate(_train(scaled, profit, 100), start=1):
            state["ai"], state["rounds"] = (w[0] / std, b - w[0] * mean / std), rounds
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
    return _guess("來客數變多，攤位的獲利會？", ("變多", "變少", "差不多"), play)
# ---- 第二節：高麗菜猜價 ----

# 每種資料怎麼從 10 個交易日算出來。一列是月份、價格、交易量，最後一列是今天。
FEATURES = {
    "今天價格": lambda days: days[-1, 1],
    "近 10 日平均": lambda days: days[:, 1].mean(),
    "今天交易量": lambda days: days[-1, 2],
    "月份": lambda days: days[-1, 0],
}


class _Market:
    """高麗菜的歷史資料，依日期先後切開：前 80% 訓練，最後 20% 測試。"""

    def __init__(self):
        table = np.array([row[1:] for row in read_rows()], dtype=float)
        self.days = [table[i - WINDOW + 1 : i + 1] for i in range(WINDOW - 1, len(table) - 1)]
        self.answers = table[WINDOW:, 1]
        self.cut = int(len(self.answers) * 0.8)
        today = np.array([days[-1, 1] for days in self.days])
        self.baseline = _gap(today[self.cut:], self.answers[self.cut:])

    def train(self, names, rounds):
        X = np.array([[FEATURES[n](days) for n in names] for days in self.days])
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

    def predict(self, days):
        x = np.array([FEATURES[n](days) for n in self.names])
        return float((x - self.mu) / self.sigma @ self.w + self.b)


def _hand_in(tried, chosen, note):
    """交 tried 的第 chosen 個（從 0 開始）。算出考題和下一個交易日的預測，寫出交件檔。回傳 (有沒有寫成, 給學生看的字)。"""
    model = tried[chosen]
    said = io.StringIO()  # cabbage.py 用 print 說話，按鈕裡的 print 在 VS Code 看不到，改放到畫面上
    with contextlib.redirect_stdout(said):
        today, days = latest_days()
        next_price = model.predict(days)
        path = save_submission(
            predictions={q: model.predict(d) for q, d in load_quiz()[1].items()},
            next_day=(today, next_price),
            feature_names=model.names, w=model.w, b=model.b, mu=model.mu, sigma=model.sigma,
            trials=[{"features": m.names, "epochs": m.rounds, "error": m.error} for m in tried],
            chosen=chosen + 1,
            note=note,
        )
    lines = [f"今天是 {today}，下一個交易日猜 {next_price:.1f} 元/公斤。"] if path else []
    return path is not None, lines + said.getvalue().splitlines()


def _table(market, tried):
    cell = "padding:2px 12px;text-align:left;border-bottom:1px solid #e6e6e6"
    rows = [("", "猜跟今天一樣", "", market.baseline)]
    rows += [(f"第 {i} 次", "、".join(m.names), m.rounds, m.error) for i, m in enumerate(tried, start=1)]
    head = "".join(f'<th style="{cell}">{t}</th>' for t in ("", "用的資料", "訓練次數", "平均差（元/公斤）"))
    body = "".join(
        f'<tr><td style="{cell}">{a}</td><td style="{cell}">{b}</td><td style="{cell}">{c}</td>'
        f'<td style="{cell}"><b>{d:.2f}</b></td></tr>'
        for a, b, c, d in rows
    )
    return _card(f'<table style="border-collapse:collapse;color:#333;background:#fff"><tr>{head}</tr>{body}</table>平均差越小越準')


def 高麗菜猜價():
    market = _Market()
    tried = []
    state = {"chosen": None, "handed_in": False}

    boxes = [W.Checkbox(value=name == "今天價格", description=name, indent=False,
                        layout=W.Layout(width="130px")) for name in FEATURES]
    rounds = W.ToggleButtons(options=[10, 100, 1000], description="訓練次數",
                             style={"button_width": "80px"})
    train = W.Button(description="訓練", button_style="warning")
    table = W.HTML()
    choices, choice_hint = W.HBox(layout=W.Layout(flex_flow="row wrap")), W.HTML()
    finding = _finding()
    submit = W.Button(description="產生交件檔", button_style="success", disabled=True)
    submit_hint, result = W.HTML(), W.HTML()

    def draw():
        chosen = state["chosen"]
        table.value = _table(market, tried)
        for i, button in enumerate(choices.children):
            button.button_style = "info" if i == chosen else ""
        errors = [round(m.error, 2) for m in tried]
        worse = chosen is not None and errors[chosen] > min(errors)
        choice_hint.value = _card(f"提醒：第 {chosen + 1} 次不是最準的，也可以交。") if worse else ""
        different = len({(tuple(m.names), m.rounds) for m in tried})
        missing = "試過兩種不同的設定，才能交件。" if different < 2 else "先選要交哪一次。" if chosen is None else ""
        submit.disabled = bool(missing)
        submit_hint.value = _card(missing) if missing else ""

    def changed():
        """交件檔做好以後又改了選擇或發現，檔案就舊了。"""
        if state["handed_in"]:
            state["handed_in"] = False
            result.value = _card("你改過了，再按一次「產生交件檔」才會更新。")

    def ticked(_):
        train.disabled = not any(box.value for box in boxes)

    def choose(button):
        state["chosen"] = choices.children.index(button)
        changed()
        draw()

    def run(_):
        tried.append(market.train([box.description for box in boxes if box.value], rounds.value))
        button = W.Button(description=f"第 {len(tried)} 次", layout=W.Layout(width="80px"))
        button.on_click(choose)
        choices.children += (button,)
        changed()
        draw()

    def hand_in(_):
        submit.disabled = True
        result.value = _card("正在產生交件檔……")
        try:
            done, lines = _hand_in(tried, state["chosen"], finding.value.strip())
        except Exception as problem:  # 按鈕裡的錯誤在 VS Code 看不到，一定要寫在畫面上
            done, lines = False, [str(problem)]
            if (HERE / SUBMISSION_NAME).is_file():
                lines.insert(0, f"資料夾裡的 {SUBMISSION_NAME} 是之前產生的，不是這次的，先不要交。")
        if done and not finding.value.strip():
            lines = [line for line in lines if "沒有寫判斷" not in line]  # 換成下面這句，入門本叫「發現」
            lines.append("提醒：還沒寫發現。寫好再按一次，就會放進交件檔。")
        title = "交件檔做好了，拿到島上交。" if done else "沒有做出交件檔。"
        result.value = _card("<br>".join([f"<b>{title}</b>", *map(html.escape, lines)]))
        state["handed_in"] = done
        submit.disabled = False

    for box in boxes:
        box.observe(ticked, "value")
    finding.observe(lambda _: changed(), "value")
    train.on_click(run)
    submit.on_click(hand_in)
    draw()
    play = W.VBox([
        W.HTML("<b>選要用的資料和訓練次數，按「訓練」</b>"), W.HBox(boxes, layout=W.Layout(flex_flow="row wrap")), rounds, train,
        W.HTML("<b>比較：哪一次最準？選一次來交</b>"), table, choices, choice_hint,
        W.HTML("<b>說出發現</b>"), finding,
        submit, submit_hint, result, _ask_ai("為什麼多用一種資料，不一定比較準？"),
    ])
    return _guess("訓練過的模型，會比「猜跟今天一樣」準嗎？", ("準很多", "準一點", "不會"), play)
