"""高麗菜猜價的考題：抽題和算成績。只有老師用。

抽題（題目寫進實驗夾，答案寫到 --answers 指定的地方）：

    uv run python tools/cabbage_quiz.py draw --quiz-id cabbage-01 --answers <hex-island>/server/cabbage-answers.json

種子在執行時輸入，不要寫進程式、文件或 commit。答案和真實日期也一樣，只能放在私有的 hex-island。
原因寫在 docs/adr/0002-quiz-answers-in-hex-island.md。

算成績（只印總成績）：

    uv run python tools/cabbage_quiz.py score 交件檔.json --answers <hex-island>/server/cabbage-answers.json
"""
import argparse
import getpass
import json
import random
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "linear-regression/src/add_linear_regression/experiment"))
import cabbage  # noqa: E402

# 2024 年起的菜價已經在公開的 git 歷史裡，不能拿來出題。
YEARS = (2022, 2023)
MONTHS = (6, 10)
BLOCK = cabbage.WINDOW + 1  # 10 個交易日，加上答案那一天


def draw(seasons, seed):
    """從每一季抽一樣多題，任何一天最多用一次。回傳 (題目, 答案)，題號和日期的順序無關。"""
    rng = random.Random(seed)
    per_season = len(cabbage.QUESTIONS) // len(seasons)
    blocks = []
    for rows in seasons:
        slack = len(rows) - per_season * BLOCK
        if slack < 0:
            raise ValueError("交易日不夠，抽不出不重疊的題目。")
        gaps = sorted(rng.randint(0, slack) for _ in range(per_season))
        blocks += [rows[i * BLOCK + gap:][:BLOCK] for i, gap in enumerate(gaps)]
    rng.shuffle(blocks)
    questions, answers = {}, {}
    for q, block in zip(cabbage.QUESTIONS, blocks):
        *window, answer = block
        questions[q] = [list(row[1:]) for row in window]
        answers[q] = {"price": answer[2], "today_price": window[-1][2], "date": answer[0]}
    return questions, answers


def score(predictions, answers):
    """回傳 (平均差, 基準的平均差)，單位元/公斤。"""
    n = len(answers)
    model = sum(abs(predictions[q] - a["price"]) for q, a in answers.items()) / n
    baseline = sum(abs(a["today_price"] - a["price"]) for a in answers.values()) / n
    return model, baseline


def _write_quiz(quiz_id, questions):
    # 一天一行，看 diff 時比較清楚。
    body = ",\n".join(
        f'  "{q}": [\n' + ",\n".join(f"   {json.dumps(day)}" for day in days) + "\n  ]" for q, days in questions.items()
    )
    columns = json.dumps(cabbage.COLUMNS[1:], ensure_ascii=False)
    text = f'{{\n "quiz_id": {json.dumps(quiz_id)},\n "columns": {columns},\n "questions": {{\n{body}\n }}\n}}\n'
    json.loads(text)
    cabbage.QUIZ_JSON.write_text(text, encoding="utf-8", newline="\n")


def _refuse_public_folder(path):
    if path.resolve().is_relative_to(ROOT):
        raise SystemExit("答案不能寫進這個 repo，它是公開的。")


def main() -> None:
    parser = argparse.ArgumentParser(description="高麗菜猜價的考題。")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("draw", help="抽 20 題")
    p.add_argument("--quiz-id", required=True)
    p.add_argument("--answers", type=Path, required=True, help="答案檔，放在私有的 hex-island")
    p = commands.add_parser("score", help="算一個交件檔的成績")
    p.add_argument("submission", type=Path)
    p.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "draw":
        _refuse_public_folder(args.answers)
        seed = getpass.getpass("種子（不會顯示）：") if sys.stdin.isatty() else sys.stdin.readline()
        if not seed.strip():
            raise SystemExit("沒有輸入種子。")
        seasons = [cabbage.fetch_rows(date(y, MONTHS[0], 1), date(y, MONTHS[1], 31)) for y in YEARS]
        questions, answers = draw(seasons, seed.strip())
        _write_quiz(args.quiz_id, questions)
        args.answers.write_text(
            json.dumps({"quiz_id": args.quiz_id, "answers": answers}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )
        print(f"抽好 {len(questions)} 題。題目：{cabbage.QUIZ_JSON.relative_to(ROOT)}，答案：{args.answers}")
        return

    key = json.loads(args.answers.read_text(encoding="utf-8"))
    errors, warnings = cabbage.check_file(args.submission, key["quiz_id"])
    for message in errors + warnings:
        print(" -", message)
    if errors:
        raise SystemExit("不能評分。")
    model, baseline = score(json.loads(args.submission.read_text(encoding="utf-8-sig"))["predictions"], key["answers"])
    print(f"平均差 {model:.2f} 元，基準 {baseline:.2f} 元，比基準進步 {(1 - model / baseline) * 100:.1f}%")


if __name__ == "__main__":
    main()
