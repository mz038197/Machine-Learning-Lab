"""把高麗菜猜價的資料更新到今天。老師開課前手動執行一次：

    uv run python tools/update_cabbage.py
    uv run python tools/build_briefs.py

第二行把新資料放進 委託.html。只要發新的 CSV 給學生時，發 taipei2_cabbage.csv 就好。
2021 到 2023 年的舊菜價在 taipei2_cabbage_past.csv，只給考題和練習資料往前翻，不用更新，這支程式不動它。
資料來自農業部「農產品交易行情」（https://data.gov.tw/dataset/8066）。
"""
import argparse
import csv
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "linear-regression/src/add_linear_regression/experiment"))
import cabbage  # noqa: E402

FIRST_YEAR = 2024  # 再早的年份是舊菜價，不拿來訓練


def main() -> None:
    parser = argparse.ArgumentParser(description="把高麗菜猜價的資料更新到今天。")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today(), help="最後一天，預設是今天")
    end = parser.parse_args().end

    rows = []
    for year in range(FIRST_YEAR, end.year + 1):
        got = cabbage.fetch_rows(date(year, 1, 1), min(date(year, 12, 31), end))
        if not got:
            raise SystemExit(f"{year} 年沒有拿到資料，CSV 沒有更動。")
        rows += got

    old = cabbage.read_rows()
    missing = {r[0] for r in old} - {r[0] for r in rows}
    if missing:
        raise SystemExit(f"新資料少了原本有的 {len(missing)} 天（例如 {min(missing)}），CSV 沒有更動。")
    changed = len(set(old) - set(rows))
    with open(cabbage.PRICE_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cabbage.COLUMNS)
        writer.writerows(rows)
    print(f"{len(old)} 天 → {len(rows)} 天，最後一天 {rows[-1][0]}。原本的日子有 {changed} 天數字改了。")


if __name__ == "__main__":
    main()
