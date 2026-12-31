import re

from add_linear_regression.core import BRIEF_NAME, default_source_dir

DATA = "taipei2_cabbage.csv"


def test_brief_embeds_the_same_data_as_the_csv() -> None:
    source = default_source_dir()
    html = (source / BRIEF_NAME).read_text(encoding="utf-8")
    match = re.search(r'<script id="csv" type="text/plain">\n(.*?)\n</script>', html, re.S)
    assert match, "委託.html 裡找不到嵌入的資料"
    csv = (source / "data" / DATA).read_text(encoding="utf-8").strip()
    assert match.group(1) == csv, f"委託.html 嵌入的資料跟 data/{DATA} 不一致，請重跑 uv run python tools/build_briefs.py"


def test_brief_marks_only_the_judgement_as_written_by_the_student() -> None:
    html = (default_source_dir() / BRIEF_NAME).read_text(encoding="utf-8")
    steps = re.findall(r'<div class="step( me)?"><span class="k">(.*?)</span><b>(.*?)</b>', html)
    assert [title for _, _, title in steps] == ["資料", "創造欄位", "訓練和比較", "考題和下一個交易日", "你的判斷", "交件"]
    assert [title for me, _, title in steps if me] == ["你的判斷"]
    assert [title for _, label, title in steps if "只有你寫" in label] == ["你的判斷"]
