import re

from add_linear_regression.core import (
    ADVANCED_NOTEBOOK_NAME,
    BEGINNER_NOTEBOOK_NAME,
    BRIEF_NAME,
    default_source_dir,
)

DATA = "taipei2_cabbage.csv"


def test_brief_embeds_the_same_data_as_the_csv() -> None:
    source = default_source_dir()
    html = (source / BRIEF_NAME).read_text(encoding="utf-8")
    match = re.search(r'<script id="csv" type="text/plain">\n(.*?)\n</script>', html, re.S)
    assert match, "委託.html 裡找不到嵌入的資料"
    csv = (source / "data" / DATA).read_text(encoding="utf-8").strip()
    assert match.group(1) == csv, f"委託.html 嵌入的資料跟 data/{DATA} 不一致，請重跑 uv run python tools/build_briefs.py"


def test_brief_marks_the_hypothesis_and_the_judgement_as_written_by_the_student() -> None:
    html = (default_source_dir() / BRIEF_NAME).read_text(encoding="utf-8")
    steps = re.findall(r'<div class="step( me)?"><span class="k">(.*?)</span><b>(.*?)</b>', html)
    assert [title for _, _, title in steps] == ["資料", "先寫假設", "創造欄位", "訓練和比較", "考題和下一個交易日", "你的判斷", "交件"]
    assert [title for me, _, title in steps if me] == ["先寫假設", "你的判斷"]
    assert [title for _, label, title in steps if "只有你寫" in label] == ["先寫假設", "你的判斷"]


def test_brief_has_a_part_for_each_class() -> None:
    html = (default_source_dir() / BRIEF_NAME).read_text(encoding="utf-8")
    shared, rest = html.split("入門班怎麼做")
    beginner, advanced = rest.split("進階班怎麼做")
    assert "老闆的老方法" in shared
    assert "創造欄位" not in shared
    assert BEGINNER_NOTEBOOK_NAME in beginner
    assert ADVANCED_NOTEBOOK_NAME in advanced
