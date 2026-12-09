"""AIなし版（Tesseract・ブラウザ音声認識）用の処理のテスト

Tesseract がない環境では，画像を使うテストは自動でスキップされます．
"""
import sys
from datetime import date, time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extractor import extract_events                       # noqa: E402
from ocr_tesseract import check_tesseract, fix_ocr_text, ocr_lines, segment_lines  # noqa: E402
from speech_input import split_events                      # noqa: E402

REF = date(2026, 10, 28)


def test_fix_ocr_text():
    assert fix_ocr_text("1O/3O 15:OO ゼミ") == "10/30 15:00 ゼミ"      # O → 0
    assert fix_ocr_text("l0/30 l5:00") == "10/30 15:00"                # l → 1
    assert fix_ocr_text("来 週 火 3 時 歯 医 者") == "来週火 3 時歯医者"     # 日本語の間の空白
    assert fix_ocr_text("10/30 15.00 ゼミ") == "10/30 15:00 ゼミ"       # . → :
    assert fix_ocr_text("来週火 3叶 歯医者") == "来週火 3時歯医者"         # 叶 → 時
    assert fix_ocr_text("| 明日 バイト 18-22 |") == "明日バイト 18-22"    # 端の縦線
    assert fix_ocr_text("15 : 00") == "15:00"
    assert fix_ocr_text("MTG") == "MTG"                                # 英字の予定名はそのまま
    assert fix_ocr_text("Zoom会議") == "Zoom会議"


def test_split_events():
    assert split_events(["明日の午後3時からゼミ", "11月5日の1時から2時半までミーティング"]) == \
        ["明日の午後3時からゼミ", "11月5日の1時から2時半までミーティング"]
    # 間を空けずに続けて話した場合
    assert split_events(["明日の3時からゼミ11月5日の1時から会議"]) == ["明日の3時からゼミ", "11月5日の1時から会議"]
    # 「来週の火曜の3時」は分けない
    assert split_events(["来週の火曜の3時に歯医者"]) == ["来週の火曜の3時に歯医者"]
    assert split_events(["明日ゼミ。それから金曜の7時から飲み会"]) == ["明日ゼミ", "金曜の7時から飲み会"]
    evs = extract_events(split_events(["明日の3時からゼミ11月5日の1時から2時半まで会議"]), REF)
    assert [(e.date, e.start, e.end, e.title) for e in evs] == [
        (date(2026, 10, 29), time(15, 0), None, "ゼミ"),
        (date(2026, 11, 5), time(13, 0), time(14, 30), "会議"),
    ]


def _render(lines):
    from PIL import Image, ImageDraw, ImageFont
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if not Path(font_path).exists():
        pytest.skip("テスト用の日本語フォントがありません")
    img = Image.new("RGB", (900, 120 * len(lines) + 60), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, 44)
    for i, t in enumerate(lines):
        d.text((50, 40 + i * 120), t, fill="black", font=f)
    return np.array(img)[:, :, ::-1].copy()


def test_segment_lines():
    img = _render(["10/30 15:00 ゼミ", "明日 バイト 18-22", "来週火 3時 歯医者"])
    assert len(segment_lines(img)) == 3


@pytest.mark.skipif(not check_tesseract().ok, reason="Tesseract（日本語データ）がありません")
def test_ocr_printed():
    lines = ocr_lines(_render(["10/30 15:00 ゼミ", "明日 バイト 18-22"]))
    evs = extract_events([ln["text"] for ln in lines], REF)
    assert [(e.date, e.start, e.title) for e in evs] == [
        (date(2026, 10, 30), time(15, 0), "ゼミ"),
        (date(2026, 10, 29), time(18, 0), "バイト"),
    ]
