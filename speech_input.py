"""ブラウザの音声認識（Web Speech API）で話した内容を文字にする Streamlit コンポーネント

- Gemini などの API キーは不要．Chrome または Edge で動く．
- 音声認識そのものはブラウザの機能（Chrome / Edge ではブラウザ提供元のサーバーで処理される）を使う．
"""
from __future__ import annotations

import re
from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component(
    "speech_input", path=str(Path(__file__).resolve().parent / "speech_component"))


def speech_input(label: str = "", *, continuous: bool = False, key: str | None = None) -> dict | None:
    """話した内容を返す．まだ話していなければ None．
    戻り値：{"id": 結果の番号, "text": 全文, "segments": [話の区切りごとの文, ...]}

    continuous=True  ：「止める」を押すまで聞き続ける（予定の入力用）
    continuous=False ：1文話すと自動で止まる（修正の指示用）"""
    return _component(label=label, continuous=continuous, lang="ja-JP", key=key, default=None)


# ------------------------------------------------------------------ 話した内容を予定ごとに分ける
_SEPARATORS = re.compile(r"[。．.!！?？\n]|、?(?:それから|そして|あと(?=[、\s]|\d|明|来|今|再))")
_DATE_START = re.compile(
    r"今日|明日|明後日|あさって|あした|再来週|来週|今週|来月|\d{1,2}\s*月\s*\d{1,2}\s*日|\d{1,2}/\d{1,2}"
    r"|[月火水木金土日]曜")
_TIME = re.compile(r"\d{1,2}\s*(?:時|:\d{2})")


def split_events(segments: list[str]) -> list[str]:
    """音声認識の結果を予定ごとの文に分ける．
    1. 話の区切り（間）・句点・「それから」などで分ける．
    2. さらに，1つの文の中で「日付＋時刻」の後に新しい日付が出てきたら，そこで分ける．
       例：「明日の3時からゼミ11月5日の1時から会議」→「明日の3時からゼミ」「11月5日の1時から会議」
       （「来週の火曜の3時」のように，日付の後に時刻がまだ出ていない場合は分けない）"""
    out: list[str] = []
    for seg in segments:
        for part in _SEPARATORS.split(seg):
            part = part.strip(" 、,")
            if not part:
                continue
            start = 0
            for m in _DATE_START.finditer(part):
                if m.start() > start and _TIME.search(part[start:m.start()]):
                    out.append(part[start:m.start()].strip(" 、,"))
                    start = m.start()
            out.append(part[start:].strip(" 、,"))
    return [s for s in out if s]
