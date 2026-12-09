"""生成AIを使わない文字認識（Tesseract OCR）

処理の流れ
  1. 行の切り出し（自前の画像処理）：二値化した画像の「横方向の黒画素数（射影ヒストグラム）」から
     文字のある行の範囲を求め，1行ずつ切り出す．
  2. 行ごとの認識：切り出した行を Tesseract（PC 内で動く OCR エンジン）で読む．
  3. 誤認識の補正：日付・時刻の部分でよくある取り違え（O→0，l→1 など）を直す．

※ Tesseract は Gemini のような生成 AI ではなく，PC 内だけで動く OCR ソフトです（インターネット不要）．
   ただし文字の識別には Tesseract に組み込まれた学習済みモデル（LSTM）を使っています．
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:      # pip install pytesseract がまだの場合
    pytesseract = None


class TesseractError(RuntimeError):
    pass


# ------------------------------------------------------------------ Tesseract の場所
_WINDOWS_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]


def find_tesseract() -> str | None:
    """tesseract の実行ファイルを探す（環境変数 TESSERACT_CMD → PATH → Windows の標準の場所）．"""
    env = os.environ.get("TESSERACT_CMD")
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for c in _WINDOWS_CANDIDATES:
        if Path(c).exists():
            return c
    return None


@dataclass
class TesseractStatus:
    ok: bool
    message: str
    version: str = ""
    languages: tuple[str, ...] = ()


def check_tesseract() -> TesseractStatus:
    if pytesseract is None:
        return TesseractStatus(False, "pytesseract が入っていません．`pip install -r requirements.txt` を実行してください．")
    cmd = find_tesseract()
    if not cmd:
        return TesseractStatus(False, "Tesseract が見つかりません．README の「準備」に従ってインストールしてください．")
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        version = str(pytesseract.get_tesseract_version())
        langs = tuple(pytesseract.get_languages(config=""))
    except Exception as e:
        return TesseractStatus(False, f"Tesseract を起動できませんでした：{e}")
    if "jpn" not in langs:
        return TesseractStatus(False, "Tesseract の日本語データ（jpn）がありません．"
                                      "インストール時に「Japanese」を選んでください．", version, langs)
    return TesseractStatus(True, f"Tesseract {version}", version, langs)


# ------------------------------------------------------------------ 1. 行の切り出し
@dataclass
class LineBox:
    y0: int
    y1: int
    x0: int
    x1: int


def _to_binary_ink(img: np.ndarray) -> np.ndarray:
    """文字（インク）が 1，背景が 0 の二値画像を作る．"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # 大津の二値化（文字と背景の明るさを自動で分ける）
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 小さな点（ノイズ）を除く
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return (bw > 0).astype(np.uint8)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True が続く区間 [start, end) の一覧．"""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def segment_lines(img: np.ndarray, *, min_height_ratio: float = 0.012,
                  gap_ratio: float = 0.008) -> list[LineBox]:
    """射影ヒストグラムで行を切り出す．
    - 各行（横一列）の黒画素数を数え，文字がある行の範囲を求める．
    - 近すぎる範囲（濁点や「二」「三」の横線など）はつなげ，低すぎる範囲（汚れ）は捨てる．"""
    ink = _to_binary_ink(img)
    h, w = ink.shape
    # 紙の端の影や枠線を避けるため，左右の端 2% は数えない
    margin = int(w * 0.02)
    row_sum = ink[:, margin:w - margin].sum(axis=1).astype(float)
    row_sum = np.convolve(row_sum, np.ones(3) / 3, mode="same")         # なめらかにする
    threshold = max(2.0, row_sum.max() * 0.02)
    runs = _runs(row_sum > threshold)

    # 近い区間をつなげる
    gap = max(3, int(h * gap_ratio))
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    boxes = []
    min_h = max(6, int(h * min_height_ratio))
    for s, e in merged:
        if e - s < min_h:
            continue
        col_sum = ink[s:e, margin:w - margin].sum(axis=0)
        cols = np.where(col_sum > 0)[0] + margin
        if len(cols) == 0:
            continue
        pad_y = max(4, (e - s) // 5)
        pad_x = max(6, (e - s) // 3)
        boxes.append(LineBox(y0=max(0, s - pad_y), y1=min(h, e + pad_y),
                             x0=max(0, int(cols[0]) - pad_x), x1=min(w, int(cols[-1]) + pad_x)))
    return boxes


def prepare_line_image(img: np.ndarray, box: LineBox, target_height: int = 64) -> np.ndarray:
    """切り出した行を Tesseract が読みやすい形にする（白地に黒文字・文字の高さをそろえる・余白を付ける）．"""
    crop = img[box.y0:box.y1, box.x0:box.x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = target_height / max(1, gray.shape[0])
    gray = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(bw, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)


# ------------------------------------------------------------------ 3. 誤認識の補正
_CJK = r"\u3000-\u30ff\u3400-\u9fff\uff00-\uffef"
# 数字と取り違えやすい文字
_DIGIT_LIKE = {"O": "0", "o": "0", "〇": "0", "○": "0", "D": "0", "Q": "0",
               "l": "1", "I": "1", "|": "1", "｜": "1", "!": "1", "i": "1", "ı": "1",
               "Z": "2", "z": "2", "S": "5", "s": "5", "b": "6", "G": "6", "B": "8", "g": "9", "q": "9"}
_NUMERIC_RUN = re.compile(r"[0-9OoDQlIi|｜!ıZzSsbGBgq〇○:：/／\-~〜．.]{2,}")


def fix_ocr_text(text: str) -> str:
    t = text.strip()
    # 日本語の文字の間に入った空白を取る（Tesseract は1文字ずつ空白を入れることがある）
    t = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])", "", t)
    t = re.sub(rf"(?<=[{_CJK}])\s+(?=\d)|(?<=\d)\s+(?=[{_CJK}])", " ", t)

    # 数字・記号が続く部分（日付や時刻らしい部分）だけ，数字と取り違えやすい文字を数字に直す
    def fix_run(m: re.Match) -> str:
        s = m.group()
        digits = sum(c.isdigit() for c in s)
        if digits == 0 or not re.search(r"[:：/／\-~〜．.]", s) and digits < len(s) - 1:
            return s
        return "".join(_DIGIT_LIKE.get(c, c) for c in s)

    t = _NUMERIC_RUN.sub(fix_run, t)
    # 数字の直後で「時」「日」と形の似た字に誤認しやすいものを直す（例：3叶 → 3時，5目 → 5日）
    t = re.sub(r"(?<=\d)\s*[叶吋峙侍畤恃]", "時", t)
    t = re.sub(r"(?<=\d)\s*[目曰]", "日", t)
    # 「15.00」「15,00」のように「:」が「.」「,」になった時刻を直す
    t = re.sub(r"(?<![\d/.])(\d{1,2})[.,．](\d{2})(?![\d/.])",
               lambda m: f"{m[1]}:{m[2]}" if int(m[1]) <= 24 and int(m[2]) < 60 else m.group(), t)
    # 「15 : 00」「10 / 30」のように記号の前後に入った空白を取る
    t = re.sub(r"(?<=\d)\s*([:/])\s*(?=\d)", r"\1", t)
    # 行の端に出やすい縦線・記号（紙の端や罫線を文字と誤認したもの）を取る
    t = t.strip(" |｜[]【】()（）_—-−'\"`.,、。")
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------ 2. 認識
def _ocr_one(line_img: np.ndarray, lang: str, psm: int) -> tuple[str, float]:
    data = pytesseract.image_to_data(line_img, lang=lang, config=f"--psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for txt, conf in zip(data["text"], data["conf"]):
        txt = (txt or "").strip()
        try:
            c = float(conf)
        except (TypeError, ValueError):
            c = -1
        if txt and c >= 0:
            words.append(txt)
            confs.append(c)
    return " ".join(words), (sum(confs) / len(confs) if confs else 0.0)


def ocr_lines(img: np.ndarray, *, lang: str = "jpn", min_conf: float = 0.0) -> list[dict]:
    """画像から行ごとに文字を読む．
    戻り値：[{text, raw_text, conf, box_2d, crop}, ...]
      box_2d は行の位置（[ymin, xmin, ymax, xmax]，画像の幅・高さを 0〜1000 に正規化）"""
    status = check_tesseract()
    if not status.ok:
        raise TesseractError(status.message)
    h, w = img.shape[:2]
    out = []
    for box in segment_lines(img):
        line_img = prepare_line_image(img, box)
        try:
            raw, conf = _ocr_one(line_img, lang, psm=7)       # psm 7：画像を1行のテキストとして読む
        except Exception as e:
            raise TesseractError(f"Tesseract での認識に失敗しました：{e}") from e
        text = fix_ocr_text(raw)
        if not text or conf < min_conf:
            continue
        out.append({
            "text": text, "raw_text": raw, "conf": round(conf, 1),
            "box_2d": [int(box.y0 / h * 1000), int(box.x0 / w * 1000),
                       int(box.y1 / h * 1000), int(box.x1 / w * 1000)],
            "crop": img[box.y0:box.y1, box.x0:box.x1].copy(),
        })
    return out
