"""評価スクリプト（Tesseract 版）

測るもの
  (1) 文字認識の正解率（1 − 文字誤り率 CER）
  (2) 日付・時刻・予定名がすべて正しく抽出された予定の割合（再現率・適合率）
  (3) 前処理の設定による違い

フォルダ構成
  eval/images/       評価用の画像（memo01.jpg など）
  eval/truth.csv     正解の予定  列：image,date,start,end,title
  eval/transcripts/  正解の書き起こし（memo01.txt など．1行ずつ）※文字認識の評価に使用．なくてもよい

実行例
  python evaluate.py --ref 2026-10-28
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from datetime import date, time
from pathlib import Path

from extractor import Event, extract_events
import ocr_tesseract
from preprocess import decode_image, preprocess

CONFIGS = {
    "なし": dict(do_warp=False, do_shadow=False, do_binarize=False),
    "台形補正+影除去": dict(do_warp=True, do_shadow=True, do_binarize=False),
    "台形補正+影除去+二値化": dict(do_warp=True, do_shadow=True, do_binarize=True),
}


def norm_text(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).split())


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def parse_hm(s: str) -> time | None:
    s = (s or "").strip()
    if not s:
        return None
    h, m = s.split(":")
    return time(int(h), int(m))


def key_of(d: date | None, start: time | None, end: time | None, title: str) -> tuple:
    return (d, start, end, norm_text(title))


def match(pred: list[tuple], truth: list[tuple]) -> int:
    rest = list(pred)
    hit = 0
    for t in truth:
        if t in rest:
            rest.remove(t)
            hit += 1
    return hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval")
    ap.add_argument("--ref", required=True, help="基準日（撮影日） YYYY-MM-DD")
    args = ap.parse_args()

    root = Path(args.dir)
    ref = date.fromisoformat(args.ref)
    cache_path = root / "ocr_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    truth: dict[str, list[tuple]] = {}
    with open(root / "truth.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            truth.setdefault(r["image"], []).append(
                key_of(date.fromisoformat(r["date"]) if r["date"] else None,
                       parse_hm(r["start"]), parse_hm(r["end"]), r["title"]))

    if not (root / "images").exists():
        sys.exit(f"{root / 'images'} フォルダがありません．")
    images = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        sys.exit("eval/images に画像がありません．")
    status = ocr_tesseract.check_tesseract()
    if not status.ok:
        sys.exit(status.message)

    rows, summary = [], []
    for cname, cfg in CONFIGS.items():
        tot_chars = tot_err = n_truth = n_pred = n_hit = 0
        for img_path in images:
            name = img_path.name
            final = preprocess(decode_image(img_path.read_bytes()), **cfg).final
            ck = f"{cname}|tesseract|{name}"
            if ck not in cache:
                print(f"[{cname}] {name} を認識中…")
                cache[ck] = [{"text": ln["text"], "conf": ln["conf"]} for ln in ocr_tesseract.ocr_lines(final)]
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            lines = [ln["text"] for ln in cache[ck]]

            tr_path = root / "transcripts" / (img_path.stem + ".txt")
            cer = None
            if tr_path.exists():
                gt = norm_text(tr_path.read_text(encoding="utf-8"))
                err = edit_distance(norm_text("".join(lines)), gt)
                tot_chars += len(gt)
                tot_err += err
                cer = err / max(len(gt), 1)

            events: list[Event] = extract_events(lines, ref)
            pred = [key_of(e.date, e.start, e.end, e.title) for e in events]
            t = truth.get(name, [])
            hit = match(pred, t)
            n_truth += len(t); n_pred += len(pred); n_hit += hit
            rows.append([cname, name, " / ".join(lines), f"{cer:.3f}" if cer is not None else "",
                         len(t), len(pred), hit])

        summary.append([cname,
                        f"{1 - tot_err / tot_chars:.1%}" if tot_chars else "－",
                        f"{n_hit / n_truth:.1%}" if n_truth else "－",
                        f"{n_hit / n_pred:.1%}" if n_pred else "－"])

    out = root / "results.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["設定", "画像", "認識した文字", "文字誤り率", "正解の予定数", "抽出した予定数", "完全一致"])
        w.writerows(rows)

    print("\n=== 結果 ===")
    print(f"{'設定':<22}{'文字認識の正解率':<12}{'予定の再現率':<10}{'予定の適合率'}")
    for s in summary:
        print(f"{s[0]:<22}{s[1]:<16}{s[2]:<14}{s[3]}")
    print(f"\n詳細：{out}")


if __name__ == "__main__":
    main()
