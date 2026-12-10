"""
export_features.py ― 問題ファイルに入っている動画だけ、MoSu の特徴量を npz に書き出す

使い方: python tools/export_features.py --questions questions_tune.json questions_eval.json
入力:   問題ファイル（make_questions.py が作ったもの）
        mosu/ の特徴量の .h5（映像・音声・字幕。prepare_mosu.py と同じファイル）
出力:   outputs/features/{video_id}.npz（visual / audio / text、各 T×768、float16）
        すでにあるファイルは飛ばす

注意: 人手評価の問題に使う動画（学習から外した train の動画、test の動画）だけを書き出す。
      ここで書き出したものを、ベースモデルの学習データに混ぜないこと。
"""
import argparse, json, os, sys
import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.prepare_mosu import FEATURE_FILES  # 特徴量のファイル名は prepare_mosu.py と同じものを使う

MODS = ["visual", "audio", "text"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--mosu_dir", default="mosu")
    p.add_argument("--out", default="outputs/features")
    return p.parse_args()


def main():
    args = parse_args()
    vids = []
    for path in args.questions:
        with open(path, encoding="utf-8") as f:
            vids += [q["video_id"] for q in json.load(f)["questions"]]
    vids = sorted(set(vids))
    os.makedirs(args.out, exist_ok=True)
    todo = [v for v in vids if not os.path.exists(f"{args.out}/{v}.npz")]
    print(f"動画 {len(vids)}本（書き出すもの {len(todo)}本、すでにあるもの {len(vids) - len(todo)}本）")
    if not todo:
        return
    files = {}
    for m in MODS:
        path = f"{args.mosu_dir}/{FEATURE_FILES[m]}"
        if not os.path.exists(path):
            raise SystemExit(f"{path} がない（prepare_mosu.py と同じ場所に特徴量の .h5 が必要）")
        files[m] = h5py.File(path, "r")
    missing = []
    for i, v in enumerate(todo):
        if not all(v in files[m] for m in MODS):
            missing.append(v)
            continue
        feats = {m: np.asarray(files[m][v], dtype=np.float16) for m in MODS}
        T = min(len(x) for x in feats.values())  # 3つの長さがずれていたら短い方にそろえる
        np.savez_compressed(f"{args.out}/{v}.npz", **{m: x[:T] for m, x in feats.items()})
        print(f"{i + 1}/{len(todo)} {v}（{T}秒）", flush=True)
    for f in files.values():
        f.close()
    if missing:
        print(f"特徴量が見つからなかった動画 {len(missing)}本: {missing[:10]}")
    print(f"完了 → {args.out}/")


if __name__ == "__main__":
    main()
