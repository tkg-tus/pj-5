"""
finetune/fake_test.py ― 本物のデータもモデルも使わずに、train_head.py の学習を最後まで試す

使い方（pj-5 の一番上で）: python finetune/fake_test.py
        python finetune/fake_test.py --l2sp 0.1   （後ろに付けた設定は train_head.py にそのまま渡す）
必要なもの: torch, numpy, h5py（★1〜★5 を書いた finetune/train_head.py）

作る仮のデータ:
  ・動画 80本（各150秒）、モダリティ1つ（visual）。特徴量は乱数
  ・仮のベースモデル：本体は決まった乱数の変換（固定）、最終層は「本当の好み」の向きを少しずらしたもの
  ・「本当の好み」の向きで計算したスコアを gt_score にして、そこから仮の票（5人分）を作る
  → ベースモデルは最初から少し当たり、最終層を調整するともっと当たるはず
  → ランダムな票では、調整しても当たるようにならないはず
"""
import os, sys, tempfile, json
import numpy as np
import torch
import torch.nn as nn
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th

T, N_VIDEOS, CLIP = 150, 80, 15
rng = np.random.default_rng(0)
torch.manual_seed(0)
P = torch.randn(768, 128) / 768 ** 0.5  # 仮の本体の変換（固定）
w_true = torch.randn(128)  # 本当の好みの向き
w_base = w_true + 1.2 * torch.randn(128)  # ベースモデルの最終層：本当の向きから少しずれている


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(128, 1)
        with torch.no_grad():
            self.head.weight[:] = w_base / w_base.norm(); self.head.bias.zero_()

    def encode(self, X, M):
        return torch.tanh(X @ P)


def fake_load_base_model(run_dir):
    return "visual", FakeModel()


def build(root):
    os.makedirs(f"{root}/features", exist_ok=True)
    qs = []
    with h5py.File(f"{root}/mosu_gt.h5", "w") as gt:
        for i in range(N_VIDEOS):
            vid = f"V{i:02d}"
            X = rng.normal(size=(T, 768)).astype(np.float32)
            np.savez_compressed(f"{root}/features/{vid}.npz", visual=X.astype(np.float16))
            s = (torch.tanh(torch.from_numpy(X) @ P) @ w_true).numpy()
            gt.create_group(vid).create_dataset("gt_score", data=(s - s.min()) / (s.max() - s.min()))
            starts = rng.choice(np.arange(0, T - CLIP - 1, 45), 3, replace=False)
            qs.append({"question_id": f"q{i + 1:02d}", "video_id": vid, "youtube_id": "", "title": "", "genre": "x",
                       "split": "holdout", "channel": "",
                       "candidates": [{"source": src, "start_sec": int(st)} for src, st in zip(["MR1", "MR2", "R"], starts)]})
    with open(f"{root}/questions.json", "w", encoding="utf-8") as f:
        json.dump({"set_id": "fake", "clip_sec": CLIP, "gap_sec": 30, "questions": qs}, f)


def run(root, name, extra):
    extra = extra + USER_ARGS
    sys.argv = ["train_head.py", "--questions", f"{root}/questions.json", "--fake_votes", "5", "--fake_tau", "30",
                "--mosu_dir", root, "--features_dir", f"{root}/features", "--models", "fake",
                "--out_root", f"{root}/runs_ft", "--name", name] + extra
    print(f"\n===== {name} =====")
    th.main()
    with open(f"{root}/runs_ft/{name}/report.json", encoding="utf-8") as f:
        return json.load(f)


USER_ARGS = []


def main():
    USER_ARGS.extend(sys.argv[1:])
    th.load_base_model = fake_load_base_model  # 本物のモデルの代わりに仮のモデルを使う
    with tempfile.TemporaryDirectory() as root:
        build(root)
        good = run(root, "仮の票（本当の好みから作った票）", [])
        rand = run(root, "ランダムな票", ["--fake_random"])
    print("\n===== 判定 =====")
    g, r = good["modalities"]["visual"], rand["modalities"]["visual"]
    checks = [
        ("本当の好みの票：段階A（温度だけ）で、ランダム（0.333）より当たる", g["A_temperature_only"]["val_top1"] > 0.40),
        ("本当の好みの票：段階B（最終層も）で、確認用の損失が段階A より下がる",
         g["B_head_and_temperature"]["val_loss"] < g["A_temperature_only"]["val_loss"]),
        ("ランダムな票：段階B の1位一致が 0.333 から大きく離れない", abs(r["B_head_and_temperature"]["val_top1"] - 0.333) < 0.15),
    ]
    for text, ok in checks:
        print(f"{'OK' if ok else 'NG'}  {text}")


if __name__ == "__main__":
    main()
