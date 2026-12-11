"""
predict.py ― 動画1本から、切り抜く区間（1つ）を決めて、フロントエンド用の JSON を書き出す

使い方（pj-5 の一番上で実行する）:
  python highlight/predict.py --check
      関数が正しく動くかを、小さな例で確かめる（モデルもデータも要らない）

  1) 特徴量の変換（重いので、先に tmux の中で回しておく）
     python tools/pj5_evaluation.py extract --video videos/demo.mp4 --out outputs/features/demo.npz
  2) 予測（軽い。調整前と調整後を1回で出す）
     python highlight/predict.py --features outputs/features/demo.npz --video_id demo \
         --video_file videos/demo.mp4 \
         --models （visual のフォルダ） （audio のフォルダ） （text のフォルダ） \
         --ft runs_ft/final/head_ft.pt
     → outputs/results/demo__base.json と demo__ft.json
     YouTube の動画なら --video_file の代わりに --youtube_id を渡す

  1) と 2) をまとめて回すこともできる（--features の代わりに --video）:
     python highlight/predict.py --video videos/demo.mp4 --video_id demo --models ... --ft ...

流れ:
  動画 → 特徴量に変換（tools/pj5_evaluation.py extract）→ npz（visual / audio / text、各 T×768）
       → ベースモデルの本体 encode（T×128）
       → 最終層 head（調整前 / 調整後）→ 1秒ごとのスコア    scores_from_hidden
       → モダリティごとに0〜1にそろえる                        normalize
       → モダリティの統合（重み付き平均）                      fuse
       → 15秒ごとの平均                                        window_means
       → 一番高い区間を1つ選ぶ                                 select_clip
       → JSON に書き出す
  選び方は、評価（finetune/cross_validate.py の model_choice）と同じ。
"""
import argparse, importlib, json, os, subprocess, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # pj-5 の一番上（systems/ を読むため）。highlight/ に置いて動かす前提

MODS = ["visual", "audio", "text"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")  # ★の関数のテストだけ行う
    p.add_argument("--video", default=None)  # 動画ファイル（変換から行うとき）
    p.add_argument("--features", default=None)  # 特徴量の npz（変換済みのとき）
    p.add_argument("--save_features", default="outputs/features")  # 変換した特徴量の保存先
    p.add_argument("--extractor", default="tools/pj5_evaluation.py")  # 特徴量変換のスクリプト（評価統合の担当）
    p.add_argument("--subtitles", default=None)  # 英語字幕（SRT/VTT/JSON）。なければ変換側で Whisper 翻訳
    p.add_argument("--video_id", default=None)
    p.add_argument("--youtube_id", default="")  # YouTube 以外の動画は空
    p.add_argument("--video_file", default=None)  # フロントエンドに渡す動画ファイルの場所（渡す zip やフォルダの中での相対パス）。指定なしなら videos/{--video のファイル名}
    p.add_argument("--models", nargs="*", default=[])  # ベースモデルのフォルダ（runs_.../{system}_{modality}_seed{n}）。モダリティごとに1つ
    p.add_argument("--ft", default=None)  # 調整後の最終層（head_ft.pt）。指定すると調整前と調整後の両方を書き出す
    p.add_argument("--weights", nargs="*", default=[])  # モダリティの重み（例：visual=2 audio=1 text=1）。指定なしなら全部1
    p.add_argument("--clip_sec", type=int, default=15)
    p.add_argument("--out_dir", default="outputs/results")
    return p.parse_args()


# ======================================================================
# 特徴量の変換（評価統合の担当のスクリプトを呼ぶ）
# ======================================================================
def extract_features(args):
    """動画 → npz（--save_features/{video_id}.npz）を作り、その場所を返す。重いので GPU のある所で回す"""
    out = os.path.join(args.save_features, f"{args.video_id}.npz")
    cmd = [sys.executable, args.extractor, "extract", "--video", args.video, "--out", out]
    if args.subtitles:
        cmd += ["--subtitles", args.subtitles]
    print("特徴量の変換:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out


def load_features(path):
    d = np.load(path)
    feats = {m: d[m].astype(np.float32) for m in MODS if m in d}
    if not feats:
        raise SystemExit(f"{path} に {MODS} のどれも入っていない。中のキー: {list(d.keys())}")
    return feats


# ======================================================================
# ベースモデル（学習の担当）
#   systems/{system}.py の build_model(768) が、次の2つを持つモデルを返すこと
#     encode(X, M): X (1, T, 768), M (1, T) bool → (1, T, 128)
#     head: nn.Linear(128, 1)（後ろに関数なし）
# ======================================================================
def load_base_model(run_dir):
    """runs_.../{system}_{modality}_seed{n} から、(modality, モデル) を返す"""
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        a = json.load(f)["args"]
    system = importlib.import_module(f"systems.{a['system']}")
    model = system.build_model(768)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=True))
    model.eval()
    model.system_name = a["system"]  # 結果の JSON に書く名前
    if not (hasattr(model, "encode") and hasattr(model, "head")):
        raise SystemExit(f"{a['system']} のモデルに encode と head がない（受け渡しの形に合わせてもらう必要がある）")
    return a["modality"], model


def load_ft_heads(path, models):
    """head_ft.pt の最終層の重みで、各モダリティの head を差し替える

    head_ft.pt の形（ファインチューニングで保存するときもこの形にする）:
      {"visual": {"head": head.state_dict(), "log_tau": 温度}, "audio": {...}, "text": {...}}
    温度は区間を選ぶのには使わない（順番を変えないので）。ここでは読み飛ばす。
    """
    ft = torch.load(path, map_location="cpu", weights_only=True)
    for m, model in models.items():
        if m not in ft:
            raise SystemExit(f"{path} に {m} の最終層がない。入っているもの: {list(ft.keys())}")
        model.head.load_state_dict(ft[m]["head"])


def hidden(model, feat):
    """本体（encode）を通して、(T, 128) を返す。本体は固定なので勾配は要らない"""
    with torch.no_grad():
        X = torch.from_numpy(feat).unsqueeze(0)  # (1, T, 768)
        M = torch.ones(1, X.shape[1], dtype=torch.bool)  # 予測では詰め物がないので全部 True
        return model.encode(X, M)[0]  # (T, 128)


# ======================================================================
# 区間の選び方
# ======================================================================
def scores_from_hidden(head, H):
    """★1 最終層を通して、1秒ごとのスコアを出す

    head: nn.Linear(128, 1)   H: torch.Tensor (T, 128)
    戻り値: np.ndarray (T,)

    ヒント: head(H) の形は (T, 1)。1秒に1つの数にしたい。勾配は要らない（torch.no_grad()）
    """
    with torch.no_grad():
        return head(H).squeeze(-1).numpy().astype(np.float64)


def normalize(s):
    """★2 1本の動画の中で、スコアを0〜1にそろえる（最小が0、最大が1）

    s: np.ndarray (T,)   戻り値: np.ndarray (T,)

    ヒント: 全部同じ値（最大 − 最小 がほぼ0）のときに、0で割らないようにする。そのときは全部0を返す
    """
    w = s.max() - s.min()
    return (s - s.min()) / w if w > 1e-12 else np.zeros_like(s, dtype=np.float64)


def fuse(scores, weights):
    """★3 モダリティごとのスコアを1つにまとめる

    scores: {"visual": (T,), "audio": (T,), ...}   weights: {"visual": 1.0, ...}
    戻り値: np.ndarray (T,)

    ヒント: モダリティごとにスコアの大きさがそろっていないので、先に★2で0〜1にそろえてから、重み付きで平均する
    （重み付き平均 = 重み×値 の合計 ÷ 重みの合計）
    注意: 最終評価で「調整後のモデルがどの候補を選ぶか」を計算するときも、これと同じ統合のしかたを使うこと
    """
    total = sum(weights[m] for m in scores)
    return sum(weights[m] * normalize(s) for m, s in scores.items()) / total


def window_means(s, clip_sec):
    """★4 あらゆる開始秒について、そこから clip_sec 秒の平均を出す

    s: np.ndarray (T,)   戻り値: np.ndarray (T - clip_sec + 1,)
    戻り値の i 番目 = s[i] 〜 s[i + clip_sec - 1] の平均

    ヒント: for 文で書いてよい。速くしたければ「累積和」を調べてみる
    """
    c = np.concatenate([[0.0], np.cumsum(s)])  # c[i] = s[0] 〜 s[i-1] の合計
    return (c[clip_sec:] - c[:-clip_sec]) / clip_sec


def select_clip(means, clip_sec):
    """★5 平均が一番高い区間を1つ選ぶ

    means: ★4 の戻り値   戻り値: {"rank": 1, "start_sec": int, "end_sec": int, "score": float}
    end_sec = start_sec + clip_sec（end_sec の秒は区間に含まない）

    ヒント: 同じ値が複数あるときは、開始が早い方を選ぶ（np.argmax がどちらを返すか調べてみる）
    """
    i = int(np.argmax(means))  # 同じ値なら最初（開始が早い方）を返す
    return {"rank": 1, "start_sec": i, "end_sec": i + clip_sec, "score": float(means[i])}


# ======================================================================
# テスト（python highlight/predict.py --check）
# ======================================================================
def check():
    import torch.nn as nn
    results = []

    def run(name, fn):
        try:
            fn()
            results.append((name, "OK", ""))
        except NotImplementedError:
            results.append((name, "まだ", ""))
        except Exception as e:
            results.append((name, "NG", f"{type(e).__name__}: {e}"))

    def t1():
        head = nn.Linear(2, 1)
        with torch.no_grad():
            head.weight[:] = torch.tensor([[2.0, 3.0]]); head.bias[:] = 1.0
        out = scores_from_hidden(head, torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        assert isinstance(out, np.ndarray), f"np.ndarray を返すこと（今は {type(out).__name__}）"
        assert out.shape == (3,), f"形は (3,) のはず（今は {out.shape}）"
        assert np.allclose(out, [3, 4, 6]), f"[3, 4, 6] のはず（今は {out}）"

    def t2():
        assert np.allclose(normalize(np.array([2.0, 4.0, 6.0])), [0, 0.5, 1]), "[2,4,6] → [0,0.5,1] のはず"
        assert np.allclose(normalize(np.array([-1.0, 1.0])), [0, 1]), "負の値があっても [0,1] になるはず"
        out = normalize(np.array([5.0, 5.0, 5.0]))
        assert np.all(np.isfinite(out)) and np.allclose(out, 0), f"全部同じ値なら全部0のはず（今は {out}）"

    def t3():
        out = fuse({"a": np.array([0.0, 10.0]), "b": np.array([1.0, 0.0])}, {"a": 3.0, "b": 1.0})
        assert np.allclose(out, [0.25, 0.75]), f"[0.25, 0.75] のはず（今は {out}）"

    def t4():
        out = window_means(np.array([1.0, 2.0, 3.0, 4.0]), 2)
        assert np.allclose(out, [1.5, 2.5, 3.5]), f"[1.5, 2.5, 3.5] のはず（今は {out}）"
        assert len(window_means(np.arange(20.0), 15)) == 6, "20秒・15秒の区間なら、開始秒は6通りのはず"

    def t5():
        c = select_clip(np.array([0.2, 0.9, 0.9, 0.1]), 15)
        assert c["start_sec"] == 1, f"同じ値なら開始が早い方（1）のはず（今は {c['start_sec']}）"
        assert c["end_sec"] == 16 and c["rank"] == 1, f"end_sec = 1 + 15 = 16、rank = 1 のはず（今は {c}）"
        assert abs(c["score"] - 0.9) < 1e-9, "score は選んだ区間の平均（0.9）のはず"
        assert isinstance(c["start_sec"], int), "start_sec は int にする（JSON に書けるように）"

    for name, fn in [("★1 scores_from_hidden", t1), ("★2 normalize", t2), ("★3 fuse", t3),
                     ("★4 window_means", t4), ("★5 select_clip", t5)]:
        run(name, fn)
    for name, status, msg in results:
        print(f"{status:3s} {name}  {msg}")


# ======================================================================
# 全体の流れ
# ======================================================================
def predict_one(models, Hs, weights, T, clip_sec):
    """モデル（最終層つき）と本体の出力 H から、統合スコアと区間を出す"""
    scores = {m: scores_from_hidden(model.head, Hs[m]) for m, model in models.items()}
    fused = fuse(scores, {m: weights[m] for m in models})
    return fused, select_clip(window_means(fused, clip_sec), clip_sec)


def main():
    args = parse_args()
    if args.check:
        return check()
    if not args.video_id or not args.models:
        raise SystemExit("--video_id と --models が必要")

    if args.features:
        feats = load_features(args.features)
    elif args.video:
        feats = load_features(extract_features(args))
    else:
        raise SystemExit("--features か --video のどちらかが必要")

    models = dict(load_base_model(d) for d in args.models)
    weights = {m: 1.0 for m in models}
    for w in args.weights:
        m, v = w.split("=")
        weights[m] = float(v)
    missing = [m for m in models if m not in feats]
    if missing:
        raise SystemExit(f"特徴量に {missing} がない")
    T = min(len(feats[m]) for m in models)
    if T < args.clip_sec:
        raise SystemExit(f"動画が {args.clip_sec} 秒より短い（{T}秒）")
    Hs = {m: hidden(model, feats[m][:T]) for m, model in models.items()}  # 本体は固定なので1回だけ

    runs = [("base", False)]
    if args.ft:
        runs.append(("ft", True))
    os.makedirs(args.out_dir, exist_ok=True)
    for tag, finetuned in runs:
        if finetuned:
            load_ft_heads(args.ft, models)
        fused, clip = predict_one(models, Hs, weights, T, args.clip_sec)
        out = {
            "video_id": args.video_id, "youtube_id": args.youtube_id,
            "video_file": args.video_file or (f"videos/{os.path.basename(args.video)}" if args.video else ""),
            "duration_sec": int(T),
            "model": {"name": "+".join(f"{model.system_name}({m})" for m, model in models.items()),
                      "finetuned": finetuned, "modalities": list(models)},
            "clip_sec": args.clip_sec,
            "scores": [round(float(x), 4) for x in normalize(fused)],
            "clips": [clip],
        }
        path = os.path.join(args.out_dir, f"{args.video_id}__{tag}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print(f"{'調整後' if finetuned else '調整前'}：区間 {clip['start_sec']}〜{clip['end_sec']}秒"
              f"（スコア {clip['score']:.3f}）→ {path}")


if __name__ == "__main__":
    main()
