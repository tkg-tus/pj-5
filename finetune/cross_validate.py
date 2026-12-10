"""
finetune/cross_validate.py ― 調整用と評価用の問題をまとめて、交差検証でファインチューニングの効果を測る

使い方（pj-5 の一番上で実行する）:
  python finetune/cross_validate.py \
      --questions questions_tune.json questions_eval.json \
      --votes "votes_tune_r*.csv" "votes_eval_r*.csv" \
      --models runs_x/gru_visual_seed0 runs_x/gru_audio_seed0 runs_x/transformer_text_seed0 \
      --l2sp 10 --name cv1
  動作確認だけなら --fake_votes 5（MoSu の gt_score から作った仮の票。本物の票は読まない）
  --split fixed を付けると、交差検証ではなく「調整用（tune）で学習し、評価用（eval）で評価する」を1回だけ行う
  （もともとの計画どおりの評価。採点のしかたと出力の形は交差検証と同じ）

やること:
  1. 問題をまとめる（問題番号は「tune:q01」「eval:q01」のように問題セットの名前を付けて区別する）
  2. 問題をチャンネル単位で --folds 個のグループに分ける（同じチャンネルの問題は必ず同じグループ）
  3. グループを1つずつテスト用にして、残りで学習する（finetune/train_head.py の★の関数をそのまま使う）
       ・学習用の中をさらに分けて、早期終了の確認用にする
       ・モダリティごとに、段階A（温度だけ）→ 段階B（最終層と温度）
  4. テスト用の問題を、「3つのモダリティを統合した選び方」で採点する（predict.py と同じ計算）
       1秒ごとのスコア → 動画ごとに0〜1にそろえる → 重み付き平均 → 候補の15秒平均 → 一番高い候補がモデルの1位
  5. 全部のテスト結果を合わせて、人の1位との一致率を出す（問題単位のブートストラップで95%区間）
       比べる相手：ランダム（0.333）、いつも MR1、ベースモデル（調整前）、調整後、人どうし（1人を外した多数決）

注意: --l2sp・--second_weight などの設定は、先に決めて固定すること（テスト用の結果を見て選び直さない）
出力: runs_ft/{--name}/cv_report.json（まとめ）, cv_questions.csv（問題ごとの結果）
"""
import argparse, copy, csv, glob, json, math, os, random, sys
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th  # ★1〜★5 と、モデル・票の読み込み

MODS = ["visual", "audio", "text"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--votes", nargs="*", default=[])
    p.add_argument("--fake_votes", type=int, default=0)  # 動作確認用：仮の票の人数（本物の票は読まない）
    p.add_argument("--fake_random", action="store_true")
    p.add_argument("--fake_tau", type=float, default=10.0)
    p.add_argument("--mosu_dir", default="mosu")
    p.add_argument("--features_dir", default="outputs/features")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--weights", nargs="*", default=[])  # 統合の重み（例：visual=2 audio=1 text=1）。指定なしなら全部1
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split", choices=["cv", "fixed"], default="cv")  # cv：交差検証、fixed：tune で学習して eval で評価
    p.add_argument("--train_set", default="tune")  # --split fixed で学習に使う問題セットの名前
    p.add_argument("--test_set", default="eval")  # --split fixed で評価に使う問題セットの名前
    p.add_argument("--val_frac", type=float, default=0.2)  # 学習用の中で、早期終了に使う確認用の割合
    p.add_argument("--second_weight", type=float, default=1.0)
    p.add_argument("--l2sp", type=float, default=10.0)
    p.add_argument("--tau_init", type=float, default=10.0)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="cv")
    p.add_argument("--out_root", default="runs_ft")
    return p.parse_args()


# ======================================================================
# データ
# ======================================================================
def load_all_questions(paths):
    """複数の問題ファイルをまとめる。key = 「問題セット名:問題番号」"""
    qs, clip = [], None
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        clip = clip or d["clip_sec"]
        if d["clip_sec"] != clip:
            raise SystemExit("問題ファイルごとに区間の長さが違う")
        for q in d["questions"]:
            qs.append({**q, "key": f"{d['set_id']}:{q['question_id']}", "set": d["set_id"]})
    return clip, qs


def load_all_votes(patterns, questions):
    """回答 CSV → [(問題の番号, 順位（候補の番号を1位から）, 評価者), ...]。set_id と問題番号で照らし合わせる"""
    index = {q["key"]: i for i, q in enumerate(questions)}
    slot_of = [{c["source"]: k for k, c in enumerate(q["candidates"])} for q in questions]
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("--votes の CSV が見つからない")
    groups = defaultdict(list)
    for p in paths:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("status", "answered") != "answered":
                    continue
                key = f"{r['set_id']}:{r['question_id']}"
                if key not in index:  # 答え直し用のセット（tune_redo など）は元のセットとして扱う
                    key = f"{r['set_id'].split('_')[0]}:{r['question_id']}"
                if key in index:
                    groups[(r["rater_id"], key)].append(r)
    votes = []
    for (rater, key), rows in groups.items():
        if sorted(int(r["rank"]) for r in rows) != [1, 2, 3]:
            print(f"  順位がそろっていないので使わない: {rater} {key}")
            continue
        i = index[key]
        rows = sorted(rows, key=lambda r: int(r["rank"]))
        votes.append((i, [slot_of[i][r["source"]] for r in rows], rater))
    print(f"回答ファイル {len(paths)}個、答え {len(votes)}個、評価者 {len({v[2] for v in votes})}人")
    return votes


def make_folds(questions, k, seed):
    """チャンネル単位で k 個に分ける。問題の多いチャンネルから順に、いちばん問題の少ないグループへ入れる"""
    groups = defaultdict(list)
    for i, q in enumerate(questions):
        groups[q.get("channel") or q["video_id"]].append(i)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda n: -len(groups[n]))
    folds = [[] for _ in range(k)]
    for n in names:
        min(folds, key=len).extend(groups[n])
    return [sorted(f) for f in folds]


def full_hidden(model, modality, questions, features_dir):
    """問題ごとに、動画全体の H（T×128）を作る。本体は固定なので1回だけ"""
    out = []
    with torch.no_grad():
        for q in questions:
            path = os.path.join(features_dir, f"{q['video_id']}.npz")
            if not os.path.exists(path):
                raise SystemExit(f"{path} がない（tools/export_features.py で問題の動画の特徴量を書き出すこと）")
            X = torch.from_numpy(np.load(path)[modality].astype(np.float32)).unsqueeze(0)
            out.append(model.encode(X, torch.ones(1, X.shape[1], dtype=torch.bool))[0])
    return out


def cand_mean(H, q, clip):
    return torch.stack([H[c["start_sec"]:c["start_sec"] + clip].mean(0) for c in q["candidates"]])


# ======================================================================
# 採点（predict.py と同じ選び方）
# ======================================================================
def norm01(s):
    w = s.max() - s.min()
    return (s - s.min()) / w if w > 1e-12 else np.zeros_like(s)


def model_choice(heads, Hs, q, clip, weights):
    """3つのモダリティを統合して、候補のうち一番高いものの番号を返す"""
    fused = None
    total = sum(weights[m] for m in heads)
    T = min(len(Hs[m]) for m in heads)
    with torch.no_grad():
        for m, head in heads.items():
            s = norm01(head(Hs[m][:T]).squeeze(-1).numpy().astype(np.float64))
            fused = weights[m] * s if fused is None else fused + weights[m] * s
    fused = fused / total
    means = [fused[c["start_sec"]:c["start_sec"] + clip].mean() for c in q["candidates"]]
    return int(np.argmax(means))


def majority_share(tops, choice):
    """choice が多数決の1位と一致する度合い（同点なら按分）"""
    c = Counter(tops)
    m = max(c.values())
    win = [k for k, v in c.items() if v == m]
    return (choice in win) / len(win)


# ======================================================================
# 本体
# ======================================================================
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    clip, questions = load_all_questions(args.questions)
    if args.fake_votes:
        fv = th.make_fake_votes(questions, clip, args.fake_votes, args.fake_tau, args.fake_random,
                                args.mosu_dir, random.Random(args.seed))
        votes = [(i, o, f"fake{n % args.fake_votes}") for n, (i, o) in enumerate(fv)]
        print(f"仮の票（{'ランダム' if args.fake_random else 'gt_score'}）：答え {len(votes)}個")
    else:
        votes = load_all_votes(args.votes, questions)
    by_q = defaultdict(list)
    for i, o, r in votes:
        by_q[i].append((o, r))
    used = sorted(by_q)
    print(f"問題 {len(questions)}問（答えがある問題 {len(used)}問）："
          + "、".join(f"{s} {sum(questions[i]['set'] == s for i in used)}問" for s in sorted({q['set'] for q in questions})))

    if args.split == "fixed":
        folds = [[i for i in used if questions[i]["set"] == args.test_set]]
        train_only = [i for i in used if questions[i]["set"] == args.train_set]
        if not folds[0] or not train_only:
            raise SystemExit(f"--split fixed：学習用（{args.train_set}）か評価用（{args.test_set}）の問題がない")
        used = sorted(train_only + folds[0])  # どちらでもない問題セットは使わない
        print(f"調整用（{args.train_set}）{len(train_only)}問で学習し、評価用（{args.test_set}）{len(folds[0])}問で評価する")
    else:
        folds = make_folds([questions[i] for i in used], args.folds, args.seed)
        folds = [[used[j] for j in f] for f in folds]
    for k, f in enumerate(folds):
        print(f"  グループ{k + 1}: {len(f)}問 " + str(dict(Counter(questions[i]['genre'] for i in f))))

    models = dict(th.load_base_model(d) for d in args.models)
    weights = {m: 1.0 for m in models}
    for w in args.weights:
        m, v = w.split("=")
        weights[m] = float(v)
    Hs = {m: full_hidden(model, m, questions, args.features_dir) for m, model in models.items()}
    Hc = {m: torch.stack([cand_mean(Hs[m][i], q, clip) for i, q in enumerate(questions)]) for m in models}
    base_heads = {m: copy.deepcopy(model.head) for m, model in models.items()}

    records = []  # 問題ごとの結果
    fold_report = []
    for k, test in enumerate(folds):
        test_set = set(test)
        train_q = [i for i in used if i not in test_set]
        # 学習用の中を、動画単位で「学習」と「早期終了の確認用」に分ける
        sub_qs = [questions[i] for i in train_q]
        sub_votes = [(train_q.index(i), o) for i, o, _ in votes if i in set(train_q)]
        tr_v, va_v = th.split_by_video(sub_qs, sub_votes, args.val_frac, args.seed + k)
        heads_ft, taus = {}, {}
        for m, model in models.items():
            Hc_sub = Hc[m][train_q]
            train, val = th.to_data(Hc_sub, tr_v), th.to_data(Hc_sub, va_v)
            head = copy.deepcopy(base_heads[m])
            init_weight = head.weight.detach().clone()
            head.bias.requires_grad_(False)
            log_tau = nn.Parameter(torch.tensor(math.log(args.tau_init)))
            head.weight.requires_grad_(False)
            th.fit(head, log_tau, torch.optim.Adam([log_tau], lr=args.lr), train, val, init_weight, args)
            head.weight.requires_grad_(True)
            th.fit(head, log_tau, torch.optim.Adam([head.weight, log_tau], lr=args.lr), train, val, init_weight, args)
            heads_ft[m], taus[m] = head, log_tau.exp().item()

        fr = defaultdict(list)
        for i in test:
            q = questions[i]
            Hq = {m: Hs[m][i] for m in models}
            choice = {"base": model_choice(base_heads, Hq, q, clip, weights),
                      "finetuned": model_choice(heads_ft, Hq, q, clip, weights),
                      "always_MR1": next(j for j, c in enumerate(q["candidates"]) if c["source"] == "MR1")}
            answers = by_q[i]
            tops = [o[0] for o, _ in answers]
            rec = {"key": q["key"], "set": q["set"], "genre": q["genre"], "video_id": q["video_id"], "fold": k + 1,
                   "n_raters": len(answers)}
            for name, ch in choice.items():
                rec[f"{name}_choice"] = q["candidates"][ch]["source"]
                rec[f"{name}_agree"] = float(np.mean([t == ch for t in tops]))  # 人の1位と一致した割合
                rec[f"{name}_majority"] = majority_share(tops, ch)  # 多数決の1位と一致したか
                fr[name].append(rec[f"{name}_agree"])
            # 人どうし：1人を外して残りの多数決と比べる（2人以上残る問題だけ）
            if len(tops) >= 3:
                rec["human_loo"] = float(np.mean([majority_share(tops[:j] + tops[j + 1:], tops[j]) for j in range(len(tops))]))
                fr["human_loo"].append(rec["human_loo"])
            records.append(rec)
        fold_report.append({"fold": k + 1, "n_questions": len(test), "tau": taus,
                            **{n: float(np.mean(v)) for n, v in fr.items()}})
        print(f"グループ{k + 1}: " + "  ".join(f"{n} {np.mean(v):.2f}" for n, v in fr.items()))

    # まとめ：問題単位のブートストラップ
    rng = np.random.default_rng(args.seed)
    names = ["random", "always_MR1", "base", "finetuned", "human_loo"]
    summary = {}
    for n in names:
        if n == "random":
            summary[n] = {"mean": 1 / 3}
            continue
        col = "human_loo" if n == "human_loo" else f"{n}_agree"
        vals = np.array([r[col] for r in records if col in r])
        bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(args.bootstrap)]
        summary[n] = {"mean": float(vals.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "n_questions": int(len(vals))}
    diff = np.array([r["finetuned_agree"] - r["base_agree"] for r in records])
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(args.bootstrap)]
    summary["finetuned_minus_base"] = {"mean": float(diff.mean()),
                                       "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    by_set = {s: {n: float(np.mean([r[f"{n}_agree"] for r in records if r["set"] == s]))
                  for n in ["always_MR1", "base", "finetuned"]} for s in sorted({r["set"] for r in records})}

    print("\n===== 人の1位との一致率（テスト用の問題すべて、95%区間は問題単位のブートストラップ） =====")
    label = {"random": "ランダム", "always_MR1": "いつも MR1", "base": "ベースモデル（調整前）",
             "finetuned": "調整後", "human_loo": "人どうし（1人を外した多数決）"}
    for n in names:
        s = summary[n]
        ci = f"（{s['ci95'][0]:.2f}〜{s['ci95'][1]:.2f}）" if "ci95" in s else ""
        print(f"  {label[n]:24s} {s['mean']:.3f} {ci}")
    d = summary["finetuned_minus_base"]
    print(f"  調整後 − ベースモデル      {d['mean']:+.3f}（{d['ci95'][0]:+.2f}〜{d['ci95'][1]:+.2f}）")
    print("  元の問題セット別:", {s: {k: round(v, 2) for k, v in x.items()} for s, x in by_set.items()})

    out = os.path.join(args.out_root, args.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cv_report.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "by_set": by_set, "folds": fold_report, "args": vars(args)},
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "cv_questions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cols = sorted({k for r in records for k in r}, key=lambda c: list(records[0]).index(c) if c in records[0] else 99)
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(records)
    print(f"→ {out}/cv_report.json, cv_questions.csv")


if __name__ == "__main__":
    main()
