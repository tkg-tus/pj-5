"""
finetune/train_head.py ― 人手評価の順位（票）で、ベースモデルの最終層と温度を調整する

使い方（pj-5 の一番上で実行する）:
  python finetune/train_head.py --check
      ★の関数が正しく書けているかを、小さな例で確かめる（モデルもデータも要らない）
  python finetune/train_head.py --questions questions_tune.json --fake_votes 5 \
      --features_dir outputs/features \
      --models runs_game/gru_visual_seed0 runs_game/gru_audio_seed0 runs_game/gru_text_seed0
      MoSu の gt_score から作った「仮の票」（1問につき5人分）で、仕組みが動くかを確かめる
  （同じ）--fake_votes 5 --fake_random
      ランダムな仮の票。学習に使っていない問題で良くなってしまったら、どこかがおかしい
  （同じ）--votes votes_tune_r1.csv votes_tune_r2.csv ...
      本物の票で学習する
  python finetune/train_head.py --questions questions_tune.json questions_eval.json --votes "votes_*.csv" \
      --l2sp 10 --val_frac 0.2 --name final --models ...
      tune と eval の全問題で学習する（デモ用。設定は交差検証の主な結果と同じ）
  → runs_ft/{--name}/head_ft.pt（predict.py の --ft で読む形）と report.json

入力:
  --questions   make_questions.py が作った問題ファイル（候補は MR1, MR2, R の順に並んでいる）
  --votes       回答ページの CSV（rank 1〜3。status=skipped の問題は使わない）
  --features_dir {video_id}.npz（visual / audio / text、各 T×768）。問題に使う動画の分が必要
  --models      ベースモデルのフォルダ（モダリティごとに1つ。encode と head に分かれていること）

流れ（モダリティごとに別々に調整する）:
  1. 候補ごとに、15秒分の H（本体の出力、128次元）の平均を作る（本体は固定なので最初に1回だけ）
  2. 段階A：最終層は固定、温度だけを学習する  → ベースモデルがもともと人とどれくらい合っているか
  3. 段階B：最終層の重みと温度を学習する      → 調整の効果（A との差）
  4. 確認用の問題（動画単位で分けたもの）で、損失と1位の一致率を見る

★ = 自分で書く所。書けたら python finetune/train_head.py --check で確かめる。
"""
import argparse, copy, csv, glob, importlib, json, math, os, random, sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # pj-5 の一番上（systems/ を読むため）
MODS = ["visual", "audio", "text"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--questions", nargs="*", default=[])  # 問題ファイル（複数可。例：questions_tune.json questions_eval.json）
    p.add_argument("--votes", nargs="*", default=[])
    p.add_argument("--fake_votes", type=int, default=0)  # 仮の票の人数（1問あたり）。0なら本物の票を使う
    p.add_argument("--fake_random", action="store_true")  # 仮の票を、gt_score と関係ないランダムな順位にする
    p.add_argument("--fake_tau", type=float, default=10.0)  # 仮の票の「言い切り方」（大きいほど全員が gt の順に並べる）
    p.add_argument("--mosu_dir", default="mosu")  # 仮の票で gt_score を読む場所
    p.add_argument("--features_dir", default="outputs/features")
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--val_frac", type=float, default=0.25)  # 確認用にする動画の割合
    p.add_argument("--second_weight", type=float, default=1.0)  # Plackett–Luce の2段目（2位の選び方）の重み
    p.add_argument("--l2sp", type=float, default=1.0)  # 最終層を元の重みに近づける罰の強さ
    p.add_argument("--tau_init", type=float, default=10.0)  # 温度の初期値
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="v1")
    p.add_argument("--out_root", default="runs_ft")
    return p.parse_args()


# ======================================================================
# ★ ここから自分で書く所
#   Hc:     (問題の数, 3, 128)  候補ごとの、15秒分の H の平均
#   orders: (順位の数, 3)        1人の答え。候補の番号を 1位, 2位, 3位 の順に並べたもの（例：[1, 0, 2] = B→A→C）
#   q_idx:  (順位の数,)          その答えがどの問題のものか（Hc の何番目か）
# ======================================================================
def candidate_scores(head, Hc):
    """★1 候補ごとの点数を出す

    head: nn.Linear(128, 1)（後ろに関数なし）   Hc: (Q, 3, 128)
    戻り値: (Q, 3) の torch.Tensor。勾配が流れるようにすること（torch.no_grad() を使わない）

    ヒント: 最終層は「最後の次元」にかかる。(Q, 3, 1) になったものを (Q, 3) にする
    """

    return head(Hc).squeeze(-1)

def pl_log_prob(scores, tau, orders, second_weight=1.0):
    """★2 Plackett–Luce で、それぞれの答え（順位）の log 確率を出す

    scores: (N, 3)  各答えに対応する問題の、候補の点数（★1 の結果を q_idx で並べ替えたもの）
    tau:    温度（正の数のスカラーの Tensor）。点数に掛けてから使う
    orders: (N, 3)  long。候補の番号を 1位, 2位, 3位 の順に並べたもの
    戻り値: (N,) = log P(3つから1位を選ぶ) + second_weight × log P(残り2つから2位を選ぶ)

    ヒント:
      ・まず z = tau × scores
      ・1段目: 1位の候補の z を取り出す（torch.gather）→ 3つ全部での log-sum-exp を引く
      ・2段目: 2位と3位の候補の z を取り出す → 2位の z から、その2つでの log-sum-exp を引く
      ・e の大きな累乗はあふれるので、log(exp(...)) を自分で書かず torch.logsumexp を使う
    """

    z = tau * scores
    f = torch.gather(z,1,orders[:,0].unsqueeze(-1))
    fp = f.squeeze(-1) - torch.logsumexp(z,dim = 1)
    second_z = torch.gather(z,1,orders[:,1:])
    s = torch.gather(z,1,orders[:,1].unsqueeze(-1))
    sp = s.squeeze(-1) - torch.logsumexp(second_z,dim = 1)

    return fp + second_weight * sp


def l2sp_penalty(head, init_weight):
    """★3 最終層の重みが、元の重み（ベースモデルの重み）からどれだけ離れたか

    head: nn.Linear(128, 1)   init_weight: 元の head.weight（(1, 128) の Tensor、勾配なし）
    戻り値: スカラーの Tensor = Σ (今の重み − 元の重み)²

    ヒント: バイアスは入れない（全候補に同じだけ足されるので、確率に効かない）
    """

    return torch.sum((head.weight - init_weight) ** 2)


def step(head, log_tau, opt, data, init_weight, args):
    """★4 1回分の更新（全部の答えを1度に使う）

    data: {"Hc": (Q, 3, 128), "q_idx": (N,), "orders": (N, 3), "w": (N,)}  w = 答えごとの重み（今は全部1）
    損失 = −(w × log 確率) の合計 ÷ w の合計  ＋  args.l2sp × ★3
    戻り値: 損失（float）。更新する「前」の値

    ヒント:
      ・温度 = log_tau.exp()（log の形で持っているので、正の数に戻す）
      ・★1 で (Q, 3) を出し、q_idx で各答えの行を取り出してから ★2 に渡す
      ・opt.zero_grad() → loss.backward() → opt.step()
      ・float にするときは loss.item()
      ・最終層を固定する段階A でも、この関数はそのまま使える（固定かどうかは opt に入れたパラメータで決まる）
    """

    scores = candidate_scores(head,data["Hc"])[data["q_idx"]]
    p = pl_log_prob(scores,log_tau.exp(),data["orders"],args.second_weight)
    loss = - torch.sum(data["w"] * p) /  torch.sum(data["w"]) + args.l2sp * l2sp_penalty(head,init_weight)
    ans = loss.item()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return ans



def fit(head, log_tau, opt, train, val, init_weight, args):
    """★5 学習の繰り返し（早期終了つき）

    1エポック = step() を1回。毎エポックのあとに evaluate(head, log_tau, val, args) で確認用の損失を見る
    確認用の損失が一番小さかったときの head の重みと log_tau を覚えておき、
    args.patience エポック続けて更新されなかったら止める。最後に、その一番良かった状態に戻す
    戻り値: [(エポック, 学習用の損失, 確認用の損失), ...]

    ヒント:
      ・重みの保存: copy.deepcopy(head.state_dict())、log_tau.detach().clone()
      ・戻すとき: head.load_state_dict(...)、log_tau の中身は with torch.no_grad(): log_tau.copy_(...)
      ・最大 args.epochs エポック
    """

    count = 0
    best = sys.float_info.max
    ans = list()
    for i in range(args.epochs):
        tloss = step(head,log_tau,opt,train,init_weight,args)
        closs = evaluate(head,log_tau,val,args)[0]
        ans.append((i,tloss,closs))
        if closs < best:
            best = closs
            count = 0
            mw = copy.deepcopy(head.state_dict())
            mtau = log_tau.detach().clone()
        else:
            count += 1
            if count >= args.patience:
                break
    head.load_state_dict(mw)
    with torch.no_grad(): 
        log_tau.copy_(mtau)
    return ans


# ======================================================================
# 評価（★1・★2 を使う。ここは書き換えなくてよい）
# ======================================================================
def evaluate(head, log_tau, data, args):
    """確認用の損失（罰なし）と、1位の一致率（モデルが一番にした候補 = その人の1位 の割合）"""
    with torch.no_grad():
        s = candidate_scores(head, data["Hc"])[data["q_idx"]]
        lp = pl_log_prob(s, log_tau.exp(), data["orders"], args.second_weight)
        loss = float(-(data["w"] * lp).sum() / data["w"].sum())
        top1 = float((s.argmax(1) == data["orders"][:, 0]).float().mean())
    return loss, top1


# ======================================================================
# データの準備（ここは書き換えなくてよい）
# ======================================================================
def load_questions(paths):
    """複数の問題ファイルをまとめる。key = 「問題セット名:問題番号」（tune と eval で問題番号がかぶるため）"""
    if isinstance(paths, str):
        paths = [paths]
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


def load_votes(paths, questions):
    """CSV → [(問題の番号, 順位（候補の番号を1位から順に）), ...]。set_id と問題番号で照らし合わせる"""
    index = {q["key"]: i for i, q in enumerate(questions)}
    slot_of = [{c["source"]: k for k, c in enumerate(q["candidates"])} for q in questions]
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
    out = []
    for (rater, key), rows in groups.items():
        if sorted(int(r["rank"]) for r in rows) != [1, 2, 3]:
            print(f"  順位がそろっていないので使わない: {rater} {key}")
            continue
        i = index[key]
        rows = sorted(rows, key=lambda r: int(r["rank"]))
        out.append((i, [slot_of[i][r["source"]] for r in rows]))
    return out


def make_fake_votes(questions, clip_sec, n, tau, random_order, mosu_dir, rng):
    """仮の票：候補の gt_score（15秒の平均）を点数にして、Plackett–Luce で n 人分の順位を引く"""
    import h5py
    out = []
    with h5py.File(f"{mosu_dir}/mosu_gt.h5", "r") as gt:
        for i, q in enumerate(questions):
            g = np.asarray(gt[q["video_id"]]["gt_score"][()], float)
            s = np.array([g[c["start_sec"]:c["start_sec"] + clip_sec].mean() for c in q["candidates"]])
            for _ in range(n):
                if random_order:
                    out.append((i, rng.sample(range(3), 3)))
                    continue
                left, order = [0, 1, 2], []
                while left:
                    z = np.exp(tau * (s[left] - s[left].max()))
                    k = rng.choices(left, weights=z.tolist())[0]
                    order.append(k); left.remove(k)
                out.append((i, order))
    return out


def load_base_model(run_dir):
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        a = json.load(f)["args"]
    model = importlib.import_module(f"systems.{a['system']}").build_model(768)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=True))
    model.eval()
    if not (hasattr(model, "encode") and hasattr(model, "head")):
        raise SystemExit(f"{a['system']} のモデルに encode と head がない")
    return a["modality"], model


def candidate_hidden(model, modality, questions, clip_sec, features_dir):
    """候補ごとの、15秒分の H の平均 → (Q, 3, 128)。本体は固定なので勾配なしで1回だけ計算する"""
    out = []
    with torch.no_grad():
        for q in questions:
            path = os.path.join(features_dir, f"{q['video_id']}.npz")
            if not os.path.exists(path):
                raise SystemExit(f"{path} がない。問題に使う動画の特徴量を先に用意すること")
            X = torch.from_numpy(np.load(path)[modality].astype(np.float32)).unsqueeze(0)
            H = model.encode(X, torch.ones(1, X.shape[1], dtype=torch.bool))[0]
            out.append(torch.stack([H[c["start_sec"]:c["start_sec"] + clip_sec].mean(0) for c in q["candidates"]]))
    return torch.stack(out)


def split_by_video(questions, votes, val_frac, seed):
    vids = sorted({q["video_id"] for q in questions})
    random.Random(seed).shuffle(vids)
    val_vids = set(vids[:max(1, round(len(vids) * val_frac))])
    is_val = [q["video_id"] in val_vids for q in questions]
    return [v for v in votes if not is_val[v[0]]], [v for v in votes if is_val[v[0]]]


def to_data(Hc, votes):
    return {"Hc": Hc, "q_idx": torch.tensor([v[0] for v in votes], dtype=torch.long),
            "orders": torch.tensor([v[1] for v in votes], dtype=torch.long),
            "w": torch.ones(len(votes))}


# ======================================================================
# ★のテスト（python finetune/train_head.py --check）
# ======================================================================
def check():
    results = []
    args = argparse.Namespace(second_weight=1.0, l2sp=0.0, epochs=300, patience=20, lr=0.05)

    def run(name, fn):
        try:
            fn(); results.append((name, "OK", ""))
        except NotImplementedError:
            results.append((name, "まだ", ""))
        except Exception as e:
            results.append((name, "NG", f"{type(e).__name__}: {e}"))

    def t1():
        head = nn.Linear(2, 1)
        with torch.no_grad():
            head.weight[:] = torch.tensor([[2.0, 3.0]]); head.bias[:] = 1.0
        Hc = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        out = candidate_scores(head, Hc)
        assert tuple(out.shape) == (1, 3), f"形は (1, 3) のはず（今は {tuple(out.shape)}）"
        assert torch.allclose(out, torch.tensor([[3.0, 4.0, 6.0]])), f"[[3, 4, 6]] のはず（今は {out.tolist()}）"
        assert out.requires_grad, "勾配が流れるようにすること（torch.no_grad() を使わない）"

    def t2():
        s = torch.tensor([[0.55, 0.60, 0.50]]); o = torch.tensor([[1, 0, 2]]); tau = torch.tensor(20.0)
        lp = pl_log_prob(s, tau, o, 1.0)
        assert tuple(lp.shape) == (1,), f"形は (1,) のはず（今は {tuple(lp.shape)}）"
        assert abs(float(lp[0]) - (-0.7208676519626033)) < 1e-4, f"B→A→C は log 0.486 ≈ −0.7209 のはず（今は {float(lp[0]):.4f}）"
        assert abs(float(pl_log_prob(s, tau, o, 0.0)[0]) - (-0.4076059644443803)) < 1e-4, "second_weight=0 なら 1位の項だけ（≈ −0.4076）のはず"
        assert abs(float(pl_log_prob(s, tau, o, 0.5)[0]) - (-0.5642368082034918)) < 1e-4, "second_weight=0.5 なら ≈ −0.5642 のはず"
        all6 = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
        total = float(pl_log_prob(s.expand(6, 3), tau, all6, 1.0).exp().sum())
        assert abs(total - 1) < 1e-5, f"6通りの確率の合計は1のはず（今は {total:.5f}）"
        big = pl_log_prob(torch.tensor([[50.0, 0.0, 0.0]]), torch.tensor(100.0), torch.tensor([[0, 1, 2]]), 1.0)
        assert torch.isfinite(big).all(), "大きな数でも inf や nan にならないこと（torch.logsumexp を使う）"

    def t3():
        head = nn.Linear(4, 1); w0 = head.weight.detach().clone()
        with torch.no_grad():
            head.weight[0, 0] += 0.1; head.weight[0, 3] -= 0.1; head.bias[:] += 5.0
        pen = l2sp_penalty(head, w0)
        pen = float(pen.detach())
        assert abs(pen - 0.02) < 1e-6, f"0.1² + 0.1² = 0.02 のはず（今は {pen:.4f}。バイアスは入れない）"

    def t4():
        head = nn.Linear(2, 1)
        with torch.no_grad():
            head.weight.zero_(); head.bias.zero_()
        log_tau = nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.SGD([head.weight, log_tau], lr=0.1)
        data = {"Hc": torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]), "q_idx": torch.tensor([0]),
                "orders": torch.tensor([[0, 1, 2]]), "w": torch.ones(1)}
        loss = step(head, log_tau, opt, data, head.weight.detach().clone(), args)
        assert isinstance(loss, float), f"float を返すこと（今は {type(loss).__name__}）"
        assert abs(loss - (math.log(3) + math.log(2))) < 1e-4, f"点数が全部同じなら log3 + log2 ≈ 1.792 のはず（今は {loss:.4f}）"
        assert head.weight[0, 0] > 0, "1位の候補の点数が上がる方向に、重みが動くはず"

    def t5():
        torch.manual_seed(0); rng = random.Random(0)
        Q, d = 60, 4
        Hc = torch.randn(Q, 3, d); true = torch.tensor([1.5, -1.0, 0.5, 0.0])
        votes = []
        for i in range(Q):
            s = (Hc[i] @ true).tolist()
            for _ in range(5):
                left, order = [0, 1, 2], []
                while left:
                    z = [math.exp(s[k]) for k in left]
                    k = rng.choices(left, weights=z)[0]; order.append(k); left.remove(k)
                votes.append((i, order))
        tr, va = to_data(Hc, [v for v in votes if v[0] < 45]), to_data(Hc, [v for v in votes if v[0] >= 45])
        head = nn.Linear(d, 1)
        with torch.no_grad():
            head.weight.zero_()
        log_tau = nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.Adam([head.weight, log_tau], lr=args.lr)
        before = evaluate(head, log_tau, va, args)[0]
        hist = fit(head, log_tau, opt, tr, va, head.weight.detach().clone(), args)
        after = evaluate(head, log_tau, va, args)[0]
        assert len(hist) >= 1 and len(hist[0]) == 3, "履歴は [(エポック, 学習用の損失, 確認用の損失), ...] のはず"
        assert after < before - 0.1, f"確認用の損失が下がるはず（{before:.3f} → {after:.3f}）"
        assert abs(after - min(h[2] for h in hist)) < 1e-4, "最後に、確認用の損失が一番小さかった状態に戻すこと"

    for name, fn in [("★1 candidate_scores", t1), ("★2 pl_log_prob", t2), ("★3 l2sp_penalty", t3),
                     ("★4 step", t4), ("★5 fit", t5)]:
        run(name, fn)
    for name, status, msg in results:
        print(f"{status:3s} {name}  {msg}")


# ======================================================================
# 全体の流れ（ここは書き換えなくてよい）
# ======================================================================
def main():
    args = parse_args()
    if args.check:
        return check()
    if not args.questions or not args.models:
        raise SystemExit("--questions と --models が必要")
    torch.manual_seed(args.seed)
    clip_sec, questions = load_questions(args.questions)
    if args.fake_votes:
        votes = make_fake_votes(questions, clip_sec, args.fake_votes, args.fake_tau, args.fake_random,
                                args.mosu_dir, random.Random(args.seed))
        kind = "仮の票（ランダム）" if args.fake_random else f"仮の票（gt_score、温度 {args.fake_tau}）"
    else:
        paths = sorted({p for pat in args.votes for p in glob.glob(pat)})  # 同じファイルを2回読まない
        if not paths:
            raise SystemExit("--votes の CSV が見つからない")
        votes = load_votes(paths, questions)
        kind = f"本物の票（{len(paths)}ファイル）"
    train_v, val_v = split_by_video(questions, votes, args.val_frac, args.seed)
    print(f"{kind}：答え {len(votes)}個（学習用 {len(train_v)}・確認用 {len(val_v)}）、問題 {len(questions)}問")
    if not train_v or not val_v:
        raise SystemExit("学習用か確認用の答えが0個。問題か票が少なすぎる")

    mr1 = float(np.mean([v[1][0] == 0 for v in val_v]))  # 候補0 = MR1
    print(f"比べる相手（確認用の1位の一致率）：ランダム 0.333 ／ いつも MR1 を選ぶ {mr1:.3f}")

    saved, report = {}, {"votes": kind, "n_train": len(train_v), "n_val": len(val_v), "always_mr1": mr1, "modalities": {}}
    for run_dir in args.models:
        m, model = load_base_model(run_dir)
        Hc = candidate_hidden(model, m, questions, clip_sec, args.features_dir)
        train, val = to_data(Hc, train_v), to_data(Hc, val_v)
        head = copy.deepcopy(model.head)
        init_weight = head.weight.detach().clone()
        head.bias.requires_grad_(False)  # 関数なしなので、バイアスは確率に効かない
        log_tau = nn.Parameter(torch.tensor(math.log(args.tau_init)))
        rep = {}

        head.weight.requires_grad_(False)  # 段階A：温度だけ
        fit(head, log_tau, torch.optim.Adam([log_tau], lr=args.lr), train, val, init_weight, args)
        rep["A_temperature_only"] = dict(zip(["val_loss", "val_top1"], evaluate(head, log_tau, val, args)))

        head.weight.requires_grad_(True)  # 段階B：最終層の重みと温度
        hist = fit(head, log_tau, torch.optim.Adam([head.weight, log_tau], lr=args.lr), train, val, init_weight, args)
        rep["B_head_and_temperature"] = dict(zip(["val_loss", "val_top1"], evaluate(head, log_tau, val, args)))
        rep["tau"] = log_tau.exp().item(); rep["epochs_B"] = len(hist)
        rep["weight_change"] = float((head.weight.detach() - init_weight).norm())
        a, b = rep["A_temperature_only"], rep["B_head_and_temperature"]
        print(f"{m:6s} 段階A（温度だけ） 損失 {a['val_loss']:.3f}・1位一致 {a['val_top1']:.3f}  →  "
              f"段階B（最終層も） 損失 {b['val_loss']:.3f}・1位一致 {b['val_top1']:.3f}  （温度 {rep['tau']:.1f}）")
        saved[m] = {"head": head.state_dict(), "log_tau": log_tau.detach().clone()}
        report["modalities"][m] = rep

    out = os.path.join(args.out_root, args.name)
    os.makedirs(out, exist_ok=True)
    torch.save(saved, os.path.join(out, "head_ft.pt"))
    report["args"] = vars(args)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"保存 → {out}/head_ft.pt, report.json")


if __name__ == "__main__":
    main()
