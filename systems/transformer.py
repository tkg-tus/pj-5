"""
systems/transformer.py ― Transformer Encoder（自己注意で動画全体を見る）

使い方: python train.py --system transformer --modality visual --seed 0
自分のモデルは systems/{自分のシステム名}.py に作る（このファイルは EI 担当）

ファインチューニングへの渡し方の決まり（encode / head）
  encode(X, M) → （バッチ, 秒数, 128）
  head = nn.Linear(128, 1) だけ（後ろに sigmoid などの関数は入れない）
  forward(X, M) = head(encode(X, M)) の値をそのまま返す

モダリティごとの設定
  このファイル単体（SYSTEM=transformer）は改善前の設定（BASE）のまま。比較の基準にする
  モダリティごとの設定は systems/transformer_{visual,audio,text}.py に書く（make(設定, modality=...)）
  例: python train.py --system transformer_text --modality text --seed 0
  ファイルと違う --modality を指定すると、学習の最初で止まる
"""
import math

import torch
import torch.nn as nn

from train import batches

D_MODEL = 128  # Transformer の幅（encode の出力が128次元という決まりのため、全モダリティで固定）
N_HEAD = 4  # 注意のヘッド数（D_MODEL を割り切れる数）
D_FF = 256  # 各層の全結合の幅
CLIP = 1.0  # 勾配クリッピングの上限（lr=1e-3 固定でも暴れにくくする）

# モダリティごとに変えてよい設定。この値のままなら、今までと同じモデル（best.pt もそのまま読める）
BASE = dict(
    n_layers=2,  # 層の数
    dropout=0.1,
    in_norm=False,  # True：入力を √128 倍する代わりに LayerNorm で大きさをそろえる
    conv=False,  # True：前後1秒を混ぜる畳み込みを足す
    alibi=False,  # True：離れた秒ほど注意を弱める（ALiBi。重みは増えない）
    crop=0,  # 学習のとき、長い動画からランダムに切り出す秒数（0：切り出さない）。評価は全体のまま。重みは変わらない
    center=False,  # True：各秒の特徴から「その動画の平均」を引いたもの（動画の中で目立つか）を足す。重みが 16,512 個増える
)


def crop_data(data, crop, rng):
    """学習用に、crop 秒より長い動画からランダムな区間を切り出す。
    返り値：[(動画ID, 特徴量, 正解), ...] と {動画ID: 切り出した最初の秒}"""
    out, starts = [], {}
    for vid, x, y in data:
        s = int(rng.integers(0, len(x) - crop + 1)) if len(x) > crop else 0
        out.append((vid, x[s:s + crop], y[s:s + crop]) if len(x) > crop else (vid, x, y))
        starts[vid] = s
    return out, starts


def alibi_slopes(n_head):
    """ヘッドごとの係数（ALiBi の論文と同じ 2^(-8k/n)）。4ヘッドなら 1/4, 1/16, 1/64, 1/256"""
    return [2.0 ** (-8.0 * (k + 1) / n_head) for k in range(n_head)]


def alibi_mask(M, n_head):
    """注意に足す値（バッチ×ヘッド, 秒数, 秒数）。−係数×離れた秒数。詰め物の秒は注意の対象から外す（−∞）"""
    B, T = M.shape
    pos = torch.arange(T, device=M.device, dtype=torch.float32)
    dist = (pos[None, :] - pos[:, None]).abs()  # （T, T）離れた秒数
    slopes = torch.tensor(alibi_slopes(n_head), device=M.device).view(1, n_head, 1, 1)
    bias = -slopes * dist  # （1, ヘッド, T, T）
    pad = torch.zeros(B, 1, 1, T, device=M.device).masked_fill(~M[:, None, None, :], float("-inf"))
    return (bias + pad).reshape(B * n_head, T, T)  # PyTorch の形（バッチ×ヘッド, T, T）


def positional_encoding(T, d, dev, pos0=None):
    """sin/cos の位置エンコーディング。秒数に合わせて毎回作るので最大長を決めなくてよい
    pos0 なし：（T, d）。pos0（バッチ,）あり：動画ごとに pos0 秒目から数えた（バッチ, T, d）"""
    pos = torch.arange(T, device=dev, dtype=torch.float32)
    pos = pos.unsqueeze(1) if pos0 is None else (pos0.to(dev, torch.float32)[:, None] + pos)[..., None]
    div = torch.exp(torch.arange(0, d, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(*pos.shape[:-1], d, device=dev)
    pe[..., 0::2] = torch.sin(pos * div)
    pe[..., 1::2] = torch.cos(pos * div)
    return pe


class HighlightTransformer(nn.Module):
    def __init__(self, in_dim, cfg=None):
        super().__init__()
        unknown = set(cfg or {}) - set(BASE)
        if unknown:
            raise ValueError(f"知らない設定です: {sorted(unknown)}（使えるのは {sorted(BASE)}）")
        c = {**BASE, **(cfg or {})}
        self.inp = nn.Linear(in_dim, D_MODEL)
        # 既定（False）のときは層を作らない → 重みの名前と数が今までと同じになる
        self.in_norm = nn.LayerNorm(D_MODEL) if c["in_norm"] else None
        self.conv = nn.Conv1d(D_MODEL, D_MODEL, 3, padding=1) if c["conv"] else None
        self.alibi = c["alibi"]  # 重みを持たないので、False でも True でも重みの名前と数は同じ
        self.center = nn.Linear(D_MODEL, D_MODEL) if c["center"] else None
        self.drop = nn.Dropout(c["dropout"])
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEAD, D_FF, c["dropout"],
                                           batch_first=True, norm_first=True)  # Pre-LN：学習が安定しやすい
        self.encoder = nn.TransformerEncoder(layer, c["n_layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)  # Pre-LN は最後の出力が正規化されないので、ここで正規化
        self.head = nn.Linear(D_MODEL, 1)

    def encode(self, X, M, pos0=None):
        # X:（バッチ, 秒数, 768） M:（バッチ, 秒数） 本物の秒が True
        # pos0：切り出して学習するときの、各動画の最初の秒（crop 用。ふだんは渡さない＝0秒目から）
        h = self.inp(X)
        if self.center is not None:
            # 動画の平均（詰め物の秒は除く）との差を足す。ρ は動画の中での順位なので、「この動画の中で目立つ秒か」を直接見せる
            m = M.unsqueeze(-1).to(h.dtype)
            mean = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            h = h + self.center(h - mean)
        h = self.in_norm(h) if self.in_norm is not None else h * math.sqrt(D_MODEL)
        h = h + positional_encoding(X.shape[1], D_MODEL, X.device, pos0)
        if self.conv is not None:
            h = h * M.unsqueeze(-1)  # 詰め物の秒を0にする（畳み込みで混ざらないように）
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)  # 前後1秒を混ぜて足す
        if self.alibi:
            # 近い秒ほど重く見る。詰め物の秒を外す処理も、この値の中に入れてある
            # 評価時（eval・勾配なし）の高速経路は、注意に渡す表を「外すかどうか」の真偽として扱うので、
            # 足す値の表（ALiBi）だと NaN になる。ALiBi のときだけ高速経路を止め、終わったら元に戻す
            fast = torch.backends.mha.get_fastpath_enabled()
            torch.backends.mha.set_fastpath_enabled(False)
            try:
                h = self.encoder(self.drop(h), mask=alibi_mask(M, N_HEAD).to(h.dtype))
            finally:
                torch.backends.mha.set_fastpath_enabled(fast)
        else:
            h = self.encoder(self.drop(h), src_key_padding_mask=~M)  # 詰め物（False）は注意の対象から外す
        return self.norm(h)  # （バッチ, 秒数, 128）

    def forward(self, X, M, pos0=None):
        return self.head(self.encode(X, M, pos0)).squeeze(-1)  # （バッチ, 秒数）。head の値をそのまま返す（sigmoid なし）


def make(cfg=None, modality=None):
    """設定とモダリティから build_model と train_one_epoch を作る（モダリティ別ファイル用）"""
    crop = {**BASE, **(cfg or {})}.get("crop", 0)

    def build_model(in_dim):
        return HighlightTransformer(in_dim, cfg)

    def train_one_epoch(model, data, opt, args, dev, rng):
        if modality and args.modality != modality:
            raise ValueError(f"このシステムは {modality} 用です（--modality {args.modality} が指定された）")
        model.train()
        starts = None
        if crop:  # エポックごとに切り出す場所を変える（同じ動画でも毎回違う区間を見る）
            data, starts = crop_data(data, crop, rng)
        total, n = 0.0, 0
        for b, X, Y, M in batches(data, args.batch_size, dev, rng):
            pos0 = None if starts is None else torch.tensor([starts[vid] for vid, _, _ in b], device=dev)
            P = model(X, M, pos0)
            loss = ((P - Y) ** 2)[M].mean()  # 詰め物の秒は除いて平均二乗誤差
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            total += loss.item(); n += 1
        return total / n

    return build_model, train_one_epoch


build_model, train_one_epoch = make()  # SYSTEM=transformer のときは今までの設定（改善前の基準）
