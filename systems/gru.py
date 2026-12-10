"""双方向GRUによる秒ごとの見どころ予測。

共通インターフェース:
    encode(X, M): (B, T, 128)
    head:          nn.Linear(128, 1)
    forward(X, M): (B, T) ※出力に sigmoid 等を適用しない

1層版は --system gru、2/3層版は gru_2layer / gru_3layer で利用。
追加設定: use_delta（時間差分）, use_layernorm（入力正規化）,
          output_dropout（出力特徴量のDropout）。既定値ではすべて無効。
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from train import batches


class GRUScorer(nn.Module):
    def __init__(
        self, in_dim, hidden_size=64, num_layers=1, dropout=0.0,
        *, use_delta=False, use_layernorm=False, output_dropout=0.0,
    ):
        super().__init__()

        if hidden_size != 64:
            raise ValueError(
                "encode の出力を128次元に統一するため、現在の構成では hidden_size=64 としてください。"
            )
        if num_layers < 1:
            raise ValueError("num_layers は1以上にしてください。")

        self.use_delta = use_delta
        self.input_norm = nn.LayerNorm(in_dim) if use_layernorm else nn.Identity()
        self.output_dropout = nn.Dropout(output_dropout)

        self.gru = nn.GRU(
            input_size=in_dim + int(use_delta),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            # PyTorch GRUのdropoutは「層間」にのみ適用される。
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(128, 1)

    def encode(self, X, M):
        """映像などの系列を128次元の秒ごとの特徴表現に変換する。

        X: (B, T, in_dim)
        M: (B, T), 本物の秒=True。右側パディングを想定。
        Returns: (B, T, 128)
        """
        lengths = M.sum(dim=1).cpu()
        if (lengths == 0).any():
            raise ValueError("GRUに長さ0の系列が含まれています。")

        # 差分は正規化前の特徴量から計算する。
        if self.use_delta:
            delta = X.new_zeros((*X.shape[:2], 1))
            diff = X[:, 1:] - X[:, :-1]
            rms = diff.norm(p=2, dim=-1, keepdim=True) / (X.shape[-1] ** 0.5)
            valid = (M[:, 1:] & M[:, :-1]).unsqueeze(-1)
            delta[:, 1:] = torch.where(valid, rms, 0.0)

        X = self.input_norm(X)
        if self.use_delta:
            X = torch.cat((X, delta), dim=-1)

        packed = pack_padded_sequence(
            X,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_states, _ = self.gru(packed)
        states, _ = pad_packed_sequence(
            packed_states,
            batch_first=True,
            total_length=X.shape[1],
        )
        return self.output_dropout(states)

    def forward(self, X, M):
        # ファインチューニング班との取り決めどおり、最後にsigmoidを入れない。
        return self.head(self.encode(X, M)).squeeze(-1)


def build_model(in_dim):
    """1層版（新仕様に対応した比較基準）。"""
    return GRUScorer(in_dim, num_layers=1, dropout=0.0)


def train_one_epoch(model, data, opt, args, dev, rng):
    """有効な秒だけのMSEで学習する（既存の損失設定を維持）。"""
    model.train()
    total_squared_error = 0.0
    total_seconds = 0

    for _, X, Y, M in batches(data, args.batch_size, dev, rng):
        opt.zero_grad()
        # forwardは(B,T)。MSE計算のときだけ(B,T)にする。
        P = model(X, M)
        squared_errors = (P[M] - Y[M]) ** 2
        loss = squared_errors.mean()
        loss.backward()
        opt.step()

        n = squared_errors.numel()
        total_squared_error += loss.item() * n
        total_seconds += n

    if total_seconds == 0:
        raise ValueError("学習データに有効な秒がありません。")

    return total_squared_error / total_seconds
