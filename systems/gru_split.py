"""
systems/gru_split.py ― 【テスト用】今の gru.py の学習済みの重み（best.pt）を、encode と head に分けて使えるようにする

ファインチューニング（finetune/train_head.py）と predict.py を、学習担当の作り直しを待たずに試すためのもの。
重みの名前（gru.*, head.*）は gru.py と同じなので、今の best.pt をそのまま読み込める。

注意: gru.py は最後に sigmoid をかけて学習しているが、ここでは受け渡しの形に合わせて sigmoid を外している。
      なので、出力の値は gru.py とは違う（大小の順番は1秒ごとには同じ）。本番では、学習担当が sigmoid なしで
      学習し直したモデルを使うこと。
"""
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from systems.gru import GRUScorer, train_one_epoch  # noqa: F401（train.py から呼ばれたときのために残す）


class GRUSplit(GRUScorer):
    def encode(self, X, M):
        """X (B, T, 768), M (B, T) → (B, T, 128)。gru.py の forward の、最終層の手前まで"""
        lengths = M.sum(dim=1).cpu()
        packed = pack_padded_sequence(X, lengths, batch_first=True, enforce_sorted=False)
        states, _ = self.gru(packed)
        H, _ = pad_packed_sequence(states, batch_first=True, total_length=X.shape[1])
        return H

    def forward(self, X, M):
        return self.head(self.encode(X, M)).squeeze(-1)  # 受け渡しの形：関数なし


def build_model(in_dim):
    return GRUSplit(in_dim)
