"""映像用完成版：3層双方向GRU＋時間差分。"""
from .gru import GRUScorer, train_one_epoch as _train_one_epoch

NUM_LAYERS = 3  # 層数比較後、採用する層数に変更する


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=NUM_LAYERS, use_delta=True)


def train_one_epoch(model, data, opt, args, dev, rng):
    if args.modality != "visual":
        raise ValueError("gru_visual は visual 専用です。")
    return _train_one_epoch(model, data, opt, args, dev, rng)
