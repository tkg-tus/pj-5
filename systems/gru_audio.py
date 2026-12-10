"""音声用完成版：3層双方向GRU。"""
from .gru import GRUScorer, train_one_epoch as _train_one_epoch

NUM_LAYERS = 3  # 層数比較後、採用する層数に変更する


def build_model(in_dim):
    return GRUScorer(in_dim, num_layers=NUM_LAYERS)


def train_one_epoch(model, data, opt, args, dev, rng):
    if args.modality != "audio":
        raise ValueError("gru_audio は audio 専用です。")
    return _train_one_epoch(model, data, opt, args, dev, rng)
