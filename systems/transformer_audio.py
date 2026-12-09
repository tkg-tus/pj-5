"""
systems/transformer_audio.py ― 音声用の Transformer（本体は systems/transformer.py）

使い方: python train.py --system transformer_audio --modality audio --seed 0
①の改善で試す設定は、下の CFG だけを書き替える（使えるキーは transformer.py の BASE）
--modality が audio 以外だと、学習の最初で止まる
"""
from systems.transformer import make

CFG = {}  # 今は本体（transformer.py）と同じ設定
build_model, train_one_epoch = make(CFG, modality="audio")
