"""
systems/transformer_text.py ― 字幕用の Transformer（本体は systems/transformer.py）

使い方: python train.py --system transformer_text --modality text --seed 0
①の改善で試す設定は、下の CFG だけを書き替える（使えるキーは transformer.py の BASE）
--modality が text 以外だと、学習の最初で止まる
"""
from systems.transformer import make

CFG = {"in_norm": True, "dropout": 0.3}  # 完成版。cod で ρ 0.390（基準 {} は 0.367）、game_nojp で 0.329。alibi（cod 0.388）・crop 120（game_nojp 0.242）・center（game_nojp 0.333）は入れない
build_model, train_one_epoch = make(CFG, modality="text")
