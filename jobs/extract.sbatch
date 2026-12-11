#!/bin/bash
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --time=02:00:00

# 生動画 → 特徴量（tools/pj5_evaluation.py extract）を GPU で回す
# 先に②（ログインノード）でやっておくこと:
#   ・ffmpeg / ffprobe を ~/bin に置く
#   ・使うモデル（CLIP / AST / RoBERTa / Whisper）を1回ダウンロードしておく（計算ノードからネットにつながらない場合に備える）
# 投入（プロジェクトのルートで。V は videos/ に置いた動画の名前から .mp4 を除いたもの）:
#   sbatch -J extract -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --export=ALL,V=demo1 jobs/extract.sbatch
# 結果: outputs/features/$V.npz（ログは logs/extract-ジョブID.out）

set -euo pipefail

V="${V:?--export=ALL,V=動画の名前 を付けて投入する}"
export PATH="$HOME/bin:$PATH"  # ffmpeg / ffprobe

echo "ジョブID: $SLURM_JOB_ID"
echo "実行ノード: $(hostname)"
nvidia-smi -L

source .venv/bin/activate
python -u tools/pj5_evaluation.py extract --video "videos/$V.mp4" --out "outputs/features/$V.npz"
echo "完了: outputs/features/$V.npz"
