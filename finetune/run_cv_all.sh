#!/bin/bash
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
M="runs_game_nojp/gru_visual_visual_seed2 runs_game_nojp/gru_audio_audio_seed1 runs_game_nojp/transformer_text_text_seed1"
for split in fixed cv; do
  for sw in 1.0 0.5; do
    name="${split}_sw${sw/./}"
    echo "######## $name"
    python finetune/cross_validate.py \
      --questions questions_tune.json questions_eval.json \
      --votes "votes_tune_r*.csv" "votes_eval_r*.csv" \
      --models $M \
      --l2sp 10 --second_weight $sw --split $split --name $name 2>&1 \
      | tee logs/$name.log | grep -E "^グループ|回答ファイル"
  done
done
for f in fixed_sw10 fixed_sw05 cv_sw10 cv_sw05; do
  echo
  echo "######## $f"
  sed -n '/===== 人の1位/,/元の問題セット別/p' logs/$f.log
done
