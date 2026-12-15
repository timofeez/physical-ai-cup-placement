#!/usr/bin/env bash
set -euo pipefail

run=runs/ur5e/cup_plate
data=data/ur5e/cup_plate
bank=assets/reset_states/ur5e_cup_plate_source_df07fc965843
expert=runs/ppo/experts/ur5e/cup_plate/last.zip

check_admission() {
  python -c 'import json, sys; score = json.load(open(sys.argv[1]))["success_rate"]; print(f"Admission SR: {score:.1%}"); sys.exit(score < 0.8)' "$1"
}

for fraction in 0.25 0.50 1.00; do
  stage="runs/ppo_reset_recovery/normal_$fraction"
  if [[ ! -s "$stage/last.zip" ]]; then
    python -m physical_ai.rl --robot ur5e --task cup_plate \
      --resume "$expert" --out "$stage" --total-steps 120000 \
      --n-steps 512 --n-envs 6 --seed 0 --learning-rate 0.0002 \
      --ent-coef 0.0001 --reward-stage place --max-steps 1000 \
      --curriculum-bank "$bank" --curriculum-phase 30 --normal-fraction "$fraction" \
      --use-sde --sde-sample-freq 8
  fi
  expert="$stage/last.zip"
done

python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint "$expert" --episodes 50 --seed 50000 --out "$run/rl_recovery_dev.json"
check_admission "$run/rl_recovery_dev.json"
python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint "$expert" --episodes 50 --seed 60000 --out "$run/rl_recovery_final.json"
check_admission "$run/rl_recovery_final.json"

python -m physical_ai.data --robot ur5e --task cup_plate --checkpoint "$expert" \
  --out "$data/train" --episodes 100 --seed 1000 --max-attempts 500
python -m physical_ai.data --robot ur5e --task cup_plate --checkpoint "$expert" \
  --out "$data/val" --episodes 20 --seed 10000 --max-attempts 100
python -m physical_ai.bc --train-dir "$data/train" --val-dir "$data/val" \
  --out "$run/baseline" --epochs 30 --seed 0
python -m physical_ai.bc --train-dir "$data/train" --val-dir "$data/val" \
  --out "$run/proprio" --epochs 30 --seed 0 --use-proprio
