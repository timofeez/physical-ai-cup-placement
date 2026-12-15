#!/usr/bin/env bash
set -euo pipefail

mkdir -p runs/ur5e/cup_plate

if [[ ${1:-} != --resume ]]; then
  python -m pytest -q
  python -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot runs/scene.png
  time python -m physical_ai.rl --robot ur5e --task cup_plate \
    --out runs/smoke_rl --total-steps 64 --n-steps 32 --n-envs 1
fi

python -m physical_ai.train_curriculum --recipe configs/ppo_calibrated.json \
  --target ur5e/cup_plate --out runs/ppo

python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint runs/ppo/experts/ur5e/cup_plate/last.zip \
  --episodes 50 --seed 50000 --out runs/ur5e/cup_plate/rl_eval_default.json

python -m physical_ai.train_curriculum --recipe configs/ppo_lr_half.json \
  --target ur5e/cup_plate --out runs/ppo_lr_half

python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint runs/ppo_lr_half/experts/ur5e/cup_plate/last.zip \
  --episodes 50 --seed 50000 --out runs/ur5e/cup_plate/rl_eval_lr_half.json

run_dir=runs/ur5e/cup_plate
data_dir=data/ur5e/cup_plate
expert=$(python - <<'PY'
import json
from pathlib import Path

root = Path("runs/ur5e/cup_plate")
candidates = [
    ("rl_eval_default.json", "runs/ppo"),
    ("rl_eval_lr_half.json", "runs/ppo_lr_half"),
]
score, checkpoint = max(
    (
        (json.loads((root / name).read_text())["success_rate"],
         f"{run}/experts/ur5e/cup_plate/last.zip")
        for name, run in candidates
    ),
    key=lambda candidate: candidate[0],
)
if score < 0.8:
    raise SystemExit(f"Expert admission failed: best success rate was {score:.1%}")
print(checkpoint)
PY
)
[[ -s "$expert" && -s "${expert%.zip}.json" ]]

python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint "$expert" --episodes 50 --seed 60000 --out "$run_dir/rl_final.json"
python -c 'import json, sys; rate = json.load(open(sys.argv[1]))["success_rate"]; sys.exit(0 if rate >= 0.8 else "Expert failed the held-out admission check")' "$run_dir/rl_final.json"

python -m physical_ai.data --robot ur5e --task cup_plate --checkpoint "$expert" \
  --out "$data_dir/train" --episodes 100 --seed 1000 --max-attempts 500
python -m physical_ai.data --robot ur5e --task cup_plate --checkpoint "$expert" \
  --out "$data_dir/val" --episodes 20 --seed 10000 --max-attempts 100

python -m physical_ai.bc --train-dir "$data_dir/train" --val-dir "$data_dir/val" \
  --out "$run_dir/baseline" --epochs 30 --seed 0
python -m physical_ai.bc --train-dir "$data_dir/train" --val-dir "$data_dir/val" \
  --out "$run_dir/proprio" --epochs 30 --seed 0 --use-proprio
