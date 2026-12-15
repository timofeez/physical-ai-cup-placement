#!/usr/bin/env bash
set -euo pipefail

run=runs/ur5e/cup_plate
data=data/ur5e/cup_plate
scenes=configs/experiment_scenes
expert=runs/ppo_reset_recovery/normal_1.00/last.zip

evaluate() {
  local kind=$1 checkpoint=$2 name=$3 seed=$4
  shift 4
  python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind "$kind" \
    --checkpoint "$checkpoint" --out "$run/$name.json" --episodes 50 --seed "$seed" "$@"
}

for model in baseline proprio; do
  test -s "$run/$model/best.ts"
  python -c 'import json,sys; assert json.load(open(sys.argv[1]))[-1]["epoch"] == 30' "$run/$model/history.json"
done

python -m scripts.train_subset
for model in baseline proprio proprio_25; do
  evaluate bc "$run/$model/best.ts" "${model}_base" 60000
done

for scene in light camera friction; do
  for group in train dev held; do
    python -m physical_ai.scene_tools --robot ur5e --task cup_plate \
      --parameters "$scenes/${group}_$scene.json" --snapshot "$run/scenes/${group}_$scene.png"
  done
  evaluate bc "$run/proprio/best.ts" "proprio_dev_$scene" 50000 \
    --parameters "$scenes/dev_$scene.json"
  evaluate rl "$expert" "expert_train_$scene" 50000 --parameters "$scenes/train_$scene.json"
done
evaluate bc "$run/proprio/best.ts" proprio_dev_base 50000

python - <<'PY'
import json
from pathlib import Path

root = Path("runs/ur5e/cup_plate")
scenes = Path("configs/experiment_scenes")
bank = [
    json.loads((scenes / f"train_{kind}.json").read_text())
    for kind in ("light", "camera", "friction")
    if json.loads((root / f"expert_train_{kind}.json").read_text())["success_rate"] >= 0.8
]
if not bank:
    raise SystemExit("No scene passed the expert admission threshold")
(root / "training_scene_bank.json").write_text(json.dumps(bank, indent=2))
PY

python -m physical_ai.data --robot ur5e --task cup_plate --checkpoint "$expert" \
  --scene-bank "$run/training_scene_bank.json" --out "$data/augmented_train" \
  --episodes 100 --seed 20000 --max-attempts 500
python -m physical_ai.bc --train-dir "$data/augmented_train" --val-dir "$data/val" \
  --out "$run/robust" --epochs 30 --seed 0 --use-proprio
evaluate bc "$run/robust/best.ts" robust_base 60000
for scene in light camera friction; do
  for model in proprio robust; do
    evaluate bc "$run/$model/best.ts" "${model}_held_$scene" 60000 \
      --parameters "$scenes/held_$scene.json"
  done
done

for model in baseline proprio robust; do
  python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind bc \
    --checkpoint "$run/$model/best.ts" --episodes 1 --seed 60000 --out "$run/smoke_$model.json"
done
python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl \
  --checkpoint "$expert" --episodes 1 --seed 60000 --out "$run/smoke_rl.json"

for model in baseline proprio robust; do
  seed=$(python -c 'import json,sys; rows=json.load(open(sys.argv[1]))["episodes"]; print(next((r["seed"] for r in rows if not r["success"]), rows[0]["seed"]))' "$run/${model}_base.json")
  python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind bc \
    --checkpoint "$run/$model/best.ts" --episodes 1 --seed "$seed" \
    --video-dir "$run/videos/$model" --out "$run/video_$model.json"
done

python - <<'PY'
import json
from pathlib import Path

root = Path("/submission")
submission = json.loads((root / "submission.example.json").read_text())
submission["models"][0].update(
    rl="runs/ppo_reset_recovery/normal_1.00/last.zip",
    bc_baseline="runs/ur5e/cup_plate/baseline/best.ts",
    bc_proprio="runs/ur5e/cup_plate/proprio/best.ts",
    bc_robust="runs/ur5e/cup_plate/robust/best.ts",
)
for field in ("rl", "bc_baseline", "bc_proprio", "bc_robust"):
    path = root / submission["models"][0][field]
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise FileNotFoundError(path)
(root / "submission.json").write_text(json.dumps(submission, indent=2) + "\n")
PY
