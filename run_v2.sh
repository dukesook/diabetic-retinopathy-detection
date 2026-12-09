#!/usr/bin/env bash
# Extra experiments after Progress II (no retraining: uses the saved CNN probabilities).
# Run from the dr_project folder:   nohup bash run_v2.sh > v2.log 2>&1 &
set -euo pipefail
PY=/home/gojironobackup/snandhikonda/conda_envs/dr/bin/python
$PY -m pytest -q tests                                      # 22 tests incl. the new rules
for t in b3_ens b3_seed42 b0_ens; do                        # b3_seed42 also runs the calibration ablation
  $PY -m src.experiments_v2 --tag $t --workers 32
done
echo "== done. See results/v2_*/ablation_exeter.md, ablation_f1.md, gap_ablation.md, test_grid_ORACLE.png"
