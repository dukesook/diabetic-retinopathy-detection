#!/usr/bin/env bash
# Rule experiments (no retraining: uses the saved CNN probabilities).
# Run from the dr_project folder:   nohup bash run_v3.sh > v3.log 2>&1 &
set -euo pipefail
PY=/home/gojironobackup/snandhikonda/conda_envs/dr/bin/python
$PY -m pytest -q tests                                      # 25 tests, incl. the new rules
for t in b3_ens b3_seed42 b0_ens; do
  $PY -m src.experiments_v3 --tag $t --workers 32
done
echo "== done. See results/v3_*/rule_evidence.md, rules_f1.md, rules_exeter.md, rule_effects.md"
