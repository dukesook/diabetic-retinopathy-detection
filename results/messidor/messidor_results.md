Messidor-2 external test: 870 patients with two gradable eyes. No retraining; every setting
was chosen on EyePACS validation. Diff = paired bootstrap vs CNN alone, 95% CI; * = CI excludes 0.

| Method | Eye kappa | Patient kappa | F1 | Recall | FNR | Specificity | Eye kappa diff | Recall diff | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| CNN alone | 0.803 | 0.780 | 0.801 | 0.925 | 0.075 | 0.829 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 1 |
| CNN + CP-SAT (C2, flat) | 0.805 | 0.799 | 0.823 | 0.877 | 0.123 | 0.887 | +0.002 [-0.015, +0.018] | -0.049 [-0.078, -0.022]* | 0.00319 |
| FULL: graded + safety (F1 choice) | 0.791 | 0.777 | 0.809 | 0.907 | 0.093 | 0.850 | -0.012 [-0.027, +0.002] | -0.019 [-0.036, -0.004]* | 0.134 |
| FULL: graded + safety (Exeter choice) | 0.795 | 0.774 | 0.799 | 0.929 | 0.071 | 0.824 | -0.008 [-0.020, +0.002] | +0.004 [+0.000, +0.012] | 0.625 |
| FULL without safety rule | 0.816 | 0.807 | 0.835 | 0.862 | 0.138 | 0.910 | +0.013 [-0.007, +0.031] | -0.063 [-0.095, -0.036]* | 0.000101 |
| Learned combiner (LR, fit on EyePACS val) | 0.812 | 0.795 | 0.839 | 0.873 | 0.127 | 0.907 | +0.009 [-0.014, +0.030] | -0.052 [-0.084, -0.022]* | 8.77e-05 |
| Learned combiner (RF, fit on EyePACS val) | 0.797 | 0.778 | 0.831 | 0.881 | 0.119 | 0.894 | -0.006 [-0.028, +0.015] | -0.045 [-0.075, -0.017]* | 0.000584 |

Gap between the two eyes (Messidor-2 grades):

| Worse eye grade | Patients | Gap 0 | Gap 1 | Gap 2 or more |
|---|---|---|---|---|
| 0 | 447 | 100.0% | 0.0% | 0.0% |
| 1 | 155 | 38.1% | 61.9% | 0.0% |
| 2 | 197 | 61.4% | 26.9% | 11.7% |
| 3 | 50 | 44.0% | 52.0% | 4.0% |
| 4 | 21 | 66.7% | 14.3% | 19.0% |
| all | 870 | 76.2% | 20.5% | 3.3% |
