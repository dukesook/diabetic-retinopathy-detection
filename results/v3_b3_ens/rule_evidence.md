Training patients: 12294 (labels only, no images, no test data).

| Gap between the two eyes | Patients | Share |
|---|---|---|
| 0 | 10717 | 87.2% |
| 1 | 1049 | 8.5% |
| 2 | 508 | 4.1% |
| 3 | 6 | 0.0% |
| 4 | 14 | 0.1% |

Eyes differ by 2 or more grades in 4.3% of training patients.

| Worse eye grade | Patients | Gap 0 | Gap 1 | Gap 2 or more |
|---|---|---|---|---|
| 0 | 8509 | 100.0% | 0.0% | 0.0% |
| 1 | 1009 | 40.9% | 59.1% | 0.0% |
| 2 | 2115 | 66.0% | 13.3% | 20.7% |
| 3 | 349 | 62.2% | 36.1% | 1.7% |
| 4 | 312 | 58.7% | 14.4% | 26.9% |

Data-driven penalty for a gap d, -log P(d) + log P(0) (used by rule R2, scaled by lambda):

| Gap | Penalty |
|---|---|
| 0 | 0.00 |
| 1 | 2.32 |
| 2 | 3.05 |
| 3 | 7.33 |
| 4 | 6.57 |
