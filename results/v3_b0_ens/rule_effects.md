FULL model chosen by F1 on validation: lambda=1 graded, beta=0.5, tau=0.5. Test set 2635 patients.
Each row switches ONE rule off and keeps every other setting. 'Changed' counts patients whose
grades or referral differ between FULL and FULL without the rule.

| Rule | Patients changed | Referral changed | Referral fixed by the rule | Referral broken by the rule | Eye grades closer to truth | Eye grades further from truth |
|---|---|---|---|---|---|---|
| bilateral penalty | 268 | 141 | 109 | 32 | 169 | 72 |
| graded (vs flat) | 12 | 0 | 0 | 0 | 8 | 3 |
| safety rule | 30 | 29 | 6 | 23 | 6 | 23 |
| referral bonus | 20 | 20 | 8 | 12 | 7 | 10 |
