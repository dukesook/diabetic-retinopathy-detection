FULL model chosen by F1 on validation: lambda=1 graded, beta=0.25, tau=0.5. Test set 2635 patients.
Each row switches ONE rule off and keeps every other setting. 'Changed' counts patients whose
grades or referral differ between FULL and FULL without the rule.

| Rule | Patients changed | Referral changed | Referral fixed by the rule | Referral broken by the rule | Eye grades closer to truth | Eye grades further from truth |
|---|---|---|---|---|---|---|
| bilateral penalty | 141 | 65 | 49 | 16 | 85 | 43 |
| graded (vs flat) | 10 | 0 | 0 | 0 | 5 | 3 |
| safety rule | 45 | 43 | 18 | 25 | 17 | 22 |
| referral bonus | 7 | 7 | 4 | 3 | 3 | 4 |
