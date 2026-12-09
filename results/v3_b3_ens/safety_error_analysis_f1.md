Safety rule error analysis, run b3_ens: lambda=1 graded, beta=0, tau=0.5; only the safety rule is switched off.
Patients whose referral changed because of the safety rule: 67

## rescued: 28 patients (37 raised eyes)

True grade of the raised eye: grade 0: 3, grade 1: 1, grade 2: 32, grade 4: 1
CNN P(grade >= 2) of the raised eye: median 0.57, range 0.14 to 0.76
CNN top grade was already >= 2 for 26 of 37 raised eyes

## false alarm: 39 patients (47 raised eyes)

True grade of the raised eye: grade 0: 35, grade 1: 12
CNN P(grade >= 2) of the raised eye: median 0.54, range 0.06 to 0.70
CNN top grade was already >= 2 for 34 of 47 raised eyes

Of the false alarms, 12 of 47 raised eyes are true grade 1 (one grade below the referral line) and 35 are true grade 0.

## First 10 false alarms (highest CNN P(grade >= 2) first)

| Patient | Raised eye | True grade (other eye) | Without safety -> with | CNN probs p0..p4 | P(>=2) |
|---|---|---|---|---|---|
| 40465 | right | 0 (0) | 0 -> 2 | 0.28 0.02 0.66 0.03 0.01 | 0.70 |
| 7318 | right | 0 (0) | 0 -> 2 | 0.31 0.00 0.58 0.08 0.03 | 0.69 |
| 26938 | left | 0 (0) | 0 -> 2 | 0.31 0.02 0.56 0.10 0.01 | 0.67 |
| 17 | right | 1 (0) | 0 -> 2 | 0.25 0.08 0.66 0.00 0.00 | 0.67 |
| 41727 | left | 0 (0) | 0 -> 2 | 0.35 0.02 0.60 0.02 0.01 | 0.63 |
| 5276 | right | 1 (0) | 0 -> 2 | 0.36 0.03 0.61 0.01 0.00 | 0.62 |
| 38612 | left | 0 (0) | 0 -> 2 | 0.35 0.04 0.59 0.01 0.02 | 0.61 |
| 27507 | right | 0 (0) | 0 -> 3 | 0.31 0.08 0.26 0.29 0.06 | 0.61 |
| 39824 | left | 0 (0) | 0 -> 2 | 0.35 0.04 0.59 0.02 0.00 | 0.61 |
| 6318 | left | 0 (0) | 0 -> 2 | 0.26 0.15 0.52 0.07 0.01 | 0.60 |
