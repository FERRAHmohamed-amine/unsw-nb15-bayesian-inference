# Bayesian Attack Inference on UNSW-NB15

A worked application of **Bayes' Theorem** to real network flow data for interpretable intrusion detection.

## Overview

Given a single observation about a network flow (e.g., `service == dns`), this project computes the posterior probability that the flow is an attack using:

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

where:
- **A** = flow is an attack (`label == 1`)
- **N** = flow is normal (`label == 0`)
- **B** = observed feature (e.g., `service = dns`)

## Dataset

- **UNSW-NB15 testing set**: 82,332 flows × 45 features
- Prior class frequencies: **P(A) = 0.5506**, **P(N) = 0.4494**

## Key Results

| Evidence | P(B\|A) | P(B\|N) | P(B) | P(A\|B) | Direct Count |
|----------|---------|---------|------|---------|--------------|
| service = dns | 0.4037 | 0.0829 | 0.2595 | **0.8564** | 0.8564 |
| state = INT | 0.6547 | 0.1212 | 0.4149 | **0.8687** | 0.8687 |
| sttl = 254 | 0.8603 | 0.4067 | 0.6565 | **0.7216** | 0.7216 |
| proto = tcp | 0.3363 | 0.7526 | 0.5234 | **0.3538** | 0.3538 |
| service = http | 0.0943 | 0.1085 | 0.1007 | **0.5157** | 0.5157 |

**Key finding**: Observing `service = dns` raises the attack probability from 0.5506 to 0.8564 (+30.6 percentage points). Bayes' formula and direct empirical counts agree exactly.

## Interpretation

The direction of belief update is governed by the **likelihood ratio** `P(B|A) / P(B|N)`:

- `state = INT` (ratio 5.40) — strong attack indicator
- `service = dns` (ratio 4.87) — strong attack indicator
- `sttl = 254` (ratio 2.12) — moderate indicator
- `service = http` (ratio 0.87) — almost neutral
- `proto = tcp` (ratio 0.45) — evidence **against** attack

**Rule of thumb**:  
- `P(A|B) > P(A)` → evidence raises belief  
- `P(A|B) < P(A)` → evidence lowers belief

## Reproducibility

```python
import pandas as pd

df = pd.read_csv('UNSW_NB15_testing-set.csv')
A = df['label'] == 1
N = ~A
P_A, P_N = A.mean(), N.mean()

def bayes(B, name):
    pBA = (B & A).sum() / A.sum()      # P(B|A)
    pBN = (B & N).sum() / N.sum()      # P(B|N)
    pB = pBA * P_A + pBN * P_N          # P(B)
    return dict(
        evidence=name,
        P_B_given_A=pBA,
        P_B_given_N=pBN,
        P_B=pB,
        P_A_given_B=pBA * P_A / pB,
        direct=(A & B).sum() / B.sum()
    )
