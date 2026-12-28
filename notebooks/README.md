# Analysis of public SFQ draws

Run `python -m src.monte_carlo_sim` in the repository root. Then run the following Python example from that same directory. It summarizes the generated CSV and tests weight sensitivity on the five fixed policy means. It does not reconstruct the original manuscript figures.

```python
from itertools import combinations
import numpy as np
import pandas as pd

runs = pd.read_csv("data/simulation_results.csv")
runs["mitigation"] = 1.0 - runs["residual_risk"]
cols = ["latency_norm", "failure_norm", "prompts_norm", "helpdesk_norm", "mitigation"]
means = runs.groupby("policy", sort=True)[cols].mean()
summary = runs.groupby("policy", sort=True)["sfq"].agg(
    mean="mean", draw_p025=lambda s: s.quantile(.025),
    draw_p975=lambda s: s.quantile(.975), draws="size"
)
print(summary.sort_values("mean"))

# The public default gives each of the five components weight 0.2.
x = means.to_numpy()
base = x @ np.full(5, .2)
np.testing.assert_allclose(base, summary["mean"].to_numpy(), atol=1e-12)
rng = np.random.default_rng(20261227)
weights = rng.dirichlet(np.ones(5), size=10000)
scores = weights @ x.T
pairs = list(combinations(range(len(base)), 2))
left, right = np.array(pairs).T
initial = np.sign(base[left] - base[right])
sampled = np.sign(scores[:, left] - scores[:, right])
agree = sampled == initial
print("Equal-weight order, lowest first", means.index[base.argsort()].tolist())
print("Fraction of draws preserving all comparisons", agree.all(axis=1).mean())
print("Fraction of pair comparisons preserved", agree.mean())
```

A tie is preserved only if both scores remain tied. With five policies, each weight draw contributes ten pair comparisons and one full-order check. Only the weight draws are seeded here. Keep the CSV fixed when repeating this example.

The draw percentiles summarize dispersion across runs. They are distinct from the uncertainty of the sample mean. In the historical implementation, the last component is mitigation, so the order describes numerical scores only.

[Earlier analysis instructions](https://github.com/MichelYsf/sfq-zero-trust-eswa/blob/fe518e194e8d16ca532046b2e426edb77ca5fa07/notebooks/README.md)
