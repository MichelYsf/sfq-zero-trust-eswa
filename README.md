# Security Friction Quotient (SFQ) for Zero Trust identity policy

[Preprint v1](https://arxiv.org/abs/2509.22663v1) · [Paper DOI](https://doi.org/10.48550/arXiv.2509.22663) · [Author ORCID](https://orcid.org/0009-0000-0664-8228)

## Evidence limits for version 1

**Do not rely on Table 1, Figures 1–3 or Section 5.2 of the original preprint for numerical or field conclusions.** The available records do not substantiate the simulation comparisons, effect sizes, uncertainty intervals, 95.5% stability figure or claim of empirical validation. The two earlier manuscript drafts and three original figures are preserved in Git history. See the [manuscript notes and source correction](docs/README.md) and [figure notes](figures/README.md).

This repository contains a simplified Monte Carlo model for comparing identity policies. The model combines sign-in latency, the failure rate, additional prompts, helpdesk workload and a scenario-based measure of risk.

## Separate sensitivity experiment

[Code, inputs and checked results](sfq-sensitivity/) for a corrected cost formulation are available with [reproduction instructions](sfq-sensitivity/README.md). This experiment uses hypothetical policy profiles. It tests how assumptions affect rankings and provides no field validation of v1.

## What the original implementation measures

**The default configuration does not reproduce Table 1 of v1.** The scripts can be used to inspect the public model. The original run records would be needed to establish the source of the manuscript values. The [earlier repository snapshot](https://github.com/MichelYsf/sfq-zero-trust-eswa/tree/fe518e194e8d16ca532046b2e426edb77ca5fa07) remains available.

- The calculator estimates residual risk R as the weighted sum of one minus each scenario’s mitigation effectiveness. The score uses **1 − R**. Holding the other inputs fixed, reducing R increases the score when the risk weight is positive. A lower score alone does not establish a safer policy.
- The simulator uses a fixed median latency and perturbs four policy-level inputs. It does not generate user sign-in histories. Population size and the horizon do not control this loop.
- Failure rates use fractions. The default noise scale of 0.10 means 10 percentage points. Several policy increments exceed the configured cap of 0.20 before clipping. The paper describes a different noise scale.
- Each policy has 2,000 draws by default. The simulator combines scenarios before sampling. The displayed lower and upper bounds are empirical draw percentiles, despite the “CI” label. They do not give a bootstrap confidence interval for the mean.
- The default generator is unseeded. Save the draw file and the commit identifier when comparing runs. The repository contains no individual deployment records. The numerical mitigation inputs are assumptions. There is no documented mapping from each value to guidance, vendor evidence or expert elicitation.

## Run the original model

Use Python 3.9 or later in a clean environment. From the directory where you want to clone the project, run

```bash
git clone https://github.com/MichelYsf/sfq-zero-trust-eswa.git
cd sfq-zero-trust-eswa
python -m pip install -r requirements.txt
python -m src.monte_carlo_sim
```

The last command writes one row per draw to `data/simulation_results.csv`. Copy an existing results file before rerunning. See the [analysis notes](notebooks/README.md) for an example that distinguishes full-order stability from pairwise agreement.

| Resource | Contents |
| --- | --- |
| [Calculator](src/sfq_calculator.py) | Clipping, normalization, scenario weighting and the score |
| [Simulator](src/monte_carlo_sim.py) | Policy draws and summary statistics |
| [Policy inputs](src/policy_definitions.yaml) | Additive changes and assumed mitigation effectiveness |
| [Parameters](data/simulation_parameters.yaml) | Baselines, bounds, noise and weights |
| [Figure notes](figures/README.md) and [manuscript notes](docs/README.md) | Historical versions and limits on reuse |

## Citation

Use [CITATION.cff](CITATION.cff) for the software and record the commit used. The entry below identifies version 1 by its original title and byline. Its empirical claim is unsupported.

```bibtex
@misc{youssef2025sfq,
  author        = {Michel Youssef},
  title         = {Security Friction Quotient for Zero Trust Identity Policy with Empirical Validation},
  year          = {2025},
  eprint        = {2509.22663},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  doi           = {10.48550/arXiv.2509.22663},
  url           = {https://arxiv.org/abs/2509.22663}
}
```
