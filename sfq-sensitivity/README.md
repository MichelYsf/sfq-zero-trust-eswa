# SFQ sensitivity analysis

This directory contains a separate synthetic experiment on the Security Friction Quotient. It examines how score direction, units, clipping, preferences and scenario assumptions affect policy order. The original simulator remains available in the repository root.

The example has no participant records or field outcomes. It cannot establish which authentication policy performs best in an organization. The results do not validate the original [preprint](https://arxiv.org/abs/2509.22663v1).

## Reproduce the results

The reference environment used CPython 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8 and GCC 14.2 with C++17 on Linux. In this directory, using a clean Python 3.12 environment with a C++17 compiler on PATH, run

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

Set CXX to a compiler executable if c++ is unavailable. The command builds into a temporary directory, compares all CSV and TeX outputs with the shipped files, and runs a second implementation. It reports any PDF byte differences separately because renderers and fonts can vary. The checks require normal Python execution with assertions enabled. No network is used after installation.

For just the computations, install NumPy and run `python study.py --out rerun --expand`. Use a fresh output directory. The optional flag writes all sampled input weights, with denominator 1,000, in draw order. To rebuild the figures, run `python display.py rerun`. To inspect a saved run, use `python verify.py rerun` and `python check_display.py rerun`. The verification scripts deliberately target the published configuration.

## Which inputs changed?

The historical inputs come from [this snapshot](https://github.com/MichelYsf/sfq-zero-trust-eswa/tree/fe518e194e8d16ca532046b2e426edb77ca5fa07). The optional provenance check uses PyYAML 6.0.3. Run `python check_inputs.py PATH_TO_SNAPSHOT` against an LF checkout of that commit. It verifies the four original file identifiers and every relevant input mapping. The experiment itself uses only design.json.

* P denotes password only, M risk-based MFA, D device compliance, K phishing-resistant MFA and C combined controls. Names label illustrative profiles. Mandatory controls and eligibility decisions lie outside the score.
* Physical input units in design.json are milliseconds, failure basis points per sign-in, hundredths of a prompt per user-week and tenths of a ticket per 100 user-weeks. Divide the failure field by 10,000 to get a fraction. Policy increments use the same units. The new reference fixes latency at 820 ms, uses no Gaussian noise and reads the old failure increments as percentage points. A 0.6-point increment means 60 basis points. This is an explicit assumption.
* Normalize each of the four costs against the fixed bounds after clipping. Exposure is the scenario-weighted mean of one minus assumed mitigation. Add its weighted value to the four weighted costs. Lower is preferred. The mitigation entries and scenario weights are illustrative. No event probabilities are estimated.
* In the units stress test only, multiply each failure increment by u between 1 and 100. The endpoint 100 emulates the old fraction interpretation. In the risk path, only the exposure weight varies and the other four split its complement equally. The paths are separate. Everything else uses u = 1 unless identified as historical.

## Reading the outputs

All result files are under [results](results/). Fractions are exact where shown.

| File | Meaning |
| --- | --- |
| profiles.csv | Normalized costs, reference score and stress endpoint. |
| crossings.csv, intervals.csv | Isolated crossing points and strict order inside each interval. First means lowest cost. |
| certificates.csv | One exact feasibility or exclusion record per strict order and domain. |
| radii.csv | First possible tie under separate disturbances, bracketed within 2 to the power of minus 48. A missing threshold is marked none. |
| orders.csv | All observed orders, counted without rounding. The grid histogram retains every distinct ordering and its multiplicity. |
| draws.csv | One ordered triple of outcome codes per fine-grid draw. |
| summary.csv | Exact first-place, full-order and paired counts plus the sum of squared per-draw pair counts. |
| historical.csv | Values transcribed from v1 Table 1 and analytical expectations for the public defaults and three cumulative changes. |
| figure-data.csv, PDF and TeX files | Exact coordinates, vector figures and numerical table rows. |

The grid includes every strictly positive integer composition of 20 into five parts. Divide by 20. There are 3,876 vectors on each axis. The joint grid uses their Cartesian product. The finer check draws 16,384 independent pairs of positive compositions of 1,000, with replacement across draws. Each composition is the five spacings from four uniformly chosen distinct interior cuts. CPython random.Random streams use seeds 250922663 for criteria and 20261228 for scenarios. The three analyses share draws. In weights the scenario mix is fixed, in mix the criterion weights are fixed, and in joint both vary. Grid coverage and simulated frequencies have no interpretation as preferences of actual organizations.

The reference order is K, C, D, P, M. Read each outcome code as ten base-three digits, left-padded with zeros, in pair order KC, KD, KP, KM, CD, CP, CM, DP, DM, PM. Digits 0, 1 and 2 indicate agreement, tie and reversal respectively. For full order, every pair must agree. For first place, a tie fails the unique-winner criterion. One observation for pairwise agreement is the number of preserved pairs in a draw divided by ten. There were no ties in the two finite designs.

## Check the proofs

For a proposed ordering, form four rows of costs, next minus previous. Under weights the five coordinates are the four normalized costs and exposure. Under mix each coordinate is a policy score for a pure scenario. Under joint the nine coordinates are the four costs and the five scenario residuals. The last five weights are the exposure weight times the scenario mixture. Normalize each certificate vector by its sum.

* **Possible** means the vector is nonnegative and every adjacent difference applied to it is strictly positive. The reported margin is the smallest difference.
* **Excluded** means a nonnegative combination of the four differences is componentwise nonpositive. The margin is the negative of the largest resulting coordinate. A strict ranking would force the same combination to be positive.

The radius for weights or mix uses half the L1 distance to its reference distribution. Joint allows both changes with one common bound on each. Mitigation allows an independent absolute error in each efficacy cell, clipped to [0,1], with both weight vectors fixed. Bounds for different pairs may require different perturbations.

The historical columns start with the public score using the complement of residual exposure. The next three replace that term with exposure, then set the failure noise to 0.10 percentage points, then interpret the increments as percentage points. All four use exp(-0.2) seconds as baseline latency. The calculation integrates the public distribution. It does not recover historical run files.

## Checks and provenance

The Python study uses exact fractions and integer score comparisons. The independent code path in verify.py and recount.cpp uses direct physical levels, separate enumeration, numerical quadrature and dual bounds. check_display.py checks every figure coordinate and generated table row. These are same-project computational checks. External replication and empirical validation remain separate tasks.

Code and documentation were prepared with AI assistance. Cite this directory with the precise repository commit used. The repository license applies.
