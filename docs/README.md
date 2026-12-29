# Historical SFQ manuscripts

These two journal-formatted drafts repeat the unsupported simulation results, the 95.5% ranking-stability figure and the field comparisons from [arXiv v1](https://arxiv.org/abs/2509.22663v1). Do not use them as evidence of policy effectiveness or field validation.

The earlier drafts are preserved in Git history for inspection. The journal names identify the formats used for the drafts. Neither draft is a published journal article.

- [Computers & Security draft at a5c3763f32a1](https://github.com/MichelYsf/sfq-zero-trust-eswa/blob/a5c3763f32a157e1e30a221ba26e107b29458c4e/docs/main_elsarticle.tex)
- [Expert Systems with Applications draft at a5c3763f32a1](https://github.com/MichelYsf/sfq-zero-trust-eswa/blob/a5c3763f32a157e1e30a221ba26e107b29458c4e/docs/main_elsarticle_updated.tex)

## Evidence and availability

The released simulator produces draws of policy-level summaries. Its inputs do not establish a measured mitigation rate. The repository cannot substantiate the field comparison, the handling of the reported field data or the original numerical results. The Expert Systems draft also describes synthetic authentication data and Jupyter notebooks for reproducing the original results. The linked snapshot contains neither an authentication-event dataset nor those notebooks. The [analysis example](../notebooks/README.md) operates on newly simulated policy summaries.

Reference 8 in v1 misstates the authors, venue and year. The correct source is Juan Lang, Alexei Czeskis, Dirk Balfanz, Marius Schilder and Sampath Srinivas, [Security Keys: Practical Cryptographic Second Factors for the Modern Web](https://doi.org/10.1007/978-3-662-54970-4_25), Financial Cryptography and Data Security, FC 2016, LNCS 9603, pp. 422–440. That study concerns a separate deployment.

See the [historical figures](../figures/README.md) and the [separate synthetic sensitivity analysis](../sfq-sensitivity/README.md).
