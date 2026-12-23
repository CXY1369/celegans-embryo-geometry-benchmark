# Lookup baselines and locked tests for models of early *C. elegans* embryo geometry

Code, data and scores for the manuscript of the same name (in preparation; results are not yet peer reviewed).

Xingyu Chen, Michael Zhang and co-authors, The University of Texas at Dallas

## The paper in brief

**Question.** Early *C. elegans* development is so reproducible that the average position of a named cell in other embryos already predicts a new embryo well. A model of embryo geometry can therefore score well without learning anything beyond that average. Which modelling ideas do better than a simple lookup when the rules are fixed before scoring?

**Approach.** We brought 80 open records from six sources into one format, built lookup baselines, and compared each idea with a lookup or its own control. Criteria, code version and inputs were recorded before each formal comparison. These locks were internal records, not entries in a public registry.

**Results.** Three of the ten completed comparisons met their criteria.

| # | Idea tested | Compared with | Embryos | Type | Main result | Outcome |
|---|---|---|---|---|---|---|
| 1 | Learned model | Lookup | 17 CShaper | internal | +0.0035 | not met |
| 2 | Correlated neighbours | Causal lookup | 13 CShaper | internal probe | −0.0112 | met |
| 3 | Correlated neighbours with linear pattern | Correlated lookup | 13 CShaper | internal probe | +0.0018 | not met |
| 4 | Correlated neighbours | Causal lookup | 21 Li et al., compressed | **external** | +0.0024 | **not met** |
| 5 | Correlated neighbours | Causal lookup | 8 Li et al., uncompressed | within source | −0.0098 | met |
| 6 | Correlated neighbours | Causal lookup | 8 CMap | within source | −0.027 µm | met |
| 7 | Correlated neighbours | Causal lookup | 45 Zenodo | within source | – | not run |
| 8 | Forces between nuclei | Projection | 17 CShaper | internal | −0.0107; upper bound +0.0099 | no gain shown |
| 9 | Cell shapes | Segmentation | 17 CShaper | reconstruction | Dice 0.83 | not met |
| 10 | Occupied space | Segmentation | 17 CShaper | reconstruction | Dice 0.90–0.91 | not met |
| 11 | Shape feedback | No feedback | 17 CShaper | internal | spread ratio 0.48 (0.50 required) | rejected |

Negative differences favour the idea. Values on different scales should not be compared in size.

**What it means.** A lookup is hard to beat. Modelling neighbours that deviate together helped only when it was refitted within a source, and the frozen version failed on another source. New models should be compared with a lookup fitted to the same embryos, and with a score that penalises samples that are too alike. The results do not show that forces between cells are unimportant, and this is not a generative model of the whole embryo.

## Contents

| Path | Content |
|---|---|
| `benchmark/` | Harmonised nuclear positions of 76 open records, scores, protocols, lock files and a guide to the CMap data. Start with `benchmark/README.md` |
| `benchmark/recompute_results.py` | Recomputes the main numbers in the table above from the saved scores |
| `figures/` | Script that drew the figures |
| `src/embryo4d/`, `scripts/` | Analysis code and the runner of each comparison |
| `configs/` | Settings and input checksums |
| `tests/` | Automated tests |

## Start here

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python benchmark/recompute_results.py
python -m pytest
```

`recompute_results.py` needs only the files in this repository. Tests that need source data, run outputs or the original protocols are skipped. The full test suite takes several minutes. One test, `test_paths_and_exclusive_start`, passes alone but fails when its whole file is run; it does the same in the original repository and does not affect any result. Repeating a full comparison also needs the source images and tracking tables, which are not included; `benchmark/LICENSE-DATA.md` lists where to get them. `figures/figs_plos.py` reads the complete run outputs, which are not included either; every plotted value is in `benchmark/scores/S1_Data.csv`.

## Code version of each comparison

The project was developed in another repository, which is not public. For each comparison, the code as it was then is stored here under a tag, for example `git checkout comparison-04`. "Original version" is the commit identifier in that repository, as written in the lock files and run records; it cannot be looked up on GitHub.

| Comparison | Tag | Original version | Runner |
|---|---|---|---|
| 1 | `comparison-01` | `0f76290` | `scripts/run_m2_gate.py` |
| 2 | `comparison-02` | `ed82ec9` | `scripts/run_m2_l0_corr_probe.py` |
| 3 | `comparison-03` | `6082fca` | `scripts/run_m2_l0_mix_probe.py` |
| 4 | `comparison-04` | `e0af0b5` | `scripts/run_du_confirmation.py` |
| 5 | `comparison-05` | `46862d5` | `scripts/run_du_uncompressed.py` |
| 6 | `comparison-06` | `f272b5e` | `scripts/run_cmap_v2_final.py` |
| 7 (not run) | `comparison-07` | `47e13ee` | `scripts/run_zenodo50.py` |
| 8 | `comparison-08` | `65bea1e` | `scripts/run_three_arm_eval.py` |
| 9 | `comparison-09` | `863b381` | `scripts/run_static_free_boundary.py` |
| 10 | `comparison-10` | `cf7db4a` | `scripts/run_fg_screen.py` |
| 11 | `comparison-11` | `a7cebc2` | `scripts/run_shape_feedback.py` |

The tagged versions leave out the web pages of the browser viewer, one test of them, and internal notes of the original repository. All other files are unchanged. Dates of the original versions are in the commit messages.

Some comments, messages and output labels in the code are in Chinese, and some name internal documents that are not included. We left them as they were because many of these files were fixed by checksum before scoring. In the code, "du" refers to the embryos of Li et al. (2019).

## Licence

Code: MIT (`LICENSE`). Data in `benchmark/`: CC BY 4.0; please credit the original sources listed in `benchmark/LICENSE-DATA.md`. CMap data are not included.
