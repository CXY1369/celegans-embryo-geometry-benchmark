# Data, scores and protocols for the *C. elegans* embryo benchmark

This folder accompanies "Lookup baselines and locked tests for models of early *Caenorhabditis elegans* embryo geometry". It holds processed nuclear positions for 76 open records, the scores behind every comparison, and the rules fixed before scoring. The analysis code is in the rest of the repository, under the MIT licence. The files in this folder are under CC BY 4.0; see `LICENSE-DATA.md` for the sources to credit.

## Contents

| Path | Content |
|---|---|
| `trajectories/*.csv.gz` | Nuclear positions, one file per source |
| `trajectories/embryos.csv` | One row per record: frame interval, number of frames, handedness check |
| `scores/` | Scores for each embryo, model and block; values plotted in the figures (`S1_Data.csv`) |
| `protocols/PROTOCOLS.md` | English version of the protocols |
| `protocols/original_documents.csv` | SHA-256 of the original Chinese documents |
| `protocols/locks/` | Lock files written before five of the comparisons |
| `cmap/` | How to obtain and read the CMap data, with checksums. CMap data are not included |
| `SHA256SUMS` | Checksums of all files here. Check with `shasum -a 256 -c SHA256SUMS` |

## Trajectories

| File | Records | Rows | Position unit | Frame interval |
|---|---|---|---|---|
| `cshaper.csv.gz` | 17 | 425,236 | µm | 1.39 min |
| `standard_dataset_1.csv.gz` | 46 | 187,092 | normalised by its authors | landmarks, no times |
| `li2019_compressed.csv.gz` | 6 | 131,841 | µm | 1.25 min |
| `li2019_uncompressed.csv.gz` | 2 | 52,292 | µm | 1.25 min |
| `zenodo_16878148.csv.gz` | 5 | 652,087 | µm | 1.25 min |

Columns:

- `embryo`, `cell`: names as in the source.
- `frame`: frame number in the source; for Standard Dataset 1, the number of the landmark.
- `t_min`: minutes from the last four-cell frame. Earlier frames are negative. Empty for Standard Dataset 1.
- `ap`, `lr`, `dv`: position along the anterior–posterior, left–right and dorsal–ventral axes. The positive directions are posterior, right and dorsal.

Before use, note that:

- Standard Dataset 1 includes the 17 CShaper embryos (`also_in_cshaper` in `embryos.csv`). The 76 records are therefore not 76 independent embryos. Its coordinates should not be compared with values in µm.
- `ZD_RW10714_WT_20110724_1_s1_emb1` did not show the expected left–right arrangement. It was kept as it is and not reflected.
- The sources differ in mounting, strain, temperature and imaging. We did not rescale any of them.
- For Li et al. and Zenodo, only the embryos that were open during development are included. The other embryos of Li et al. are at the BioImage Archive (S-BIAD169). The other 45 Zenodo embryos were never opened by us and remain available for an independent test.

What we changed: we selected embryos, converted voxel indices to µm, and centred and rotated positions into a common body frame. For Standard Dataset 1 we only reordered the axes.

## Scores

Lower local and all-cell scores are better. Comparison numbers are those of S1 Table and `PROTOCOLS.md`.

- **Comparison 1.** One row per split, block, embryo and model.
- **Comparisons 2–6.** One row per stage. Average over the 20 stages first, then over blocks, then over embryos. The scores are normalised. The criterion of comparison 6 was set in µm, so its differences in µm are in a separate file. All-cell scores by stage were not saved for comparisons 2 and 3.
- **Comparisons 8 and 11.** Two frames per embryo. The criterion uses `local_score_um / scale_um`. The ratio of `distance_between_samples_um` to `distance_to_observation_um`, each divided by `scale_um` and averaged first, is the spread ratio.
- **Comparison 9.** `condition = main` is the tested rule. The decision used the 44 frames with 4 to 49 nuclei; later stages are descriptive.
- **Comparison 10.** `dice` is the tested rule; the other columns are references.
- **Comparison 7** was not run.

Models: `lookup_known_times`, `lookup_causal`, `lookup_correlated`, `lookup_linear` (linear pattern only), `lookup_correlated_linear` (comparison 3), `lookup_mixture`, `lookup_wider` and `lookup_correlated_wider` (descriptive versions), `learned_model`, `real_embryos` (training embryos used as samples), `free_motion`, `projection`, `force_model`, `feedback`.

## Lock files

Each lock file lists the settings, inputs and code versions that were fixed before scoring. The copies here have Chinese labels translated and local folder names removed, so their checksums differ from the originals. `index.csv` gives the checksum of each original and what was changed. In the code and lock files, "du" refers to the embryos of Li et al. (2019).
