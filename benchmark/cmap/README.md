# Using the CMap nuclear positions

This repository does not contain CMap data. Please cite the original study:

> Guan G, Li Z, Ma Y, Ye P, Cao J, Wong MK, et al. Cell lineage-resolved embryonic morphological map reveals signaling associated with cell fate and size asymmetry. Nat Commun. 2025;16: 3700. doi: 10.1038/s41467-025-58878-0

## Obtaining the files

1. Start from the authors' figshare entry: https://doi.org/10.6084/m9.figshare.24768921. Its description links to a folder with the embryo data. On 22 December 2026 that folder did not open without an invitation.
2. If it does not open, ask the corresponding authors listed in the paper for the nuclear position files ("Dataset nucLoc", subset "Dataset E"). Our copy came from the authors in this way. We have not confirmed that the figshare folder holds the same files; the checksums below settle this.

## Layout

Place the files in `data/raw_archive/cmap_nucloc_E/`, one folder per embryo and one file per time point:

```
WT_Sample1/WT_Sample1_001_nucLoc.csv
MT_lag-1_Sample1/MT_lag-1_Sample1_001_nucLoc.csv
```

There are 2,340 files for 12 embryos: `WT_Sample1` to `WT_Sample8`, `MT_lag-1_Sample1` and `2`, and `MT_pop-1_Sample1` and `2`. Compare them with `cmap_nucloc_E.manifest.sha256`, which gives the SHA-256 checksum, path and size in bytes of each file.

## Reading the files

- Columns: `nucleus_label, nucleus_name, x_256, y_356, z_214, volume, surface, note`.
- Positions are voxel indices. We multiplied them by 0.18 µm, which we derived from the image sizes in the paper.
- The names `x_256` and `y_356` are the reverse of the axis names in the paper. Do not infer body axes from the column names; our code derives them from named cells.
- Rows with empty coordinates and the note `mother` are cells that are dividing.
- Time steps differ between embryos (1.403 to 1.449 min). The values are in `DT` in `src/embryo4d/external/cmap.py`, which also reads and converts the files.
