# metadata

Files that describe the raw data. They are small, written by hand and committed.

## sources.tsv

Where each raw file comes from. Columns: `name`; `url` (download link);
`md5` (checksum published by MedMNIST in `medmnist/info.py` for the 28 × 28
PathMNIST file, copied 2026-11-29); `dest` (where it goes in the project);
`license` (license of the data).

## checksums.sha256

SHA-256 checksum of every raw file we keep, computed by us after the provider's
md5 matched. Check with `sha256sum -c metadata/checksums.sha256`.

## classes.tsv

The nine tissue classes of PathMNIST: the integer `label` stored in the data
file and the `tissue` name, as listed by MedMNIST.

Source: Yang et al. (2023), *MedMNIST v2*, Scientific Data 10:41,
<https://doi.org/10.1038/s41597-022-01721-8>, data record
<https://doi.org/10.5281/zenodo.10519652>. PathMNIST is derived from
Kather et al. (2019), *PLOS Medicine* 16:e1002730,
<https://doi.org/10.1371/journal.pmed.1002730>, data record
<https://doi.org/10.5281/zenodo.1214456>.
