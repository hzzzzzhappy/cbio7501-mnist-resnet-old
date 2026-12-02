# Colorectal tissue classification across clinical centers

[![Reproduce](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet/actions/workflows/reproduce.yml/badge.svg)](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet/actions/workflows/reproduce.yml)

A small residual network (ResNet) learns to tell apart nine types of colorectal
tissue in 28 × 28 H&E-stained patches from PathMNIST. It is trained on patches
from one clinical center and tested on patches from a different center.
Question: how accurate is it in the new center, and which tissue types does it
confuse? A confusion matrix answers the second part.

CBIO7501 (Reproducible and Open Science) capstone. One-page project
description: [`capstone-proposal.md`](capstone-proposal.md).

Author: Hanzhe Liang ([@hzzzzzhappy](https://github.com/hzzzzzhappy))

## Publication

None. The data come from Yang et al. (2023), *Scientific Data* 10:41,
<https://doi.org/10.1038/s41597-022-01721-8>, and Kather et al. (2019),
*PLOS Medicine* 16:e1002730, <https://doi.org/10.1371/journal.pmed.1002730>.

## Reproduce the results

Requirements: [Pixi](https://pixi.prefix.dev/latest/) (0.60 or newer), Git and
an internet connection. Linux (x86-64), macOS (Apple Silicon) or Windows
(x86-64, in Git Bash). No other installation is needed.

```bash
git clone https://github.com/hzzzzzhappy/cbio7501-mnist-resnet.git
cd cbio7501-mnist-resnet
pixi install --locked
pixi run reproduce
```

`pixi run reproduce` installs the exact software versions in `pixi.lock`,
downloads PathMNIST and checks its checksums (`pixi run download`), trains the
ResNet with the settings in `config/config.yaml` (`pixi run train`) and renders
the report (`pixi run report`). The GitHub Action
[`reproduce.yml`](.github/workflows/reproduce.yml) runs the same command on a
fresh Linux machine on every push.

Other entry points: `pixi run smoke` (a 10-second check of the environment and
model on synthetic inputs), `pixi task list` (all tasks).

### Windows reviewer quick start

Use Git Bash on 64-bit Windows. If Git or Pixi is missing, install it from
PowerShell, then reopen Git Bash:

```powershell
winget install --id Git.Git -e
winget install --id prefix-dev.pixi -e
```

Then, in the repository folder (or in an empty folder, with only the script
downloaded from
[here](https://raw.githubusercontent.com/hzzzzzhappy/cbio7501-mnist-resnet/main/reproduce-windows.sh)):

```bash
bash reproduce-windows.sh          # full run, prints the test accuracy
bash reproduce-windows.sh --smoke  # quick installation check
```

## Hardware

A laptop is enough; no GPU is used. Measured on 2026-11-29 on a 2-core x86-64
Linux machine: 2.5 GB of disk for the software environment, 206 MB for the raw
data, about 1 GB of memory; training takes about 8 minutes and the report
about 10 seconds. On a 4-core GitHub Actions runner training takes about
2.5 minutes and the whole `pixi run reproduce` about 5 minutes (the number of
threads is set in `config/config.yaml`).

## Outputs

| Path | Content |
|------|---------|
| `reports/pathmnist-report.html` | The report: data, method, training curve, confusion matrix, per-class recall, most frequent errors, software versions |
| `results/metrics.json` | All numbers behind the report: accuracy and macro-F1 on validation and test, per-class recall and precision, test confusion matrix, five most frequent errors |

**Expected results** (seed 7501, 5 epochs, 4 threads, measured on linux-64):

| | Validation (same center) | Test (other center) |
|---|---:|---:|
| Accuracy | 95.70% | 84.72% |
| Macro-F1 | 0.957 | 0.800 |

The most frequent test error is adipose predicted as smooth muscle (165 of
7,180 patches). The least well recognized class in the new center is
cancer-associated stroma (recall 42%), most often predicted as debris.

Rerunning on the same machine gives byte-identical `results/metrics.json`: the
seed is fixed and PyTorch runs in deterministic mode. On a different CPU,
operating system or thread count the floating-point arithmetic takes a
different path, and the numbers change. Measured so far:

| Run | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| linux-64, 2 cores, 4 threads (table above) | 95.70% | 84.72% | 0.800 |
| Same machine, 1 thread | 95.90% | 81.98% | 0.758 |
| GitHub Actions `ubuntu-latest` ([Reproduce run](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet/actions/runs/46297151458)) | 95.82% | 81.87% | 0.775 |

All three runs have the same most frequent error (adipose predicted as smooth
muscle). So treat a **validation accuracy of 95–96.5%** and a **test accuracy
of about 80–87%** as a successful reproduction. The test number varies much more than the validation number:
accuracy in a new center is sensitive to small differences in the trained
weights, which is itself a finding of this project.

## Data

PathMNIST from MedMNIST v2, Zenodo record
<https://doi.org/10.5281/zenodo.10519652> (file `pathmnist.npz`, 28 × 28,
CC BY 4.0): 89,996 training and 10,004 validation patches from
NCT-CRC-HE-100K and 7,180 test patches from CRC-VAL-HE-7K, a different
clinical center (original data: <https://doi.org/10.5281/zenodo.1214456>).
The download link, the provider's md5 and our sha256 are in `metadata/`; the
nine tissue classes are in `metadata/classes.tsv`.

**Data availability.** All data used here are public and are downloaded by
`pixi run download`; they are not stored in this repository. No new data were
generated apart from the results, which `pixi run reproduce` rebuilds.

## Repository contents

| Path | Content |
|------|---------|
| `config/` | `config.yaml`: every setting of the analysis |
| `data/raw/` | Raw data, downloaded and made read-only (not in Git) |
| `metadata/` | Data source, checksums, tissue class names |
| `scripts/` | `download_data.py`, `train_resnet.py` |
| `reports/` | Quarto report source and its references |
| `results/` | Generated results (not in Git) |
| `.github/workflows/` | `reproduce.yml` (every push); `windows-review.yml` (manual, Windows) |
| `pixi.toml`, `pixi.lock` | Software environment and tasks |
| `reproduce-windows.sh` | One-command reproduction in Windows Git Bash |

## Cite

See [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository"). Please
also cite MedMNIST v2 and Kather et al. (2019) for the data.

## License

Code: MIT ([`LICENSE`](LICENSE)). Report text and figures: CC BY 4.0. Data:
PathMNIST is CC BY 4.0 (see Data); it is not redistributed here.

## Contact

Questions and problems: open an issue on GitHub.
