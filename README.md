# Systematic Vulnerability Audit of Post-Hoc XAI under Common Corruptions

Analysis pipeline and statistical scripts for the factorial audit of five
post-hoc attribution methods (Integrated Gradients, Grad-CAM, SmoothGrad,
GradientSHAP, LIME) under fifteen common corruptions at five severity levels
on CIFAR-10-C and CIFAR-100-C, evaluated across ResNet-50 and Vision
Transformer (ViT-B/16) classifiers.

> **Associated paper:** Kim, M. "Systematic Vulnerability Audit of Post-Hoc
> XAI under Common Corruptions: A Factor Analysis Across Vision Benchmarks."
> *Applied Intelligence* (under review, 2026).

## What is in this repository

```
paper2-xai-corruption-audit/
├── scripts/
│   ├── pipeline/          # Main computation (attribution + stability metrics)
│   │   ├── auto_pipeline.py              CIFAR-10-C end-to-end driver
│   │   ├── auto_cifar100c_pipeline.py    CIFAR-100-C end-to-end driver
│   │   ├── data_download.py              Hendrycks benchmark fetcher
│   │   ├── env_verify.py                 environment sanity check
│   │   └── pipeline_test.py              unit tests for the pipeline
│   ├── analysis/          # Statistical analysis
│   │   ├── metrics.py                    five stability metrics (Spearman,
│   │   │                                  rank agreement, sign agreement,
│   │   │                                  L2, Jensen-Shannon)
│   │   ├── analyze_phase1.py             Phase 1 IG baseline aggregation
│   │   ├── analyze_phase2.py             Phase 2 five-method comparison
│   │   ├── analyze_vit_and_h3.py         ViT + H3 architecture analysis
│   │   ├── run_anova.py                  two-way factorial ANOVA
│   │   ├── run_full_anova.py             full factorial ANOVA across the grid
│   │   ├── run_friedman.py               non-parametric robustness check
│   │   ├── run_bootstrap_tukey.py        bootstrap Tukey HSD post-hoc
│   │   ├── run_mixed_effects.py          linear mixed-effects model + ICC
│   │   ├── run_advanced_stats.py         TOST equivalence test, effect sizes
│   │   └── run_gradshap_ablation.py      GradientSHAP sensitivity ablation
│   ├── figures/           # Figure generation (matplotlib → PDF)
│   │   ├── generate_figures.py           Figures 1–5 for the manuscript
│   │   ├── make_figures.py               legacy multi-figure driver
│   │   └── make_figure1.py               single-figure reference
│   └── models/            # Classifier loading + verification
│       ├── models.py                     ResNet-50 + ViT-B/16 wrappers
│       ├── run_experiment.py             experiment runner
│       └── verify_vit_checkpoint.py      ViT checkpoint validator
├── results/               # Aggregated JSON (ANOVA, Friedman, bootstrap, ...)
├── requirements.txt       # Python dependencies
├── CITATION.cff           # citation metadata
├── LICENSE                # MIT License
└── README.md              # this file
```

## Raw data and attribution arrays are not included

**Why this repository does not ship raw tensors.**

- The CIFAR-10-C and CIFAR-100-C benchmarks are already publicly distributed
  by Hendrycks & Dietterich (2019) via Zenodo: see `scripts/pipeline/data_download.py`
  or fetch directly from DOIs `10.5281/zenodo.2535967` (CIFAR-10-C, 2.9 GB)
  and `10.5281/zenodo.3555552` (CIFAR-100-C, 2.9 GB).
- The 760,000 clean–corrupted attribution pairs that underlie every number in
  the Results section occupy roughly 120 GB in aggregate and are not deposited
  here. Full numerical reproduction requires re-running the pipeline on the
  benchmarks above.
- Aggregated statistics (ANOVA tables, Friedman ranks, bootstrap CIs,
  mixed-effects ICCs, TOST equivalence tests) are shipped in `results/` as JSON.

## How to reproduce the paper's numbers

### 1. Environment

Tested on Python 3.10–3.12, PyTorch 2.1+, CUDA 12.x with NVIDIA RTX 3080 Ti
(12 GB VRAM). CPU-only reproduction is possible but approximately 50× slower.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/pipeline/env_verify.py
```

### 2. Download the benchmarks

```bash
python scripts/pipeline/data_download.py --out ./data
```

Or download manually from Zenodo (links above) and extract into `./data/cifar10c/`
and `./data/cifar100c/`.

### 3. Verify classifier checkpoints

The paper uses the public Hugging Face checkpoints
`edadaltocg/resnet50_cifar10`, `edadaltocg/resnet50_cifar100`,
`edadaltocg/vit_base_patch16_224_in21k_ft_cifar10`,
and `edadaltocg/vit_base_patch16_224_in21k_ft_cifar100`.

```bash
python scripts/models/verify_vit_checkpoint.py
```

### 4. Run the attribution pipeline

```bash
python scripts/pipeline/auto_pipeline.py --dataset cifar10c --method ig \
  --severity 1,2,3,4,5 --seed 0
python scripts/pipeline/auto_cifar100c_pipeline.py --method smoothgrad \
  --severity 1,2,3,4,5 --seed 0
```

Repeat the call for each of the five attribution methods (`ig`, `gradcam`,
`smoothgrad`, `gradshap`, `lime`) and both architectures. The scripts write
per-cell Spearman, rank-agreement, sign-agreement, L2, and Jensen–Shannon
metrics as JSON under `results/`.

### 5. Run the statistical analysis

```bash
python scripts/analysis/analyze_phase1.py
python scripts/analysis/analyze_phase2.py
python scripts/analysis/run_full_anova.py
python scripts/analysis/run_friedman.py
python scripts/analysis/run_bootstrap_tukey.py
python scripts/analysis/run_mixed_effects.py
python scripts/analysis/run_advanced_stats.py
```

### 6. Regenerate the figures

```bash
PAPER2_RESULTS_DIR=./results python scripts/figures/generate_figures.py
```

This writes `Fig1.pdf`–`Fig5.pdf` alongside the script. Figures are shipped
at 300 dpi CMYK, sized to the Applied Intelligence two-column text width.

## Seeds, versions, and reproducibility

- Random seed: `0` (fixed in every script; PyTorch + NumPy + Python).
- Library pins: see `requirements.txt`.
- GPU driver during the production run: NVIDIA 565.x, CUDA 12.4.
- Operating system during production: Windows 11 Pro 25H2.

Minor floating-point drift between runs on different GPUs is expected in the
third decimal place. Aggregate findings (all four hypotheses, all effect
sizes, the 96 % cell-consistency figure) are robust to this drift.

## Hardware footprint

A full run of the factor grid (five methods × fifteen corruptions × five
severities × two classifiers × two datasets) takes approximately 120 GPU-hours
on a single RTX 3080 Ti. LIME is by far the slowest contributor because it
fits a local surrogate model per explained image.

## Citation

If you use this code, please cite the accompanying paper. `CITATION.cff`
contains the citation metadata; GitHub will render a `Cite this repository`
button in the sidebar.

## License

MIT License — see `LICENSE`. CIFAR-10/100 and the corruption benchmarks are
distributed under their own licenses by the original authors.

## Contact

Minyeong Kim — `win198@naver.com` — Independent Researcher, Seoul, South Korea.
