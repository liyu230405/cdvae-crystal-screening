# CDVAE Crystal Generation Benchmark & DFT Pre-screening

This repository turns raw CDVAE crystal generation outputs into a reproducible
evaluation and candidate-screening workflow. The emphasis is not "more CIFs";
it is deciding which generated structures are worth sending to expensive DFT
validation.

> 中文简介：项目覆盖 `Perov-5`、`Carbon-24` 与 `MP-20`，在 13 个训练
> checkpoint、基线及 smoke-test 运行中累计整理 2,442 个 CIF 结构，并建立
> 文件可用性、几何/化学合理性、Valid/Unique/Novel/VUN、分布拟合和
> CHGNet 代理评估组成的多层筛选流程。

## What I added

- A batch benchmark for parseability, composition validity, structural
  validity, uniqueness, novelty, VUN and distribution fit.
- Geometry and chemistry hard filters for rejecting obvious failures before
  expensive calculations.
- CHGNet energy/force scoring and optional relaxation as an MLIP proxy layer.
- Cross-checkpoint experiments on Perov-5, Carbon-24 and MP-20.
- A reproducible result package with summary JSON files and representative CIF
  samples, without committing large checkpoints or raw training logs.

The underlying CDVAE model implementation is based on the upstream
[`txie-93/cdvae`](https://github.com/txie-93/cdvae) project. See
[Attribution](#attribution) and [LICENSE](LICENSE).

## Key results

| Dataset / checkpoint | Generated | Valid | Strict VUN | Main observation |
| --- | ---: | ---: | ---: | --- |
| Perov-5 / 5k | 256 | 99.22% | 87.50% | Best cost-performance checkpoint; later gains are marginal |
| Perov-5 / 50k | 512 | 99.02% | 88.09% | 10x more steps than 5k for only a small Strict VUN gain |
| Carbon-24 / 20k | 256 | 98.44% | 16.41% | High validity does not imply useful diversity or novelty |
| MP-20 / 2k | 64 | 48.44% | 43.75% | Best high-recall checkpoint in the completed MP-20 sweep |
| MP-20 / 20k | 64 | 40.63% | 35.94% | Longer training did not monotonically improve generation |

![Checkpoint benchmark overview](assets/benchmark_overview.svg)

The complete machine-readable summaries are in
[`results/benchmarks`](results/benchmarks). CHGNet and physical-proxy summaries
are in [`results/proxies`](results/proxies).

## Evaluation layers

1. **File validity** - CIF parsing and structure construction.
2. **Geometry** - lattice sanity, density, volume per atom, minimum distance and
   radius-collision checks.
3. **Chemistry** - SMACT composition validity and oxidation-state heuristics.
4. **Exploration value** - unique structures, novel structures, VUN and Strict
   VUN.
5. **Distribution fit** - density, volume, site count and element coverage
   against the training set.
6. **Physical proxy** - CHGNet energy, force and optional relaxation before DFT.

CHGNet and Ewald results are proxy metrics. They are not DFT calculations and
must not be interpreted as proof of thermodynamic stability.

## Repository layout

```text
assets/                    Figures used in the project
cdvae/                     MIT-licensed upstream model code used by the runs
conf/                      Hydra experiment configurations
data/perov_5_tiny/         Small smoke-test split only
examples/generated/        Representative generated CIFs
results/benchmarks/        Per-checkpoint benchmark summaries
results/proxies/           Physical and CHGNet proxy summaries
scripts/                   Training, export, evaluation and plotting tools
```

Large training datasets, model checkpoints, generated bulk CIFs and raw logs
are intentionally excluded. They are reproducible artifacts, not source code,
and would make the portfolio repository harder to inspect.

## Quick start: benchmark existing CIFs

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-benchmark.txt

python scripts/evaluate_cif_quality.py \
  --cif_dir examples/generated/perov_5 \
  --out_json results/demo_quality.json \
  --out_csv results/demo_quality.csv
```

For uniqueness/novelty benchmarking, provide the corresponding training CSV:

```bash
python scripts/crystalgen_benchmark.py \
  --exp_name demo_perov \
  --dataset perov \
  --cif_dir examples/generated/perov_5 \
  --quality_json results/demo_quality.json \
  --quality_csv results/demo_quality.csv \
  --train_csv data/perov_5_tiny/train.csv \
  --out_dir results/demo_benchmark \
  --train_limit 0
```

CHGNet proxy evaluation is optional because it installs PyTorch and model
dependencies:

```bash
pip install chgnet
python scripts/evaluate_chgnet_proxy.py examples/generated/perov_5 \
  --device cpu \
  --out-json results/demo_chgnet.json \
  --out-csv results/demo_chgnet.csv \
  --summary-json results/demo_chgnet_summary.json
```

Regenerate the dependency-free SVG overview chart:

```bash
python scripts/build_summary_chart.py
```

## Attribution

The CDVAE model code in `cdvae/` and its base configurations are derived from:

> Tian Xie, Xiang Fu, Octavian-Eugen Ganea, Regina Barzilay and Tommi Jaakkola.
> "Crystal Diffusion Variational Autoencoder for Periodic Material Generation."
> ICLR 2022.

Upstream repository: <https://github.com/txie-93/cdvae>

The upstream project is released under the MIT License. The original copyright
notice is preserved in [LICENSE](LICENSE). This repository's original
contribution is the experiment orchestration, benchmark, proxy-evaluation and
result-packaging workflow described above.
