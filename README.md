# CDVAE crystal generation benchmark

How sensitive is a novelty score to the reference set? Does a high score identify candidates that pass a separate physical screen?

基于 CDVAE 的晶体生成评测与 DFT 前筛项目。覆盖 Perov-5、Carbon-24、MP-20，并用训练集原样复制、随机替换和边界样例检验评测规则。

[New MP-20 study / 中文实验记录](study/README.md) · [Checked evaluator](scripts/benchmark_checked.py) · [Sample-level data](study/results/baseline_rows.csv) · [Archived checkpoints](results/benchmarks)

![Reference coverage and screening outcomes](study/diagnostics.svg)

## What the controls reveal

- **Known copies.** Restricting reference search to the first 3,000 MP-20 train rows missed 294 of 320 structures copied from the full training set. With all 27,136 rows, it missed zero. This tests retrieval on known copies only.
- **Random substitution.** On a separate set of five 64-file batches, extending the reference reduced Strict VUN from 262 to 260. Of those 260, 145 passed the geometric checks and 13 also passed the oxidation-state gate. The 13 represent a measured intersection, obtained by joining per-file records.
- **Chemical domain.** All 216 multi-element all-metal substitutions qualified for Strict VUN. None produced an oxidation-state guess. The default composition helper accepts all-metal sets. The hard filter requires an oxidation-state guess. This disagreement motivates reporting chemistry-specific coverage. It cannot establish thermodynamic stability.
- **Order sensitivity.** Reversing the five real baseline batches left their representative flags unchanged. In 40 deliberately constructed pairs near the strict distance threshold, swapping order changed the legacy count from 0 to 40. Filtering before clustering returned 40 in either order.

See [methods, limitations and commands](study/README.md) for the tolerance sweep, 50 random reference permutations, seeds and full rerun. These controls are separate from historical model outputs.

## Quick start from existing CIFs

Use Python 3.12 on Linux or WSL. The legacy chemistry check relies on SIGALRM and the SMACT 2.8 return format. Start in the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r study/requirements-lock.txt
python -m pip check
python study/test_study.py
out=$(mktemp -d)
python scripts/benchmark_checked.py --scope demo --dataset perov --run-id smoke \
  --cifs examples/generated/perov_5 --train-csv data/perov_5_tiny/train.csv \
  --out "$out/smoke"
echo "$out/smoke"
```

The smoke test uses three selected CIFs and 64 training rows. The files show how the reference changes a decision. With the tiny split, all three are labeled novel structures. With the full upstream train split, two are. The same-formula match for generated_0001.cif occurs at train record 8,478 (material_id 710). This diagnostic cannot estimate a checkpoint's score.

For full-reference evaluation of those same examples, obtain [the pinned Perov-5 train split](https://github.com/txie-93/cdvae/blob/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/data/perov_5/train.csv) with LF line endings. In the same shell run

```bash
python scripts/benchmark_checked.py --scope full --dataset perov --run-id perov_examples \
  --cifs examples/generated/perov_5 --train-csv data/perov_5/train.csv \
  --out "$out/perov_examples"
```

The new CLI checks the reference hash and parsed row count, rebuilds quality rows in memory and stops on unresolved matcher and evaluation errors. It writes summary.json and per_structure.csv to a fresh directory. Use `--scope subset --limit 2000` for prefix diagnostics with a pinned full input. Full mode requires a zero limit. Supported dataset IDs are `perov`, `carbon` and `mp_20`. The original shell launchers still call the legacy evaluator.

## Metric contract

- Valid counts files passing composition and basic geometry checks, divided by all top-level CIF files. The default distinct-site threshold is 0.5 Å. The volume threshold is 0.1 Å³.
- Unique counts first representatives from greedy StructureMatcher clustering. Novel formula counts valid rows with unseen reduced formulas. Novel structure also includes valid rows with a seen formula but no matching structure. These rates use valid rows. Default ltol, stol and angle_tol are 0.3, 0.5 and 10°.
- VUN counts novel representatives divided by all files. Legacy Strict VUN additionally requires the representative's minimum distinct-site distance to be at least 1 Å. Single-site cells lack that distance. The physical hard filter is separate.
- The checked CLI adds `strict_first_count`, which filters valid, novel, distance-qualified rows before clustering in CIF SHA-256 order. This convention is robust to renaming files. Re-serializing CIFs can change hashes. The seen-formula novelty rate is null when no valid formula occurs in the reference.
- Distribution distances compare valid generated rows including duplicates with parsed reference rows. CHGNet energy, force and Ewald summaries are proxies. Successful completion of an optimization call does not certify convergence.

## Historical outputs

The archive contains 2,336 file records across 13 CDVAE runs plus 64 records from a random-substitution baseline. Counts are summed within runs. They do not measure global uniqueness or all generation attempts.

| Dataset | Run label | Files | Valid | Legacy Strict VUN |
|---|---|---:|---:|---:|
| Perov-5 | 5k | 256 | 254 | 224 |
| Perov-5 | 50k | 512 | 507 | 451 |
| Carbon-24 | 20k | 256 | 252 | 42 |
| MP-20 | 2k | 64 | 31 | 28 |
| MP-20 | 20k | 64 | 26 | 23 |
| MP-20 | Random substitution | 64 | 53 | 53 |

[Benchmark summaries](results/benchmarks) match reference statistics for the first 2,000 train rows on Perov-5 and Carbon-24 and the first 3,000 on MP-20. These are inferred subsets. Exact historical manifests are unavailable. File budgets differ, so the table is descriptive. Historical [proxy summaries](results/proxies) cannot establish the candidate-level intersection with Strict VUN.

The generation launchers reference a missing scripts/evaluate.py. The public reproduction path here starts with CIFs or the random baseline. Replaying the historical models would require the original entry point, checkpoints, run configurations, seeds and export manifests.

## Attribution

The model code and base configurations derive from [txie-93/cdvae](https://github.com/txie-93/cdvae) by Tian Xie, Xiang Fu, Octavian-Eugen Ganea, Regina Barzilay and Tommi Jaakkola, *Crystal Diffusion Variational Autoencoder for Periodic Material Generation*, ICLR 2022. See [LICENSE](LICENSE) and the [data policy](data/README.md). This project contributes evaluation, experiment orchestration, proxy screening and result packaging.
