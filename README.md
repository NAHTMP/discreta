# Discreta — Categorical Clustering Engine

Discreta groups binary feature vectors by **Hamming distance**. Each cluster
has a binary representative, so you can inspect which features characterize
a group and count exactly how many bits differ from its members.

The Python standard library handles CSV and SQLite input, incremental
clustering, deterministic mode refinement, and exact statistical evaluation.
Matplotlib and scikit-learn are optional for plotting.

## Try it with Python 3.14

From the repository root, run this example in Python. It uses the bundled
[synthetic CSV](examples/synthetic_binary.csv) and needs no package installation.

```python
from backend.data_transfer.db_importation import import_data_as_dictionary
from backend.evaluation import hamming_errors, hamming_silhouette
from backend.k_modes.clustering import Clustering

rows = import_data_as_dictionary(
    input_format="csv", path="examples/synthetic_binary.csv", id_column="sample_id"
)
model = Clustering(rows, k=3, seed=42)
result = model.run(record_history=True)
mean, normalized, costs = hamming_errors(model, result)

print(result.termination_reason, result.cluster_sizes)
print(result.objective, costs, mean, round(normalized, 6))
print(hamming_silhouette(model, result))
```

```text
stable_representatives (5, 5, 5)
6 (2, 2, 2) 0.4 0.066667
0.7583333333333333
```

The 15 rows contain three repeated patterns and one-bit variations. Each
cluster contributes two mismatches, for six across 90 binary values. That is
0.4 mismatches per observation and a normalized error of 6.67%.

## Run the example with plots

In an activated Python 3.14 virtual environment, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python backend/main.py
```

Edit the constants at the top of [backend/main.py](backend/main.py).
Set both plot switches to `False` to run the script without third-party packages.

| Setting | Default | Effect |
|---|---|---|
| `K`, `SEED`, `MAX_ITERATIONS` | `3`, `42`, `100` | Requested clusters, local random seed, and refinement cap |
| `COMPUTE_SILHOUETTE` | `False` | Evaluate separation in the original binary space |
| `SHOW_PCA` | `True` | Fit PCA on observations and project representatives using the same transform |
| `SHOW_HEATMAP` | `False` | Show binary representatives in feature order and mark empty clusters |

PCA is only a projection. It does not affect assignments. The plot shows
variance explained on each axis and is skipped for fewer than two observations,
fewer than two features, or identical observations.

## Use your own data

Each row needs a unique nonblank identifier and at least one binary feature.
Match column names exactly. For example, this configuration uses a read-only
SQLite table and excludes the ordering column from clustering.

```python
INPUT_FORMAT = "sqlite"
DATASET_PATH = "data/samples.db"
SQLITE_TABLE = "observations"
SQLITE_ORDER_BY = "sequence"
ID_COLUMN = "sample_id"
FEATURE_COLUMNS = ["f2", "f1"]
LIMIT = None
```

- **CSV** — Set `INPUT_FORMAT = "csv"` and specify a UTF-8, comma-separated file
  with a header. File order and text identifiers are preserved. Feature fields
  must be exactly `0` or `1`.
- **SQLite** — Use integer bits. Rows sort by identifier unless you specify
  an ascending ordering column. The identifier breaks ties.
- **Selection** — The script resolves relative paths from the repository root.
  Use `None` for the first identifier column, all remaining features, or no
  row limit in the corresponding settings. A positive limit selects the first
  rows after ordering. Validation applies to the selection.
- **In memory** — Pass an ordered mapping directly to `Clustering`. Keys are
  nonblank strings or integers. Values are equal-length, nonempty lists or
  tuples of integer bits or booleans. Missing values and floats are rejected.

## How clustering works

1. A local seeded generator samples `k` observations without replacement from
   the complete input. Use integers with `1 <= k <= n` and a positive refinement cap.
2. Each insertion reassigns the active prefix to its nearest representatives.
   Equal distances favor the lowest zero-based cluster index.
3. Each coordinate becomes one only if a strict majority of members have
   that bit set. With *s* ones among *m* members, choosing zero costs *s*
   mismatches and choosing one costs *m − s*. Ties select zero. Empty clusters
   retain their previous representatives.
4. On the full dataset, assignment and mode updates repeat until the
   representatives stop changing or the cap is reached. The total Hamming
   objective cannot increase during refinement. Equal costs alone do not prove stability.

The immutable result includes assignments, representatives, sizes, empty
indices, objective, insertion and refinement counts, seed, convergence status
and termination reason. With `record_history=True`, history starts at the last
insertion and includes each refinement and any final reassignment.

**Limits.** Keep input order and seed fixed for reproducibility. Duplicate
vectors may leave clusters empty. The algorithm revisits earlier observations,
requires the full input and can converge to a local solution. On
`iteration_limit`, a final reassignment guarantees nearest labels, but the
modes may be stale. Check `result.converged` before interpreting them.

## Interpreting the scores

[Evaluation](backend/evaluation.py) uses the fitted model and its latest result.
For *n* observations and *d* features, the total objective *J* is the sum of
assigned Hamming distances. Cluster objectives sum to *J*, with zero for empty
clusters. The mean error is *J/n* and normalized error is *J/(nd)*.

The silhouette averages `(b - a) / max(a, b)`, where *a* is mean distance to
other members and *b* is the smallest mean distance to another populated
cluster. Scores near 1 indicate separation. Negative scores indicate closer
average agreement with another cluster. Singletons and zero denominators
contribute zero. The score is undefined (`None`) with fewer than two populated
clusters or one cluster per observation.

A column with *q* ones among *m* members contributes *q* mismatches for a
zero and *m − q* for a one. Summing these counts yields exact cluster distance
sums. Self-distance is zero, so the own-cluster divisor is *m − 1*.
With *p* populated clusters, silhouette takes `O(k + npd)` time and `O(p)`
extra space without a pairwise matrix. Cluster objectives take `O(kd)` time
and `O(k)` output space. The two error ratios take constant time.

## Performance and verification

[The core](backend/k_modes/clustering.py) packs bits into Python integers,
uses XOR and `bit_count()` for distance, caches winning representatives until
a mode changes, and adjusts feature counts when membership changes. Each
prefix is still scanned, so insertion remains quadratic in observation count.

On 11 local synthetic workloads, the optimized implementation ran **5.4× to
62.3× faster** than the earlier coordinate-wise implementation. Peak traced
Python allocations increased in all 11 cases. The historical reference is
unavailable in this repository. The benchmark reproduces the workloads and
measures the current implementation only.

```sh
python -m unittest discover -s tests -v
python -B -m benchmarks.core
```

The full test suite needs `requirements.txt` and runs headlessly. It covers
exhaustive small binary cases, assignment and mode consistency, capped
refinement, ingestion, pairwise silhouette comparisons and plotting.
The [test workflow](.github/workflows/tests.yml) targets Python 3.14 on
Ubuntu and Windows. The benchmark uses the standard library.

<details>
<summary>Complexity, historical measurements and methodology</summary>

### Complexity

Let n, d, k and I denote rows, features, clusters and refinement passes.
Let L = ceil(d / b), where b is the integer digit width (30 bits here).
Packing costs O(d) per vector. Hamming distance costs O(L) in the worst
case, including the temporary XOR. Initialization costs O((n + k)d).

For a pass on t active rows, let u be the number of distinct active vectors,
m the number of winner-cache misses (at most u), and a the number of membership
additions and removals. With ordinary dictionary hashing, the pass costs
O(t L + m k L + a d + k d). The terms cover scanning and hashing, comparisons,
count adjustments and mode generation. After invalidation each distinct vector
misses once. With stable modes only newly encountered vectors miss. An empty
mode retains its previous coordinates. An assignment-only cap skips mode creation.

Sum this bound over t = 1 through n for insertion and t = n for each
refinement. Since a <= 2t, the usual worst data case remains O(n^2 k d)
for insertion and O(I n k d) for refinement. Even a perfectly stable solution
scans every prefix. Pathological integer hash collisions can make the cache
lookup term O(t u L) per pass. An objective scan costs O(n L).
History adds O((I + 1) n L) time and O(I) space. Result construction excluding
objective and history costs O(n + k) expected time, sharing immutable tuples.

Model and working storage is O((n + k)d + n + k) excluding history and plots.
This includes O((n + k)L) packed digits, O(k d) counters and at most O(u)
cache entries referencing current vectors and representatives. Counts and
indices use the usual machine-word accounting for dataset sizes.

### Local benchmark

Run `python -B -m benchmarks.core` from the project root. The standard-library
script generates deterministic data outside the measurements. Each case uses
one warm-up and three timed constructor-plus-run samples (history off).
Timing uses perf_counter_ns. Peak Python allocations come from a separate
tracemalloc run and exclude the input dataset. They do not measure total
process memory. Phase timings and operation counts use separate instrumented
runs. Update time overlaps the phases and excludes adjustments inside assignment.

The table records one Windows 10 x64 run with CPython 3.14.3. DC-02.1 is the
pre-change measurement. The script measures the current implementation only.
Times show median / median absolute deviation in milliseconds. Paired peaks
and assignment distance calls show reference / optimized. Calls exclude the
final objective. The digest is the first 12 hex characters of SHA-256 of the
result repr, a local reproducibility check. Full states were compared separately.

| Case | DC-02.1 ms | DC-02.2 ms | Ratio | Peak KiB | Calls | Cost | Digest |
|---|---:|---:|---:|---:|---:|---:|---|
| small | 2.117 / 0.025 | 0.393 / 0.002 | 5.4x | 11.9 / 12.6 | 1050 / 255 | 47 | 564c59f78bf2 |
| dense | 52.251 / 0.132 | 4.812 / 0.017 | 10.9x | 51.0 / 60.4 | 15450 / 6153 | 1160 | 442e783dd29b |
| repeat | 51.075 / 0.317 | 2.598 / 0.022 | 19.7x | 50.9 / 57.9 | 15450 / 249 | 420 | 15e0d97d1135 |
| grouped | 50.713 / 0.382 | 2.848 / 0.034 | 17.8x | 50.9 / 58.9 | 15450 / 1686 | 428 | 3eb26cc1bc55 |
| reverse | 52.287 / 0.474 | 5.154 / 0.044 | 10.1x | 50.9 / 60.3 | 15450 / 7209 | 1183 | 41f26f5747ff |
| wide | 245.949 / 4.289 | 17.47 / 0.1 | 14.1x | 130.8 / 149.3 | 25750 / 25750 | 4826 | 0eb2a9489ecc |
| widest | 221.9 / 0.079 | 12.161 / 0.006 | 18.2x | 228.9 / 251.1 | 10300 / 1210 | 5080 | cbe4f7278e18 |
| many | 147.806 / 0.355 | 14.88 / 0.159 | 9.9x | 55.0 / 67.2 | 51500 / 44300 | 924 | 54aaba74c826 |
| medium | 1111.835 / 0.312 | 48.251 / 0.556 | 23.0x | 216.6 / 236.7 | 227250 / 104310 | 6601 | cefae4c115a3 |
| stable | 1107.834 / 0.788 | 17.778 / 0.08 | 62.3x | 216.5 / 232.5 | 227250 / 35 | 0 | 8fedfbb81a71 |
| large | 2364.036 / 24.94 | 61.386 / 0.851 | 38.5x | 293.5 / 320.1 | 1504500 / 2739 | 3314 | fac9d80affbe |

See `CASES` in `benchmarks/core.py` for dimensions, cluster counts, noise,
orders and seeds. The 100-row dense and repeat cases have 100 and 5 unique
vectors respectively. The 300-row stable case has only 5 distinct vectors.
The wide case has no cache hits. These ratios are specific to this environment
and workload. All 11 cases increased peak traced allocation.

The reference and optimized implementations matched on sampled identifiers,
all insertion and refinement states and final results for the benchmark matrix,
120 further synthetic runs and 100 local academic seeds. No academic data is
needed for the benchmark or public tests.

</details>

## Origins and license

Discreta began as an academic exercise in binary clustering. The original
case-study data is excluded because its provenance and redistribution rights
remain unresolved. The example and tests use synthetic data.

[MIT License](LICENSE) | Copyright (c) 2026 Nicolás Alexander Herrera Rincón.
