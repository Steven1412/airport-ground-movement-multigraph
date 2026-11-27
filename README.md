# Learning to route and schedule airport ground movements on speed-profile multigraphs

Code and trained models for the paper

> Y. Li, J. Li, Z. Li, J. Chen, J. R. Woodward, G. Vogiatzis, H. Fang, X. Wang.
> *Learning to route and schedule airport ground movements on speed-profile multigraphs.* Under review.

The repository contains the proposed method (imitation-learned router, nominator with re-sampling, ordering layer and
route-restricted dynamic programme), the baselines (AMOA\*-2, AMOA\*-1, AMOA\*-STGT-2, AMOA\*-STGT-1, MARL and SP-Greedy),
the evaluation and statistics scripts that build the tables of the paper, and all trained networks.

The implementation of the reference search, the cost model and the speed-profile databases follows Weiszer et al. (2020),
*Multi-objective routing and scheduling for airport ground movement*, Transportation Research Part C 119, 102734.

## Data

The historical flight data of Hong Kong International Airport (January 2017), from which the training, validation and test
scenarios are built, and the speed-profile databases are not included in this repository. `DATA.md5` lists the required
files with their checksums; place them at the listed paths. The taxiway network and the list of conflicting edges, derived
from OpenStreetMap data (© OpenStreetMap contributors), are included in `data/`.

## Reproducibility

With the data files in place, a full run of `reproduce/run_main.sh` in a clean directory (Linux, Python 3.11, 1.5 h with
64 parallel jobs) reproduced all 432 method x weight x test-case results of the main comparison (Tables 5 and 6 of the
paper, 2,201 aircraft at three traffic densities) aircraft by aircraft, bit-identically, together with the confidence
intervals and significance tests. `reproduce/run_tables.sh` reproduces the remaining tables (eleven weights, ablation and
random controls, router alone at lambda = 1, batch size, fronts, transfer learning and learning curves); a second full run
(4 h with 64 parallel jobs) reproduced all 3,447 further per-aircraft outputs bit-identically. Computation times depend on
the hardware and are not expected to match exactly.

The scripts, file names and generated tables use the older label NAMOA\* for the reference search, which the paper calls
AMOA\* (NAMOA\*-2 = AMOA\*-2, NAMOA\*-1 = AMOA\*-1, NAMOA\*-STGT-2 = AMOA\*-STGT-2, NAMOA\*-STGT-1 = AMOA\*-STGT-1).

## Requirements

- Linux or Windows, Python 3.11 (also run with 3.14), CPU only: `pip install -r requirements.txt`.
- The outputs need about 4 GB for the main comparison and about 16 GB for all tables.
- `PYTHONHASHSEED=0` is set by the scripts; the reduced graphs of the STGT baselines depend on set iteration order.

## Quick start

```bash
bash reproduce/run_main.sh check    # packages, code and data files (MANIFEST.md5, DATA.md5)
bash reproduce/run_main.sh smoke    # one test case, one batch of ten aircraft, lambda = 0.5, all methods (minutes)
```

## Full reproduction

```bash
setsid nohup bash reproduce/run_main.sh all > runs/repro_main.log 2>&1 &     # Tables 5 and 6
setsid nohup bash reproduce/run_tables.sh all > runs/repro_tables.log 2>&1 &  # remaining tables
```

The stages of `run_main.sh` can also be run one at a time (`refs`, `stgt`, `ours`, `marl`, `table`); finished outputs are
skipped on a re-run. `PAR` sets the number of parallel jobs (default 16). The AMOA\*-2 reference dominates the run time
(about 10 s per aircraft with the equivalent label selection `FAST_SELECT=1`, the default; `FAST_SELECT=0` runs the original
selection, which gives the same plans several times more slowly). The table is written to `runs/repro_TABLE_main.txt`.

| Stage | Methods (paper names) | Outputs |
|---|---|---|
| `refs` | AMOA\*-2 (reference), AMOA\*-1 | `runs/tlfg_<w>_<case>/`, `runs/fgm1_<w>_<case>/` |
| `stgt` | AMOA\*-STGT-2, AMOA\*-STGT-1 | `runs/tlm1_<w>_<case>/`, `runs/rdm1_<w>_<case>/` |
| `ours` | IL, IL+N+O, IL+N+O+DP1/2/10/20 | `runs/fgrt_full_ord/*.json`, `runs/wang5_ndp/O_<w>_dp0_<case>.json` (DP20) |
| `marl` | MARL, SP-Greedy | `runs/exp2_marl_<w>/`, `runs/exp3_marl_w500/`, `runs/exp2_greedy_<w>/`, `runs/exp3_greedy_w500/` |
| `table` | Tables 5 and 6 | `runs/repro_TABLE_main.txt` |

`<w>` is the weight on taxi time times 1000 (`w000`, `w500`, `w1000`); `<case>` is `<period>_<density>` with periods 2884,
3000, 3200, 3400 and densities 0.8, 1, 1.3.

## Layout

| Path | Content |
|---|---|
| `rolling_horizon_m1_dens.py` | sequential planning in batches of ten with reservations kept across batches (reference and STGT baselines) |
| `scheduling.py`, `mo_astar.py`, `database.py`, `landmarks_kqpptw.py`, ... | reference search and cost model |
| `namoa_fastsel.py` | equivalent label selection for the reference search (identical plans) |
| `scripts/pipeline/order_search_batch.py` | imitation-learned router, nominator with re-sampling, ordering layer |
| `scripts/pipeline/dp_post.py` | route-restricted dynamic programme |
| `scripts/pipeline/marl_t8.py` | MARL baseline and SP-Greedy |
| `scripts/pipeline/t3_table.py` and `*_table.py` | tables from the per-aircraft outputs |
| `runs/fgrt_full_models/`, `runs/nompref_models/`, `runs/swappref/` | trained router (11 weights), nominator and ordering-layer networks |
| `runs/exp2_tl/` | transfer-learning networks and learning-curve checkpoints |
| `runs/exp2_marl/`, `runs/exp3_marl/` | trained MARL policies |
| `best_stgt_sandi_3666_w*.pth` | STGT models of the AMOA\*-STGT baselines |
| `data/` | taxiway network and conflicting edges |
| `tools/compare_runs.py` | aircraft-by-aircraft comparison with a directory of original runs |

Training the networks (label generation with AMOA\*-2, imitation, nominator and ordering-layer training) is not part of
this repository.

## Licence

MIT, see `LICENSE`.

## Citation

To be added on publication.
