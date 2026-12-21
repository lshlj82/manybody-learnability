# Necessity of higher-order interactions as a question of learnability

Manuscript, code and data for *Necessity of higher-Order interactions as a question of learnability* (Sang Hoon Lee, Department of Physics,
Gyeongsang National University).

Whether interactions among groups need hypergraphs, or graphs with nonlinear functions suffice, is debated. Both
positions concern what a description can represent; this work measures what each costs a learner. On spin models and
coupled oscillators with many-body couplings on hidden groups, neural networks whose units match the order of the
couplings need samples growing about linearly with the system size, equally expressive pairwise networks a power of
it more, and a search over all candidate groups names them exactly. On images, where explicit three-body terms add
nothing, the structure lies along few dominant directions, which a pairwise network finds by itself.

A preprint will be linked here when it is posted. To cite the work, see `CITATION.cff`. The code is under the MIT
license (`LICENSE`), as is the graph2nn code it builds on.

## Acknowledgment of AI assistance

The code, the simulations and the manuscript were developed with the assistance of Claude (Anthropic's AI
assistant): porting the training code from NVIDIA GPUs (CUDA) to Apple silicon (MPS), writing the sweep and
analysis scripts, running and monitoring the sweeps across machines, and drafting the manuscript and its figures.
The author designed the study, reviewed and confirmed every result and every statement, and is responsible for the
content.

## Layout

- `kbody/` — the teachers and students: spin models with hidden $k$-spin couplings (`teacher.py`, `lattice.py`
  for the Baxter–Wu and plaquette models), phase oscillators with triadic couplings (`kuramoto.py`), the pairwise
  MLP and the $k$-body units (`student.py`), the Kolmogorov–Arnold network (`kan.py`), the gated search
  (`gated.py`), unit placement (`placement.py`), and one training run (`train.py`)
- `pycls/`, `tools/train_net.py`, `launch_parallel.sh`, `configs/` — the CIFAR-10 simulations: the relational-graph MLP of You et al. (graph2nn,
  [github.com/facebookresearch/graph2nn](https://github.com/facebookresearch/graph2nn), MIT license), ported to Apple
  silicon, with the three-body units (`pycls/models/higher_order.py`); `tools/gen_ho_configs.py` writes the
  configurations of the pre-registered tests from the base configuration in `configs/`, and `tools/ho_analysis.py`
  makes their tables and figure from the finished runs
- `ho_content/`, `tools/ho_content_*.py`, `tools/ho_dim_*` — the interaction-order diagnostic (ANOVA decomposition of a
  trained network) and the planted-target simulations
- `tools/` — the sweeps (`kbody_sweep.py` with its named presets, `kuramoto_sweep.py` and the `kuramoto_sweep*.sh`
  drivers, `kuramoto_density.sh`) and the analysis scripts that make the figures and tables (`main_figures.py`,
  `cost_figures.py`, `kbody_scaling.py`, `kbody_tscan.py`, `kbody_recipes.py`, `kbody_nomlp.py`, `kbody_race.py`,
  `kbody_density.py`, `kuramoto_analysis.py`, `kbody_illustration.py`, `image_search_figure.py`; `figstyle.py` holds
  the figure style)
- `docs/data/` — the raw results of every run (CSV; gate trajectories as NPZ) that the numbers of the manuscript come
  from; `docs/data/cifar_runs/` holds, for every CIFAR-10 training run, its configuration, final test errors and
  training error (`deg8x24`: pre-registered test 1, 24 graphs x 4 variants x 4 seeds; `narrow24`: the width-matched
  pairwise control; `search6`: the gated search over all triples; `sender3`: three-sender units; `layers6`: the terms
  in the first or the last layer only, six graphs; `layers24`: pre-registered test 2, terms in the first layer, 24
  graphs; `wedge6`, `wedge6s3`, `pilot`, `sweep1`: the exploratory runs; the training error is stored for the
  divisions run before November 2026)
- `docs/preregistration.md` — the two pre-registered plans as written, their amendments and outcomes
- `docs/imagenet32_plan.md`, `docs/imagenet32_test.md` — the image analyses repeated on ImageNet at 32x32 pixels
  (the plan with its predictions, written before the runs, the outcomes and one amendment; and the
  plan of a registered test on 24 graphs. `tools/prepare_imagenet32.py` makes the data set (100 classes, 50,000
  training images, in the file format of CIFAR-10) from a copy of ImageNet, `tools/imagenet32_sweep.sh` runs the
  stages, the results are `docs/data/in32_*.jsonl`, and `python tools/in32_test_analysis.py` prints the table of the
  registered test
- `docs/imagenet32_width.md` — a follow-up registered before its runs: the advantage of the narrower pairwise network
  in that test reverses with 2.6 times the training images (`docs/data/in32_width_big*.jsonl`: the registered run and
  its repetitions on two other machines; `python tools/in32_width_analysis.py docs/data/in32_width_big*.jsonl`)
- `docs/imagenet32_three.md` — the plan of a registered test of the three-body terms on that larger set, written
  before its runs (`tools/imagenet32_sweep.sh three_big`, `tools/in32_three_analysis.py`)
- `docs/imagenet32_more.md` — the plan of four more seeds for the effect of the terms at equal width on the smaller
  set, written before its runs (`tools/imagenet32_sweep.sh test24_more`, `tools/in32_more_analysis.py`)
- `docs/ksat_plan.md`, `docs/ksat_followup.md` — a follow-up not reported in the manuscript: K-SAT against XORSAT
  teachers on the same groups, with predictions written before the runs and their outcomes
  (`python tools/kbody_sweep.py --ksat` and the `--ksat_*` presets, `docs/data/ksat*.csv`, `tools/ksat_analysis.py`,
  `tools/ksat_followup_analysis.py --dir docs/data`)
- larger systems on the spin teacher:
  `python tools/kbody_sweep.py --big_units` / `--big_kan` / `--big_mlp` / `--big_kan2` (and `kbody_big_kan3.csv`: more
  seeds near the threshold; `kbody_big_kan512.csv`: the KAN at n = 512) / `--big_search` / `--big_search4`
  (`docs/data/kbody_big_*.csv`), and the pairwise MLP trained online up to n = 256
  (`python tools/online_xorsat.py --run`, `docs/data/online_xorsat.csv`; `python tools/online_xorsat.py` prints the
  thresholds and the exponent)
- larger systems on the oscillator teacher: `bash tools/kuramoto_sweep7.sh
  units`, `mlp`, and `pairs`, and `bash tools/nodes_sweep.sh node0` / `node1`, appended to `docs/data/kuramoto.csv`
- the oscillator search with four and sixteen times the training steps (the drift of the threshold):
  students `gated_long_closed_slow_x4` and `_x16` of `tools/kuramoto_sweep.py` (`bash tools/nodes_sweep.sh x4a` /
  `x4b` for n = 192 and 256), results in `docs/data/kuramoto_long.csv`
- the density of the groups: the spin
  search at m = n/4 and m = n, with and without its MLP (`python tools/kbody_sweep.py --density_lo` / `--density_hi` /
  `--density_nomlp_lo` / `--density_nomlp_hi`, `docs/data/kbody_density_*.csv`), and the oscillator search at
  m = n/4, n/2 and n (`tools/kuramoto_density.sh`, with `STUDENT=gated_long_closed_slow_nomlp` for the search without
  its MLP, `docs/data/kuramoto_density_*.csv`); `python tools/kbody_density.py` (see its header) gives the thresholds
- not in the manuscript: the simplicial oscillator teacher with units on its
  triangles and edges (`oracle_pairs`, `docs/data/kuramoto_oraclepairs.csv`, `docs/data/kuramoto_pairs_big.csv`), the
  two searches over triangles and edges (`docs/data/kuramoto_closure_search.csv`), and the readout of the trained
  pairwise network (`tools/ho_readout_analysis.py`, `tools/ho_thresholds.py`, `tools/ho_weight_*.py`,
  `tools/read_then_select.py`)
- `docs/figures/` — the figures of the manuscript as printed, with the TikZ sources of the schematic ones
- `demo/` — an interactive single-file web demo of the spin-model simulations (open `demo/index.html` in a browser;
  see `demo/README.md`)

## Regenerating the figures

With Python 3.10+, NumPy, SciPy, Matplotlib and PyTorch installed, from the repository root:

```
export PAPER_FIGS=1
python tools/main_figures.py                                                   # fig_cost, fig_images, fig_prereg, images_all
python tools/kbody_learning_steps.py --out docs/figures/kbody_learning_steps
python tools/cost_figures.py                                                    # cost_all, cost_large, search_threshold, osc_ordered
python tools/image_search_figure.py --sm                                       # image_search_sm
python tools/kbody_recipes.py --paper                                            # search_recipes
python tools/kbody_nomlp.py --column --out docs/figures/search_nomlp
python tools/kbody_race.py --out docs/figures/kbody_race
python tools/kbody_tscan.py docs/data/kbody_tscan.csv docs/data/kbody_lattice3.csv --paper --out docs/figures/baxter_wu
python tools/kbody_hidden_figure.py --paper                                      # search_hidden
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only deg8x24 narrow24 --out docs/figures/ho_deg8x24   # and the table of pre-registered test 1
python tools/kbody_illustration.py --spins-only --plaquette --out docs/figures/spin_teachers   # needs pdflatex with TikZ
python tools/kuramoto_illustration.py                                          # writes the TikZ source
python tools/kuramoto_drift_shares.py                                          # the variance shares of osc_ordered
(cd docs/figures && for f in fig_guide fig_task twosender kuramoto_illustration students gate_search; do pdflatex $f.tex; done)   # the schematic figures
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only search6 wedge6 --out /tmp/search6   # the gated search over all triples
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only sender3 wedge6 --out /tmp/sender3   # three-sender units
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only layers6 --out /tmp/layers6    # terms in one layer only
python tools/ho_analysis.py --runs-dir docs/data/cifar_runs --only layers24 --out /tmp/layers24  # pre-registered test 2
python tools/ho_content_analysis.py                                            # interaction order (ANOVA) tables
```

Each analysis script also prints the tables of the manuscript ($N^\ast$, exponents, thresholds).

## Rerunning the simulations

The sweeps append to CSV files and skip finished runs, so they can be interrupted and resumed. The spin-model
sweeps are the named presets of `tools/kbody_sweep.py` (`--scaling`, `--baselines`, `--kan`, `--gated`, `--lattice3`,
`--tscan`, `--fss3`, `--fss3open`, `--lrctrl`, `--nomlp_low`, `--nomlp_big`, `--mlpctrl`, `--absorb`, `--force`,
`--shells`, `--fss2`, `--fss2q`, `--budget128`, `--plaquette`, `--plaquette_full`, `--density_*`, and for the search
one layer up `--hidden`, `--hidden_id`, `--hidden_ica`; `--help` lists them with sizes); the oscillator sweeps are
`tools/kuramoto_sweep.sh`, `kuramoto_sweep2.sh`, `kuramoto_sweep_seed1.sh`, `kuramoto_sweep3.sh`,
`kuramoto_sweep_nomlp.sh`, `kuramoto_sweep4.sh` (n = 192), `kuramoto_sweep5.sh` (D = 0.7, gamma = 1),
`kuramoto_sweep6.sh` (capacity controls, second seed of the gate runs), `kuramoto_sweep_gates.sh` (gate trajectories,
`docs/data/kuramoto_gates/`) and `kuramoto_density.sh`; see the header of each for the machines and the time they
took. The searches over all candidate groups need a GPU (CUDA or Apple MPS) at $n\ge64$; everything else runs on a
CPU. `tools/check_kbody.py` and `tools/check_lattice.py` are quick tests of the teachers and students.

The CIFAR-10 runs need CIFAR-10 in `pycls/datasets/data/cifar10` (the Python version from
[cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)) and PyTorch with a GPU (CUDA or Apple
MPS; a 200-epoch run takes about 15 minutes on an M4 Max, 5 with several in parallel). Generate the configurations
and launch pre-registered test 1 with

```
# requirements.txt is the pinned list of the original graph2nn (Python 3.7); with a current Python use requirements-macos.txt
pip install torch torchvision && pip install -r requirements.txt && pip install -e .   # requirements-macos.txt on Apple silicon
python tools/gen_ho_configs.py deg8x24 --graphs deg8x24 --variants pairwise tri wedge rand --per-node 4 --gate --seeds 4
python tools/gen_ho_configs.py narrow24 --graphs deg8x24 --variants pairwise --width 1250 --seeds 4
bash launch_parallel.sh mlp_cifar10_ho deg8x24 1 3
bash launch_parallel.sh mlp_cifar10_ho narrow24 1 3
python tools/ho_analysis.py --only deg8x24 narrow24
```

(`search6`, `sender3`, `layers6`, `layers24` (run with `tools/ho_layers.sh`) and the exploratory divisions are the
other presets listed in the header of `tools/gen_ho_configs.py`); the interaction-order diagnostic and the planted targets are `tools/ho_content_sweep.sh`,
`tools/ho_dim_sweep.sh`, `tools/ho_dim_white_sweep.sh` and `tools/ho_dim_offset_sweep.sh`, which train the networks
with `tools/ho_content_cifar.py` and write `docs/data/ho_content_*.jsonl` and `ho_dim*.jsonl`.
