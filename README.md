# [Project title: name the method and your contribution]

> **About this starter (delete this box before you submit)**
>
> This is an optional starting structure for the BIOE70077 coursework. It runs a small demo experiment from start
> to finish: two configurations, five seeds each, the raw results of every run saved in its own folder, and the
> figures and summary table made from those raw results by a script. The demo compares Q-learning and SARSA on the
> cliff-walking gridworld of Sutton and Barto (2018), Example 6.6. It shows the pipeline working and is not a
> coursework project.
>
> Try the demo first (under a minute on a CPU, no GPU needed):
>
> ```
> pip install -r requirements.txt
> python scripts/run_all.py --seeds 0 1 2 3 4
> python scripts/make_figures.py
> ```
>
> Then, for your project:
>
> 1. Replace `src/demo_gridworld.py` with your own training code, or with a thin wrapper that calls the training code
>    of the repository you build on. Keep the signature `train(params, seed, log)`, and call `log(...)` with the values
>    you want to keep, for example `log(env_steps=..., eval_return=...)`.
> 2. Write one configuration file per condition in `configs/`, changing only what your comparison changes.
> 3. Delete the demo results in `results/raw/`, run `scripts/run_all.py` with your seeds, and edit the settings at the
>    top of `scripts/make_figures.py`.
> 4. Fill in every section below. The headings follow the README requirements in Section 10 of the brief.
>
> On Colab, mount Google Drive and work from a folder in it, so that results survive the end of a session:
>
> ```
> from google.colab import drive; drive.mount('/content/drive')
> %cd /content/drive/MyDrive
> !git clone https://github.com/<you>/<your-repository>.git
> %cd <your-repository>
> !pip install -r requirements.txt
> !python scripts/run_all.py --seeds 0 1 2 3 4
> ```
>
> `run_all.py` skips runs that have already completed, so after an interruption you can run the same command again.

## Coursework task

_The question your project answers, in one or two sentences, and your hypothesis._

## Source paper and repository

- Paper: J. Jerome, L. Sánchez-Betancourt, R. Savani and M. Herdegen, "Mbt-gym: Reinforcement learning for model-based limit order book trading," in Proc. 4th ACM International Conference on AI in Finance (ICAIF 2023), Brooklyn, NY, USA, 2023, pp. 619–627. doi: 10.1145/3604237.3626873
- Repository: [mbt_gym](https://github.com/JJJerome/mbt_gym)
- Version I built from: commit `1e1aa38ca35c4fa472777e3574f9c907f89bb5b0`
- Licence: BSD 3-Clause License, by Joseph Jerome

## My contribution

_What is yours, separated from inherited code. For example: "src/noisy_observations.py and the noise levels in
configs/ are my own. Everything in third_party/ is unchanged from [repository] at commit abc1234, except
third_party/ppo.py, where I changed lines 80 to 95 to ..."_

## Installation

_Exact package versions and the commands to install them, for example:_

```
conda create -n coursework python=3.11
conda activate coursework
pip install -r requirements-lock.txt
```

_Record the versions you used with `pip freeze > requirements-lock.txt`._

## Data and environment setup

_The environments, simulators or datasets you use, with their versions and links. If data is not in this folder,
give a working link to where it is stored._

## Running the experiments

| Experiment | Command | Seeds |
|---|---|---|
| Baseline | `python src/run_experiment.py --config configs/baseline.yaml --seed 0` | 0, 1, 2, 3, 4 |
| Contribution | `python src/run_experiment.py --config configs/variant.yaml --seed 0` | 0, 1, 2, 3, 4 |
| Everything | `python scripts/run_all.py --seeds 0 1 2 3 4` | |

The hyperparameters of each condition are in its configuration file in `configs/`.

## Expected runtime and hardware

_For example: each run takes about 20 minutes on a Colab T4 GPU, and the full set of 10 runs about 3.5 hours.
Each run records its wall-clock time and hardware in results/raw/<run>/metadata.json._

## Regenerating the figures and tables

```
python scripts/make_figures.py
```

reads every completed run in `results/raw/` and writes `figures/learning_curves.pdf` (and `.png`),
`results/summary.csv` and `results/summary.tex`.

_List every figure and table in the paper and the command that makes it._

## Known limitations

_What this study does not establish, and anything that did not work._

## Generative AI acknowledgement and collaboration

_Each tool's name and version, its publisher, its URL or access route, and what you used it for, followed by a
statement that the submitted work is your own and that every reported result comes from your own logged runs
(Section 14 of the brief). Name any agent, plugin or MCP server you used. Say who you collaborated with, what was
shared and what you each did independently._

## Citation and licence

_Citations for the paper, repository, environments and data you reused, and their licences. See LICENSE_NOTES.md._

## Folder structure

```
configs/          one configuration file per experimental condition
src/              training code (run_experiment.py runs one condition for one seed)
scripts/          run_all.py runs every condition and seed; make_figures.py makes the figures and tables
results/raw/      one folder per run: config.yaml, metadata.json, progress.csv
results/          summary.csv and summary.tex, made from the raw results
figures/          the figures as they appear in the paper
```
