# Lab Notebook

## 2026-12-07 Environment setup
- Created conda env `mbtgym` with Python 3.10.22
- Reason: mbt_gym needs gym 0.26.2, which does not install on Python 3.13
- conda version: 25.11.1
- git 2.56.1 installed inside `mbtgym` with `conda install git`

## 2026-12-07 Source repository
- mbt_gym: https://github.com/JJJerome/mbt_gym
- Cloned to: RLCoursework\mbt_gym (next to my own repo, not inside it)
- Commit: 1e1aa38ca35c4fa472777e3574f9c907f89bb5b0
- Commit date: 2024-01-08

## 2026-12-07 Hardware info
- CPU: Intel Core Ultra 9 275HX (2.70 GHz)
- RAM: 32 GB
- GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB), not used (CPU-only PyTorch)
- OS: Windows 11, 64-bit

## 2026-12-07 Environment check
- Script: `scripts/check_env.py`
- Command: `python scripts/check_env.py`
- Settings: market from the mbt_gym example notebook, 1000 episodes per policy, seed 123
- Random quotes: mean reward 0.64
- Closed-form agent (Cartea and Jaimungal): mean reward 5.20
- Both checks passed. The Cartea and Jaimungal agent earns clearly more than random quotes, so the market works.
- Time: 3.5 s on CPU
- Note: gym 0.26.2 prints a warning that gym is no longer maintained. This is expected because mbt_gym needs this version.

---

## 2026-12-08 Add course starter files
- Source: BIOE70077 starter repository, from the coursework Toolkit downloads
- `LICENSE_NOTES.md` says I may use and modify the starter files, also in a public repository
- Added unchanged: `src/run_experiment.py`, `scripts/run_all.py`, `scripts/make_figures.py`, `LICENSE_NOTES.md`
- `README.md`: replaced with the starter README template. Will fill it in later.
- Installed PyYAML 6.0.4 in `mbtgym`. The starter scripts need it to read the config files.
- Added PyYAML to `requirements.txt`

## 2026-12-08 Reproduce the Cartea and Jaimungal value check
- Source: mbt_gym notebook `Test_2_-_replicate_CJP_2015_-_closed-form_solution_for_value_function.ipynb`, commit `1e1aa38`
- Script: `scripts/reproduce_cj.py`, commit `4b5b239`. It follows the notebook.
- Test: the agent plays 1000 episodes for each of the four parameter sets in the notebook. A t-test compares the mean reward with the true value from `calculate_true_value_function`.
- A set passes if T is between -1.2824 and 1.2824. The mbt_gym authors set this range in the notebook. So a correct simulation still fails about 1 time in 5.
- Single seed 410: 3 of 4 passed. Base failed with T 1.926. Time 99.0 s.
- Notebook mode, seed 410: 4 of 4 passed. Time 153.0 s.
- Single, seeds 1 to 12: 37 of 48 passed. Mean T was close to 0 for every set, so I found no clear bias. Time 1500.5 s.
- Seed 410 comes from the notebook. Seeds 1 to 12 were chosen before running them.
- Raw results and all settings are in `results/raw/`, one folder per run.

### Differences from the notebook
- The notebook gives `max_inventory=100` to the agent. At commit `1e1aa38` this fails with "unexpected keyword argument 'max_inventory'". So the script leaves this argument out.
- I checked the agent code. The agent reads `env.max_inventory`, and the notebook already sets it to 100 in the market. So the value does not change.
- The notebook plays one extra unused batch before the tested batch in Base, Part I and Part II. Single mode skips it. Notebook mode (`--notebook-rollouts`) keeps it.
- The notebook does not save its outputs, so I compare with the true value instead.

### Other
- Renamed "closed-form agent" to "Cartea and Jaimungal agent" in `scripts/check_env.py` and in the 2026-12-07 entry, to match the class name `CarteaJaimungalMmAgent`.
- Ran `python scripts/check_env.py` again. Same results: 0.64 and 5.20. Time 3.4 s.
