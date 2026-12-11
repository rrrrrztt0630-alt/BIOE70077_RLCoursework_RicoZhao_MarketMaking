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

---

## 2026-12-09 Plan
- I wrote the first version of my plan in `Plan.md`.
- I will keep the plan up to date there. Each time I change it, I will write one short line here.
- I turned CPU Turbo Boost back on today. It was off for the earlier runs, so I will record the setting when I compare runtimes.

## 2026-12-09 Check the notebook outputs
- The authors' CJ notebook is `notebooks/Test_2_-_replicate_CJP_2015_-_closed-form_solution_for_value_function.ipynb` in mbt_gym.
- This `.ipynb` file has no saved outputs.
- The same folder also has an `.html` file with the same name. It is a saved copy of the notebook, and it shows the outputs of the authors' own run.
- In the `.html` file, `Out[10]`, `Out[14]`, `Out[18]` and `Out[22]` give the mean and standard deviation for the four market settings.
- My notebook mode results with seed 410 have the same four means: 68.2426, 72.9844, 18.2489 and 36.4566.
- My standard deviations are a little larger. The authors use `np.std` with `ddof=0`. My script uses `ddof=1` for the t-test. When I change mine to `ddof=0`, they are the same as the authors'.
- So the 2026-12-08 line "The notebook does not save its outputs" is not complete. I can also compare with the authors' own outputs.

### Other
- `scripts/reproduce_cj.py` prints "all four sets pass together only about 4 times in 10". This assumes the four tests are independent. They use the same seed, so they may not be independent. I will change this message the next time I edit the script.
- The `metadata.json` files say "with uncommitted changes". The script did not change after commit `4b5b239`, so the results still match that commit. From now on I will commit the code before each run.

## 2026-12-09 PPO smoke test
- I ran PPO in the `mbtgym` environment, with the market from `make_env()` in `scripts/check_env.py`. I wrapped it with `ReduceStateSizeWrapper`, as in the authors' PPO notebook, so PPO sees only inventory and time.
- Settings: `n_steps=2`, `batch_size=250`, `n_epochs=1`, `total_timesteps=2000`, seed 123, CPU with 1 thread.
- PPO collected 2,000 environment steps, 2 steps in each of the 1,000 episodes, and completed one update epoch with no errors.
- I ran it as a one-line `python -c` command, so it is not saved in the repo. The next PPO runs will use a script.

## 2026-12-09 PPO pilot
- I wrote `scripts/ppo_pilot.py`. It trains PPO for 1,000,000 steps in 10 rounds of 100,000 steps, and evaluates it after each round.
- The PPO settings follow the authors' PPO notebook: `n_steps=100`, `batch_size=10000`, `n_epochs=3` and `gamma=0.99`. The training seed is 123.
- Each evaluation uses 1,000 episodes with seed 456. The Cartea and Jaimungal agent uses the same seed.
- The Cartea and Jaimungal agent got a mean reward of 5.05.
- PPO went from -7.53 before training to 2.21 after 1,000,000 steps. The gap to the Cartea and Jaimungal agent went from -12.58 to -2.84.
- PPO improved after every round, but it was still below the Cartea and Jaimungal agent at the end.
- Training time 46.8 s. Total time 55.3 s.
- Raw results are in `results/raw/ppo-pilot-seed123/`.

### Problems
- `from scripts.check_env import ...` worked in a `python -c` command from the repo root. In the script it failed with "No module named 'scripts'".
- Running `python scripts/ppo_pilot.py` puts the `scripts` folder on the Python path, not the repo root. So I changed the line to `from check_env import ...`.
- My first full run was before I committed this fix, so its `metadata.json` said "with uncommitted changes". I committed the fix, deleted that folder and ran again. The numbers were the same.

### Other
- I added the pilot time to the Training time section in `Plan.md`.

---

## 2026-12-10 PPO training script
- I wrote `scripts/ppo_train.py`. It runs checks before training, trains PPO, saves checkpoints and a development learning curve, and checks that the saved model reloads.
- `scripts/check_env.py` now keeps all seed ranges in one place and checks that they never overlap.
- Quick test with seed 1000 (200,000 steps): all checks passed. Deterministic mean reward went from -8.28 to -4.59. Raw results are in `results/raw/ppo-train-g0.99-seed1000-quick/`.
- I do not commit the model `.zip` files. The final models will go in a GitHub Release.

## 2026-12-10 PPO training, gamma 0.99
- I trained PPO for 10,000,000 steps with seeds 1000, 2000, 3000, 4000 and 5000.
- Final deterministic mean reward on the development seed: 4.78, 4.72, 4.72, 4.77 and 4.78 (mean 4.75).
- Final stochastic mean reward: 4.10, 4.10, 4.13, 4.13 and 4.09.
- The reload check passed for all 5 seeds.
- Each run took about 7 minutes.
- Raw results are in `results/raw/ppo-train-g0.99-seed*/`.

---

## 2026-12-11 PPO training, gamma 1
- Same 5 seeds, with `--gamma 1`.
- Final deterministic mean reward: 4.80, 4.73, 4.63, 4.72 and 4.66 (mean 4.71).
- Final stochastic mean reward: 4.09, 4.15, 4.13, 4.14 and 4.08.
- The reload check passed for all 5 seeds.
- These are development results only. I will compare gamma 0.99 and gamma 1 on the test seeds.
- Raw results are in `results/raw/ppo-train-g1-seed*/`.