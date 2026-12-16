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

---

## 2026-12-11 PPO evaluation script and probe run
- I wrote `scripts/ppo_eval.py`. It has two modes. `probe` runs the checks before testing on the probe market (seed 40,000,000) and writes a candidate freeze file. `test` checks the freeze file and then runs the held-out test markets.
- I ran `python -B scripts/ppo_eval.py probe --run-id probe01`. The output is in `results/raw/ppo-eval/probe/probe01/`. All 7 checks before testing passed. Time 47.4 s.
  1. All 10 final models load, and their parameter hashes match the 10,000,000-step rows in their `dev_curve.csv`. The script reproduced the saved development episodes of all 10 models: the largest reward difference over the 1,000 episodes of each model was 0, within the tolerance of 1e-08. The step-0 models of the two gammas are identical for each seed.
  2. PPO gets [inventory, time], bid comes before ask, and CJ gets the full state. The CJ depths at t = 0.5 and q = -3, 0 and 3 match the reference values within 1e-06. The CJ lookup table (100 times, inventories -105 to 105) is exactly the same as direct CJ calls (largest depth difference 0).
  3. The reward of every probe episode matches the wealth and inventory penalty formula. Largest gap 7.8e-14, within 1e-09.
  4. Every episode has 100 steps and the right done flags, and all rewards and raw actions are finite.
  5. All 19 policies get the same start inventories, mid prices, arrivals and fill uniforms. A rerun and a reversed policy order give the same results, and the development market is different.
  6. The clipping shares are counted per side and bound.
  7. The 19,000 probe rows have unique keys and cover all planned combinations.
- The magnitude tolerance is tau = 0.16277611.

## 2026-12-11 Freeze before the test
- I copied `results/raw/ppo-eval/probe/probe01/manifest.candidate.json` to `configs/ppo_eval_freeze.json`. It stores the SHA-256 hashes of `Plan.md`, the scripts and the inputs of all 10 trained runs.
- I committed `scripts/ppo_eval.py` and `configs/ppo_eval_freeze.json` in commit `83925aa` before the test run.

## 2026-12-11 Held-out test
- I ran `python -B scripts/ppo_eval.py test --freeze configs/ppo_eval_freeze.json --probe-report results/raw/ppo-eval/probe/probe01/checks.json --study-id main` once, at commit `83925aa`.
- The test used the 10 test markets 30,000,000 to 30,090,000 with 1,000 episodes each, so 10,000 episodes per policy. There are 19 policies: 10 trained PPO models, 5 untrained models, CJ raw, CJ clipped, fixed depth 1 and random quotes. The output is in `results/raw/ppo-eval/test/main/attempt-001/`. Time 57.1 s.
- Checks on the held-out test run:
  - The freeze file was committed, and the current inputs and the probe report matched its hashes. The probe report says that all checks passed.
  - The 190,000 episode rows have unique keys and cover all 19 policies in all 10 markets.
  - The largest gap between the episode reward and the wealth and inventory penalty formula was 9.95e-14, within 1e-09.
  - In every market, all 19 policies had the same start inventories, mid prices and random number generator states.
  - Every episode has 100 steps and the right done flags, all values are finite, and the clipped policies stayed inside the action bounds.
  - The CJ lookup table is exactly the same as direct CJ calls.
  - `metadata.json` has `status` = `completed` and `fixture_derived` = `false`, and `checks.json` has `all_passed` = `true`.

### Test reward
| Policy | Mean reward | SD | Gap to CJ clipped | Mean PnL | Mean running penalty | Mean terminal penalty | Mean absolute inventory | Clipping share |
|---|---|---|---|---|---|---|---|---|
| CJ clipped | 5.1566 | 0.0580 | 0 | 6.4661 | 1.3068 | 0.0026 | 1.2539 | 1.49% |
| CJ raw | 5.0750 | 0.0612 | -0.0816 | 6.3845 | 1.3068 | 0.0026 | 1.2539 | 1.49% |
| PPO, gamma 0.99 (mean of 5 seeds) | 4.9164 (4.8481 to 4.9557) | 0.0428 | -0.2402 | 6.1191 | 1.2011 | 0.0016 | 1.1912 | 3.46% |
| PPO, gamma 1 (mean of 5 seeds) | 4.8503 (4.7867 to 4.9232) | 0.0503 | -0.3063 | 5.9278 | 1.0761 | 0.0013 | 1.1017 | 4.32% |
| Fixed depth 1 | 2.1803 | 0.1420 | -2.9763 | 7.3448 | 5.1507 | 0.0138 | 2.6136 | 0% |
| Random quotes | -0.3251 | 0.1127 | -5.4818 | 4.1018 | 4.4159 | 0.0110 | 2.4636 | 0% |
| Untrained (mean of 5 seeds) | -7.9432 (-7.9842 to -7.8792) | 0.0391 | -13.0999 | 0.0118 | 7.9304 | 0.0247 | 3.1544 | 43.7% to 70.9% |

- The reward is PnL minus the running penalty minus the terminal penalty.
- For the single policies (CJ clipped, CJ raw, fixed depth 1 and random quotes), the SD is the SD of the 10 test market means. For the PPO and untrained group means, the SD is the SD across the 5 training seeds.
- The clipping share is the share of side quotes that the policy proposed outside the action bounds. For the policies that execute clipped actions, these quotes were clipped. CJ raw executes its raw depths, so its 1.49% are out-of-bounds proposals that it executed unclipped.
- Every trained PPO model beats its untrained version, random quotes and fixed depth 1.
- The mean reward of PPO with gamma 0.99 is 95.3% of the mean reward of CJ clipped. I use CJ clipped as the reference for the bounded action range, not as the exact optimum of the bounded problem.
- CJ clipped earns 0.08163 more than CJ raw, while both have the same mean running penalty, terminal penalty and mean absolute inventory. In mbt_gym, a depth of 0 or less fills every arrival. So clipping a negative raw CJ depth to 0 does not change the fills, and only stops CJ from quoting through the mid price. This fits the identical inventory penalties of the two versions.
- The untrained models show high clipping shares (43.7% to 70.9% of side quotes clipped at the lower bound 0), near-zero mean PnL (0.0118) and large running inventory penalties (7.9304), giving a mean reward of -7.9432.

### Figure 3 reproduction
| Gamma | Direction scores | Models with 6/6 | MAE per seed (1000 to 5000) | Mean MAE (SD) | Models with MAE <= tau |
|---|---|---|---|---|---|
| 0.99 | 6, 6, 6, 6, 6 | 5/5 | 0.158392, 0.181720, 0.225065, 0.173701, 0.163467 | 0.1805 (0.0265) | 1/5 |
| 1 | 6, 6, 6, 6, 6 | 5/5 | 0.184082, 0.219210, 0.280806, 0.227301, 0.238003 | 0.2299 (0.0349) | 0/5 |

- Gamma 0.99 (main rule): 5/5 models have direction score 6/6, and 1/5 models have MAE <= tau = 0.162776. Both rules need 4/5. So the direction is reproduced, and the magnitude does not agree. Only seed 1000 (0.158392) is within tau. Seed 5000 (0.163467) misses it by 0.000691.
- Gamma 1 (reported in the same way): 5/5 models have direction score 6/6, and 0/5 models have MAE <= tau. So the direction is reproduced, and the magnitude does not agree.
- Separately, as a descriptive result, all 10 models move in the CJ direction at all 12 adjacent inventory steps.
- Spread: the mean signed spread difference (bid + ask, PPO minus CJ) at t = 0.5 is positive for all 10 models, from +0.1963 to +0.4719. Averaged over seeds and the 7 inventories, it is +0.2887 for gamma 0.99 and +0.3263 for gamma 1. 57 of the 70 side quotes of gamma 0.99 and 52 of the 70 side quotes of gamma 1 are deeper than CJ. The spread is not wider at every inventory: for gamma 0.99 the mean spread difference at q = 3 is -0.088, where the inner quote is at or near the lower bound 0.
- Spread vs centre error: the slope of (ask - bid) / 2 against q is -0.3277 for CJ, and the mean slope difference (PPO minus CJ) is -0.0147 for gamma 0.99 and -0.0681 for gamma 1. Comparing half-spread error |(e_b + e_a) / 2| against centre error |(e_a - e_b) / 2| across all 35 (seed, inventory) cells, spread error is the larger component in 28 of 35 cells at gamma 0.99 (89.8% of squared side-depth error) and in 19 of 35 cells at gamma 1 (66.3%). The primary group generally quotes too wide, while the gamma 1 policies also show a noticeably steeper centre response to inventory.
- PPO has a lower mean absolute inventory than CJ clipped (1.19 for gamma 0.99 and 1.10 for gamma 1, against 1.25) and a lower running penalty, but also a lower PnL (6.12 and 5.93, against 6.47).

### Gamma comparison
| Training seed | Reward, gamma 0.99 | Reward, gamma 1 | Difference | MAE, gamma 0.99 | MAE, gamma 1 | Difference |
|---|---|---|---|---|---|---|
| 1000 | 4.9557 | 4.9232 | -0.0326 | 0.1584 | 0.1841 | +0.0257 |
| 2000 | 4.9022 | 4.8570 | -0.0453 | 0.1817 | 0.2192 | +0.0375 |
| 3000 | 4.8481 | 4.7867 | -0.0615 | 0.2251 | 0.2808 | +0.0557 |
| 4000 | 4.9371 | 4.8596 | -0.0775 | 0.1737 | 0.2273 | +0.0536 |
| 5000 | 4.9389 | 4.8254 | -0.1135 | 0.1635 | 0.2380 | +0.0745 |

- Differences are gamma 1 minus gamma 0.99.
- Reward: mean difference -0.0661, median -0.0615, SD 0.0315, 95% paired t-interval (df = 4) [-0.1051, -0.0270]. The interval is below zero. The means that leave out one pair range from -0.0744 to -0.0542. The correlation of the seed means is 0.78. The standard error of the paired difference over the 10 test market batches is 0.00439.
- MAE: mean difference +0.0494, median +0.0536, SD 0.0187, 95% paired t-interval (df = 4) [+0.0262, +0.0726].
- In all 5 pairs, gamma 0.99 has the higher reward and the lower MAE. The direction scores are 6 for both gammas in every pair.
- Reward accounting (means of 5 seeds): gamma 0.99 has PnL 6.11908, running penalty 1.20110 and terminal penalty 0.00157. Gamma 1 has PnL 5.92778, running penalty 1.07614 and terminal penalty 0.00129. The difference is -0.19130 in PnL, +0.12496 from the lower running penalty and +0.00028 from the lower terminal penalty, which gives -0.06606 in reward.
- This paired advantage of gamma 0.99 holds for these hyperparameters, the budget of 10,000,000 steps and this market. Possible reasons include a higher variance of the value and advantage estimates with gamma 1, gamma 1 not being tuned, or training not being finished after 10,000,000 steps. I do not claim a general benefit of discounting.

### Figures
- I wrote `scripts/plot_ppo_eval.py` after the frozen test run. It only reads the saved tables in `results/raw/ppo-eval/test/main/attempt-001/`. It draws three figures in the output folder (default `figures/ppo-eval/`), each as `.png` and `.pdf`:
  - `figure3_ppo_vs_cj`: bid and ask depths at t = 0.5 for inventories -3 to 3, with CJ, the 5 seeds and their mean for each gamma.
  - `policy_grid_over_time`: heatmaps over time (0.00 to 0.99) and inventory (-10 to 10) of the clipped depths of CJ, the mean of the 5 gamma 0.99 models, and PPO minus clipped CJ, for bid and ask.
  - `eval_reward_and_gamma`: the paired test reward and the paired Figure 3 MAE of gamma 0.99 and gamma 1 for each training seed, with the CJ rewards and tau as reference lines.
- Plot command: `D:\Anaconda3\envs\mbtgym\python.exe -B scripts/plot_ppo_eval.py`

### Quote grid over time (exploratory)
- At q = 0 and t = 0.99, the mean gamma 0.99 PPO spread is 0.953 wider than the clipped CJ spread (+0.492 bid and +0.461 ask).
- Over much of the grid, the mean clipped gamma 0.99 PPO depths change less with time than the clipped CJ depths. I describe this as weak time dependence at many sampled inventories.
- The grid weights each (t, q) state equally, while the episode-reward calculation weights states according to the paths the policy actually visits.
- This grid was not part of the main measures, so I treat these observations as exploratory.

## 2026-12-11 — Discrete-time DP reference solution (post-test explanatory analysis)
- After seeing the frozen held-out test results (`attempt-001`), I added `scripts/dp_reference.py` as a post-test explanatory analysis to compute the discrete-time dynamic programming (DP) reference solution of the `mbt_gym` market, which is exact when cash clipping is inactive (`1e1aa38`, `T = 1.0`, `n_steps = 100`, `dt = 0.01`, `lambda = 10`, `kappa = 1.0`, `phi = 0.5`, `alpha = 0.001`, `max_inventory = 100`, action bounds `[0, 4.605170249938965]` in float32, `q_0 ~ Uniform{-4..4}`). This does not alter the frozen test protocol or primary verdicts.
- Command: `D:\Anaconda3\envs\mbtgym\python.exe -B scripts/dp_reference.py --ppo-models require`
- Recompute from the committed full policy tables, without the 10 model `.zip` files: `D:\Anaconda3\envs\mbtgym\python.exe -B scripts/dp_reference.py --ppo-models tables`. This reads `results/raw/dp-reference/ppo_full_policy_tables.npz`, checks its SHA-256 hash, and writes to `results/raw/dp-reference-recheck/`.
- Output folder: `results/raw/dp-reference/`. Runtime: `80.3 s` (`0.04 s` for `gamma = 1` DP, `0.08 s` for `gamma = 0.99` DP, `18.1 s` for real-market rollout checks). `PPO grid source: full_model_query` (all 10 saved final PPO models queried deterministically across all `201 x 100` states with zero tail extrapolation).

### Verification and global optimality checks
- Input provenance: all file SHA-256 digests in `results/raw/ppo-eval/test/main/attempt-001/` and all model hashes in `configs/ppo_eval_freeze.json` matched. The queried PPO actions on `q in [-10, 10]` were bit-identical to `attempt-001/policy_grid.csv.gz`.
- Strict concavity and optimality: in fill-probability coordinates, `max rho = c * kappa * |K|` (with `c = lambda * dt = 0.1` and `K` on the full continuation `F(q')`) is `0.100199` for `gamma = 1` and `0.063596` for `gamma = 0.99` (both at `t = 0, q = 96`), well below `1`, confirming a unique global optimum at every interior state. Max KKT residual is `1.17e-17` (`gamma = 1`) and `2.20e-17` (`gamma = 0.99`), with `0` boundary KKT residual at `q = +-100`.
- Symmetry: `max |V(t, q) - V(t, -q)|` is `1.82e-12` (`gamma = 1`) and `2.73e-12` (`gamma = 0.99`); mirrored bid-vs-ask quote asymmetry is at most `2.58e-14` and `5.15e-14`.
- Agreement with `attempt-001` and `mbt_gym`: exact Markov-chain expectations stratified by the actual test start inventories match all 14 held-out test means with `max |z| = 0.527`. Fresh 100,000-episode `mbt_gym` rollouts on dedicated non-test seeds (`70,100,000` to `70,140,000`) agree on the reward with `max |z| = 1.30`. Across all four reported quantities, including PnL and the penalties, the largest `|z|` is `1.76`, for the running penalty of `cj_clipped`. The rollouts had `0` cash-clipping events (max `|cash|` `1315.5` vs `X_max = 10040`). This is strong evidence that cash clipping is inactive for this comparison, but not a proof over all possible paths.

### Exact Markov-chain expected values (uniform start `q_0 in {-4..4}`)
| Policy | Undiscounted `J_1` | Discounted `J_0.99` |
|---|---|---|
| DP, gamma 1 | 5.15607 | 3.05700 |
| DP, gamma 0.99 | 5.13503 | 3.07227 |
| CJ clipped | 5.15553 | 3.05794 |
| CJ raw | 5.07382 | 2.98565 |
| PPO, gamma 0.99 (mean of 5 seeds) | 4.93081 | 2.92953 |
| PPO, gamma 1 (mean of 5 seeds) | 4.86838 | 2.87037 |
| Fixed depth 1 (`fixed_1`) | 2.22106 | 1.59311 |
| Random quotes (`random_uniform`) | -0.30698 | -0.08477 |

- Both `J_1` and `J_0.99` include the constant `-alpha * q_0^2 * (dt / T) * sum(gamma^k)` term (`k = 0..99`).
- Replacing clipped CJ (`5.15553`) with the discrete-time DP reference (`5.15607`) changes the undiscounted gap by `0.00054` (`0.01%`), so switching to the discrete-time reference barely changes PPO's deficit. This number does not separate time discretisation from action clipping. At `t = 0.5, q in [-3, 3]` the DP and CJ quote curves have MAE `0.0109` (spreads `2.3165` vs `2.3358` at `q = 0`, and `2.2844` vs `2.3077` at `|q| = 3`).
- The exact DP policy wins under its own objective: `DP, gamma 1` is higher on `J_1` (by `0.02104`), and `DP, gamma 0.99` is higher on `J_0.99` (by `0.01526`). In contrast, the 5-seed `gamma = 0.99` PPO group mean is higher than the `gamma = 1` PPO group mean on both `J_1` (by `0.0624`) and `J_0.99` (by `0.0592`). Therefore, changing the discount factor of the exact optimal policy alone does not reproduce the ordering of PPO on `J_1`. This comparison does not isolate whether training dynamics, function approximation, or deterministic deployment caused the flip.

### Bellman-regret decomposition and static frozen-time benchmark
| Policy group (5-seed mean, `J_1` loss vs DP `gamma = 1`) | Total regret | `q = 0` | `abs(q) = 1..3` | `abs(q) = 4..10` | `abs(q) >= 11` | `t in [0, 0.5)` | `t in [0.5, 0.8)` | `t in [0.8, 0.99]` |
|---|---|---|---|---|---|---|---|---|
| PPO, gamma 0.99 | 0.22526 | 0.07738 (34.4%) | 0.14331 (63.6%) | 0.00458 (2.0%) | <0.00001 | 0.05446 (24.2%) | 0.07042 (31.3%) | 0.10039 (44.6%) |
| PPO, gamma 1 | 0.28769 | 0.10588 (36.8%) | 0.17907 (62.2%) | 0.00273 (0.9%) | <0.00001 | 0.07699 (26.8%) | 0.08830 (30.7%) | 0.12239 (42.5%) |

- The Performance Difference Lemma identity holds per start inventory `q_0` to max error `1.07e-14` (`gamma = 1`) and `3.61e-15` (`gamma = 0.99`).
- Roughly 98% of PPO's reward loss sits in the frequently visited core inventory states `|q| <= 3`, and 44.6% (`gamma = 0.99`) occurs in the last 20 decision steps (`t in [0.8, 0.99]`).
- `static_dp_curve` evaluates the 100 frozen-time slices of the dynamic DP policy (`gamma = 1`, scored on `J_1`). Freezing the DP quotes at `t = 0.50` achieves `5.08166` (loss `0.07440`). The best slice is `t* = 0.53` with `J_1 = 5.08201`, which leaves a gap of `0.07406` to the dynamic DP (`5.15607`). This is the smallest gap among those 100 frozen slices, and therefore an upper bound on the minimum unavoidable loss of any time-invariant inventory policy. A freer static inventory policy could do even better.
---

## 2026-12-12 to 2026-12-13 — Stage 3 core modules (Modules 1–4) and frozen step-0 calibration
- After freezing the Stage 3 design in `Plan.md` (`be7e320`), I built and verified the Stage 3 core modules in small commits on the Windows 11 coursework laptop (`Python 3.10.22`, `torch 2.14.1+cpu`, `numpy 1.23.5`, `scipy 1.15.3`, `gym 0.26.2`, `stable-baselines3 1.6.2`):
  - **Module 1 (`e7bbfb7`):** I used `src/seed_registry.py` and `configs/seed_registry.json` to check for unintended seed overlap. All four arms share the same ten training seeds (`6,000` to `15,000`). I reserved five seeds for calibration initialisations (`22,000,000` to `22,004,000`) and four for probe draws (`23,000,000` to `23,003,000`), all in steps of `1,000`. I reused Stage 2 seed `1,000` for the Arm A parity check.
  - **Module 2 (`2ec48d8`):** `src/action_maps.py` — bounded spread/centre action map (`u, v -> delta_bid, delta_ask in [0, h]`) and SB3 wrapper for Arms B and D.
  - **Module 3 (`12d9c94`):** In `src/symmetric_policy.py`, I applied inventory reflection to the actors of Arms C and D. Reversing the inventory swaps the deterministic bid and ask depths and mirrors the distribution of sampled quotes. I kept the critic unconstrained in all four arms.
  - **Module 4 Commit 1 (`5c4e9ef`):** `src/arm_factory.py` — unified 4-arm factory (Arms A, B, C, D) with exact Arm A parity checks against the committed Stage 2 baseline on seed `1000` (step-0 policy hash `9ccdedd938a8ef00f44e9611c21ac6433b2a97ff24d46b4cdff509fca67d6a00`, 100k-step hash `55d7643bcb8053ac71451a9a67bba0984abbe552e547a334f6ea064ba7817eb8`). All 7 self-tests passed on the laptop with `--require-laptop-hashes`.
  - **Module 4 Commit 2 (`61e2b70`):** `src/numerical_guards.py` — finite-tensor/loss/gradient guards and checked PPO training wrapper, preserving bit-identical Arm A 100k parity (`55d7643b...`, Adam state `0ae0ee97...`). All 9 self-tests passed on the laptop (`287.2 s`) with `--require-laptop-hashes`.
  - **Module 4 Commit 3 (`800c00b`):** In `src/calibration.py`, I fitted one set of starting parameters for B and D against A using 64 Gaussian draws at each of 900 states (`k/100` for `k = 0..99`, `q in {-4..4}`) across five initialisations, then rebuilt the policies and checked the five quote statistics on all 1,024 draws per state (including the 64 used for fitting), with runtime, git provenance, schema, and pre-link TOCTOU checks. All 8 self-tests passed on the laptop (`94.0 s`, 0 Python warnings, Windows result fingerprint `6819ef275f187aebac27939eef580ca9930604fc6144e8e9ae60388c79b0f507`).

### Frozen step-0 calibration (`configs/stage3_calibration.json`)
- Command: `D:\Anaconda3\envs\mbtgym\python.exe -B -m src.calibration --write-config`
- Runtime and provenance: Windows 11 (`Windows-10-10.0.26300-SP0`), laptop step-0 hash `9ccdedd938a8ef00...`, git `status = ok`, commit `800c00bd3efe7c124d8474d626b03ae927896923`, `clean = true`, runtime `27.9 s`, `created_utc = 2026-12-13T00:49:21Z`.
- Output file: `configs/stage3_calibration.json` (raw and LF SHA-256 `d4e483328db2c977e6aa39b87ba3990ed253817614796c3e31ff2242c3f534a2`, payload SHA-256 `71c4ae822eb6399b3c9396be69e4b1f96954ce81a19a3d3b11334eb5b96f945c`).
- Fitted shared parameters (`b_v = 0.0` fixed; Nelder-Mead, 139 evaluations, `converged = true`, no bound hit):
  - `b_u = -2.8101382281473626` (`-0x1.67b29c0590ef8p+1`, float32 `0xc033d94e`)
  - `log_std_u = 0.08930286420774669` (`0x1.6dc8d71361e60p-4`, float32 `0x3db6e46c`)
  - `log_std_v = 0.4434238227118168` (`0x1.c610e503421acp-2`, float32 `0x3ee30873`)
- Step-0 quote statistics vs Arm A on `all_1024` (tolerance `0.05`, `all_within_tolerance = true`, `confounds = []`):
  - Arm A reference: `mean_bid = 0.398182`, `mean_ask = 0.399216`, `sd_bid = 0.583028`, `sd_ask = 0.584256`, `correlation = -0.001449`.
  - Max absolute gap on `all_1024`: Arm B `0.005761`, Arm C `0.000026`, Arm D `0.005757`.
  - Max absolute gap on `other_960`: Arm B `0.006146`, Arm C `0.000026`, Arm D `0.006141`.
  - Max absolute gap on `search_64`: Arm B `0.001060`, Arm C `0.000026`, Arm D `0.001098`.
- All ten target gaps were within tolerance, although `49.99%` of Arm A's sampled bid depths and `49.96%` of its ask depths were exactly zero, compared with none for B or D.
- Replay check: `0.000e+00` difference; Arms B and D both build cleanly from the frozen file.

## 2026-12-13 Stage 3 pre-flight gate, run ledger, training worker and orchestrator
- `1f6ff4e`: I added `scripts/check_stage3.py`, a read-only pre-flight gate that checks the Stage 3 start before
  the long runs. Its 17 checks cover the environment and the pinned mbt_gym commit, the seed registry, the action
  maps, the reflection policies, the frozen calibration, the four-arm factory, a short guarded training run, the
  100,000-step parity of Arm A with Stage 2, the market path and random draws across the arms, saving and
  reloading, guarded training after a reload, and chunked training. The commit message records 17 of 17 checks
  passed on Windows 11.
- `3508f25`: I added the receipt of the gate run on commit `1f6ff4e`,
  `results/raw/stage3-gate/receipt_1f6ff4e.json`. It records `mode` = `all`, 17 of 17 checks passed,
  0 warnings and `production_authorised` = `true`.
- `df8a0fe`: I added `src/run_ledger.py`, the run ledger of the four-arm training batches. It uses only the
  standard library. It checks the gate receipt, the frozen files, git and mbt_gym, the frozen `batch.json`, the
  attempt folders and their started and finished records, and it scans a batch to give one verdict per task.
- `182710e`: I added `src/train_worker.py`, which trains one arm with one seed in one attempt folder and writes
  `train_ok.json` or `failed.json`, and `scripts/train_arms.py`, the orchestrator that freezes a batch, holds the
  batch lock and starts the workers. I also added `.gitattributes` with the line `results/raw/** -text`, so git
  keeps the bytes of the records and checkpoints in `results/raw/` unchanged.

## 2026-12-13 Stage 3 seeds, budget and development evaluation output
- Budget and seeds: the main Stage 3 batch has 40 runs, 4 arms with the 10 paired training seeds 6000 to 15000,
  each trained for 10,000,000 steps. Checkpoints are saved at step 0 and then every 1,000,000 steps, so 11 per run.
- Extension seeds: I do not run the extension seeds 16000 to 20000. The main batch is the 40 runs above. I record
  this before any Stage 3 return, including the development curves, is looked at, as `Plan.md` asks.
- Seed roles:
  - 10,000,000 is the Stage 2 development market (`scripts/check_env.py`). Stage 3 never uses it.
  - 20,000,000 is the Stage 3 development training seed. The smoke batches and the parallel proof train on it.
  - 21,000,000 is the market of the Stage 3 development learning curves. It is never used for training.
  - `scripts/check_stage3.py` already used 21,000,000 as a market for functional checks: the market path check
    across the four arms, and one deterministic episode of each reloaded model. These checks recorded only whether
    the arms agreed, counts and finiteness, not the returns of any development episode.
- The output of the Stage 3 development evaluation (about 35 MB) will be tracked in git.

## 2026-12-14 Stage 3 development evaluation script

- I added `scripts/eval_dev.py` (1,337 lines, SHA-256
  `945e28698bf8e863000e1f0b7f38962e23da9016d65ea5659b120b2b0c9ff29a`).
  It evaluates the Stage 3 batches on the development market (seed 21,000,000): the learning curves, the initial
  quote moments of every seed and the list for Module 6. It replaces the earlier 4,855-line version of the same
  script (SHA-256 `f5bf418d4f5f37f80e17169c779c55bb8a20fefb71187054c92f020e1275a0d2`), which was never committed.
- The scientific code is the same as in the earlier version. Only the checks around it are simpler. Before any main
  development result existed, I decided three things:
  - The operational rules R3, R7, R8, R11, R12 and R13 of the locked design are amended as listed below. R1, R2, R4,
    R5, R6, R9 and R10 stay as they were. The scientific protocol, seeds, metrics, thresholds and hypotheses are
    unchanged.
  - A main run on a runtime that differs from the pinned versions is refused (exit 2) before any folder is made.
  - The earlier 4,855-line version is kept outside the repository as the reference, with its SHA-256 above.
- Amended rules (old rule -> new rule):
  - R3. Old: other batch locks checked before and after taking the lock; refuse if a `batch.lock` already exists;
    hold the batch lock with the orchestrator token rules; full-hash scan inside the lock before and after; check
    the token before publishing; release in `finally`; `verify` is read-only and refuses on an active lock. New: the
    same checks with the plain batch lock (`with` block), the lock checked once before writing `verification.json`,
    a check after the release that `batch.lock` and `batch.lock.maint` are gone (never deleted), and `verify`
    refuses an active lock. The token rules at release and the handling of stale locks are dropped.
  - R7. Old: gzip with mtime 0 and a fixed internal name; fixed column and row order, UTF-8, LF, 17 significant
    digits; hashes on the decompressed canonical text; data and config first, `verification.json` last; its digest
    kept outside it. New: the canonical text, the gzip rules, the exclusive writes and `verification.json` last
    stay. There is no separate config file; its content is in `verification.json`. The checks of temporary files
    and the checks after publishing are dropped.
  - R8. Old: the ledger checks with the raw, Git and mbt_gym checks on; any problem is BLOCKED or refused; batch,
    accepted attempts and digests re-checked before publishing; the runtime of this run is measured; an off-pin
    runtime gives DIAGNOSTIC, but a bad source, ZIP, parameter, model or non-finite value stays BLOCKED. New: the
    ledger checks and the re-check before publishing stay. A main run on an off-pin runtime is refused (exit 2)
    instead of DIAGNOSTIC; a smoke run on an off-pin runtime stays DIAGNOSTIC.
  - R11. Old: the counts in `verification.json` follow the real batch size; BLOCKED records the failed stage and
    what was verified so far; the reverse-order test is separate, marked "not run" when the official run did not do
    it, with the smoke evidence cited; summaries are recomputed from the per-episode tables every time; training
    time per run is recorded, with the note that it was measured with parallel workers. New: the real counts, the
    BLOCKED stage, the reverse-order test in smoke only, the recomputation and the training time stay. The main run
    names its smoke list with `--smoke BATCH/EVAL` and checks that list once: a finished four-arm DIAGNOSTIC list
    of the same batch, sources and runtime, with a passed reverse-order check. The smoke list is not searched for
    automatically.
  - R12. Old: batch id and eNN fixed before the official evaluation; the first complete eNN on the pinned runtime is
    official; a replacement only after a BLOCKED technical failure, with the original, the reason and the link kept;
    never chosen by the curve; its path and digest committed before Module 6. New: the main id defaults to e01, and
    `--reason` is needed when an earlier main folder exists or the id is not e01. A new main run is refused if an
    earlier main list is a hand-over list (PASS or PASS_WITH_CONFOUNDS), or cannot be read or contradicts itself. The
    new list records every earlier main folder with its verdict or "unfinished". The chain of replaced lists is
    dropped. Recovery after a technical failure is manual and recorded here.
  - R13. Old: 0 = finished with PASS, PASS_WITH_CONFOUNDS or DIAGNOSTIC; 1 = BLOCKED or an error; 2 = refusal;
    130 = interrupted; `verify` returns 1 on a BLOCKED or missing output; exit 0 alone never allows the hand-over.
    New: the same codes 0, 1 and 2, and Ctrl+C returns 1 instead of 130.
- Other deliberate simplifications:
  - There is no stale-lock recovery and no `--abandon` command.
  - Earlier main folders are checked before the run and again after the lock is taken, before the folder is made.
    The second check at the end of the run and a recursive re-check of earlier evaluations are dropped.
  - Temporary files of the self-test are not cleaned up by the script itself if it is stopped. A wrong command line
    gets exit 2 from `argparse` itself.
  - `verify` does not check the start inventories. They are still checked during the run (common random numbers).
  - A damaged batch gives BLOCKED (1). An incomplete batch is refused (2).
- Checks:
  - `python -B scripts/eval_dev.py --self-test` on the laptop: 38 of 38 checks passed.
  - Comparison with the earlier version on a stand-in batch of 40 runs and 11 checkpoints, 3 episodes per point,
    plus the stand-in smoke batch k01. Verdicts, exit codes, the per-episode tables, `curve.csv`, `summary.csv`,
    `moments.json`, the final model hashes, the grid hashes and the replay differences were identical in three
    cases: only C flags, main PASS; B or D over the threshold, main PASS_WITH_CONFOUNDS; a failed replay in main,
    BLOCKED at the stage evaluate. This shows the same results only on these fixed inputs.
  - Still to do: the same comparison with the real smoke batch k01 on the laptop.
- Known minor issues, not fixed because they do not change any result:
  - If Ctrl+C stops the run inside the evaluation, the printed interrupt message can be the older one. The exit
    code 1 is correct. If `verification.json` was written, it is checked with `verify`.
  - If another process takes the batch lock in the short time between the first check and the lock, the refusal can
    return exit 1 instead of 2.
  - An unexpected error that the script does not catch prints a Python traceback instead of a short message.

## 2026-12-14 to 2026-12-15 Stage 3 training batches and development evaluation

- `1eab668`: I fixed the interrupt message of `scripts/eval_dev.py`. If Ctrl+C stops the run inside the
  evaluation, the message now says to check the evaluation folder with `verify` before any new run. The earlier
  message said that the lock is released and that a folder without `verification.json` is unfinished. The file has
  1,337 lines, SHA-256 `6a7ee7694eccdacd1958b368804f8304eccf6a846ad630cb58bfcd131058e028`.
- Parity batch p01: Arm A, seed 1,000, 100,000 steps. `batch.json` SHA-256
  `7cc4e80c77d9bc183b7f3c6f9e60ee240249b1e311935f31a1bd0d9d2b091bb9`. The worker finished with the final parameter
  hash `55d7643bcb8053ac...`, the same 100,000-step hash as the Stage 2 baseline recorded on 2026-12-12. p01 is the
  parent batch of b01. The recorded step-0 parameter hash
  `9ccdedd938a8ef00f44e9611c21ac6433b2a97ff24d46b4cdff509fca67d6a00`, parameter hash at 100,000 steps
  `55d7643bcb8053ac71451a9a67bba0984abbe552e547a334f6ea064ba7817eb8` and Adam hash at 100,000 steps
  `0ae0ee973c36f884e3a8bf3c625430470a89f1cff66e1ea528a6f6e1d77468bd` equal the three laptop hashes of the gate that
  `check-parity` compares.
- Chunk check: smoke batch k10 (Arms A and D, seed 20,000,000, 1,000,000 steps in chunks of 100,000) `batch.json`
  SHA-256 `a40d30ebe58c08bfcc0ac8c47d338bc17ec397f44d8758cf81c3c2414a13252d`, and smoke batch k11 (the same, in one
  chunk of 1,000,000) `batch.json` SHA-256
  `b8fee810c45293577e790f2005a37d33d2752a1f4c9bbddbd8cc897d85e1efc6`. For Arms A and D, the accepted `train_ok.json`
  records of k10 and k11 are the same in every field that `check-chunks` compares: the final parameter and Adam
  hashes, the grid quote hash, the step-0 hashes, the generator and runtime fingerprints, the host, the total steps,
  and the final step, update and Adam step counts.
- Parallel proof on seed 20,000,000: wave batch w01 (Arms A, B, C and D trained together) `batch.json` SHA-256
  `c9547777846edb5d250efc91e38943f9bda26e21a63f5e5372ee6b61d1c7bc6e`, solo batch d01 (Arm D alone) `batch.json`
  SHA-256 `f6a6e95c85a1b456ff17450e094cb0f1f09caf5b3f3c46e608d95b287625a1aa`. The four wave runs started at
  21:17:27 UTC and finished between 21:30:09 and 21:34:12 UTC; they trained together for 762 s. The solo Arm D run
  went from 21:34:52 to 21:48:03 UTC. Arm D was identical in the wave and solo runs across all 11 checkpoints
  (`identical` = `true` in the parallel qualification stored in the b01 `batch.json`).
- Smoke batch k01: Arms A, B, C and D, seed 20,000,000, 200,000 steps, checkpoints at 0, 100,000 and 200,000.
  `batch.json` SHA-256 `102278e92c94b0d997486ad9ae4fa626ce0b8801e3cabc85ab8ef1cdc63cbca0`.
- Before freezing the main batch b01, I asked for independent opinions on whether to freeze it now, and all of them
  agreed. I decided to freeze b01 now. The smoke evaluation needs `main/b01/batch.json`, because it records the b01
  SHA-256 and the official run cites the smoke. So b01 was frozen first, and the smoke evaluation followed. The b01
  `batch.json` was written at 2026-12-14T22:12:34Z, and the smoke evaluation started at 2026-12-14T22:12:41Z.
- Main batch b01 frozen: 4 arms, seeds 6000 to 15000, 10,000,000 steps in chunks of 1,000,000, 4 workers,
  `batch.json` SHA-256 `b8b2a407fe0a47a3fb67955bb8ccdc270644d63a1fafec11362b79841eb5f913`. Its extension decision
  records `run_extension_seeds` = `false`, recorded at 2026-12-14T21:01:36Z. This time is earlier than the parallel
  proof because b01 reuses the decision time recorded when its parent batch p01 was frozen.
- Smoke evaluation `eval_dev.py smoke --batch-id k01 --eval-id e01`: verdict DIAGNOSTIC, exit 0, and `verify`
  exit 0. The reverse-order check passed. `results/raw/stage3-dev/smoke/k01/e01/verification.json` SHA-256
  `29682fd3a535be020d999e3eaa25307081e3034662c572d0cd0936ca894c7e76`. This list and the official list b01/e01 were
  produced by the evaluator at commit `1eab668` (`scripts/eval_dev.py` SHA-256
  `6a7ee7694eccdacd1958b368804f8304eccf6a846ad630cb58bfcd131058e028`), as the source records show.
  The `batch.json` files of p01, k01 and b01 record the same head commit `1eab668`.
- Cross-check on the real smoke batch k01: I compared the committed `scripts/eval_dev.py` with the earlier
  4,855-line version (SHA-256 `f5bf418d4f5f37f80e17169c779c55bb8a20fefb71187054c92f020e1275a0d2`), which is kept
  outside the repository. All 12 compared items matched: (1) exit code; (2) verdict; (3) `ready_for_module6`;
  (4) failed stage; (5) file names; (6) `curve.csv`; (7) the per-episode table `episodes_s20000000.csv.gz`;
  (8) `moments.json`; (9) `summary.csv`; (10) final paths, ZIP hashes, parameter hashes, grid hash and replay gaps,
  checked together as one item; (11) `verify` exits 0 for the two versions; (12) the earlier version exits 0.
  The tables were compared after decompression, with CRLF turned into LF, and
  `moments.json` was compared as parsed JSON with no keys removed. The earlier version gave
  DIAGNOSTIC with exit 0. Its `verification.json` in the comparison folder has SHA-256
  `c1253e3206129bc3684aebda5c3516c2ff8baeaa8f5a5edfcd42dea94a1f6cbe`.
- Main training `train_arms.py run --mode main --batch-id b01`: 40 runs, 4 arms with the seeds 6000 to 15000, step
  1000, 10,000,000 steps each, at most 4 workers. It started at 2026-12-14T22:25:22Z, and the last worker exited at
  2026-12-15T00:51:26Z, about 2 h 26 min. The final line was "batch b01: {'completed': 40}, training_complete True,
  stopped False". Every worker exited with code 0, and `batch.lock` was released. `index.json` records
  `{"completed": 40}` and `training_complete` = `true`.
- Official development evaluation `eval_dev.py run --eval-id e01 --smoke k01/e01`: it started at
  2026-12-15T01:03:25Z and printed "main batch b01: 40 runs, runtime pinned". For each of the 10 seeds it printed
  "44 checkpoints evaluated, moments measured" and wrote `episodes_sNNNNN.csv.gz`. The verdict was PASS at
  01:08:42 UTC, exit code 0, after 317.2 s. `verify --mode main --batch-id b01 --eval-id e01` gave verdict PASS.
  `results/raw/stage3-dev/main/b01/e01/verification.json` SHA-256
  `226c7d5cbcd1a64b98fde94f21b7360877cf84c0e723acf642c9d6f43359cde4`. It cites the smoke list k01/e01 and records
  `ready_for_module6` = `true`. No reward values were looked at.
- Neither directory is committed yet. I will track `results/raw/stage3-dev/` in Git as planned. I have yet to
  decide which files from `results/raw/stage3/` to track.
- Next: the Module 6 final evaluation on the test markets, starting with its design.

## 2026-12-15 Module 6 test evaluator, report script and freeze

- The test evaluator `scripts/eval_test.py` was added in four commits. `a4d4bd4` added the first part,
  `43581c1` added the probe, `ac1515c` added the freeze, and `94adf40` added the test run. The committed
  file has 1,658 lines, SHA-256 `0d8aa50edcfe6e3b312efc56379a221567ee36f8b555350bfacd04c968bf0f89`.
- `34f2086`: I added `scripts/report_stage3.py`. It reads the saved test outputs and writes the tables
  and figures. It does not rerun the markets. The file has 1,816 lines, SHA-256
  `509319519e2198ac08d7f580d67b224d9ca9de32435f3dc702e5d2ddf24298ca`.
- After these two scripts were committed, I ran the self-test of `scripts/eval_test.py` on the laptop.
  It passed 84 checks. The self-test of `scripts/report_stage3.py` passed 50 of 50 checks.
- Probe p01, `scripts/eval_test.py probe --id p01`, ran on the laptop at commit `43581c1`. It used the
  real b01 final models on the development market seed 21,000,000. It started at 2026-12-15T02:37:05Z
  and finished at 2026-12-15T02:38:07Z, in 62.8 s. The status was passed, and the runtime was on the
  pin. `results/raw/stage3-test-probe/b01/p01/run.json` SHA-256
  `d4e5408874140edee110492b2c297699828582ef13804dc45fdc33d2e93d9fdf`.
- Probe p02, `scripts/eval_test.py probe --id p02`, ran on the laptop at commit `34f2086`, after the
  report script was committed. It used the same development market seed 21,000,000. It started at
  2026-12-15T22:32:19Z and finished at 2026-12-15T22:33:21Z, in 61.6 s. The status was passed, the
  runtime was on the pin, and the source was clean. The anchor absolute error was 0.0 for DP gamma 1
  and 8.881784197001252e-16 for clipped CJ. The replay maximum absolute difference was 0.0 over 40
  replays. The largest reward-identity gap was 5.3290705182007514e-14. Cash bound hits were 0. The
  largest absolute z was 1.8612352899168154, and no case was flagged to investigate.
  `results/raw/stage3-test-probe/b01/p02/run.json` SHA-256
  `ab7078df3609632a2ce9db170642fab4ab3d4962057093f67f4e7929dd0db359`.
- I then ran `scripts/eval_test.py freeze --probe p02` on the laptop. It wrote
  `configs/stage3_test_freeze.json` at 2026-12-15T22:34:56Z. The freeze records 40 models and 84 policy
  modes, probe p02 with status passed, and the evaluator SHA-256
  `0d8aa50edcfe6e3b312efc56379a221567ee36f8b555350bfacd04c968bf0f89`. It cites the hand-off
  `results/raw/stage3-dev/main/b01/e01/verification.json`, SHA-256
  `226c7d5cbcd1a64b98fde94f21b7360877cf84c0e723acf642c9d6f43359cde4`, which cites the smoke list
  `results/raw/stage3-dev/smoke/k01/e01/verification.json`, SHA-256
  `29682fd3a535be020d999e3eaa25307081e3034662c572d0cd0936ca894c7e76`. The freeze file SHA-256 is
  `056f352533d4eea9d3c62ac9a617bbc62e80a55622ecab0d163249173ea9ac39`. The official test run t01 has
  not been run.
- Deviation, 15 December 2026. Before the official freeze, functional checks on a separate Linux
  computer used for development ran the test evaluator on the registered test-market seeds
  60,000,000 to 60,090,000, with the registered random-quote seeds 80,000,000 to 80,090,000 and the
  registered sampled-action noise seeds 81,000,000 to 81,090,000. The models were the real b01 final
  models. The hand-off SHA check was patched to the copy on that computer, and the runtime-pin check
  was skipped, because that computer is not the pinned laptop runtime. The run was repeated to check
  reproducibility. The console showed a reward-identity gap of 6.75e-14, 0 cash hits, a
  regret-identity error of 7.7e-15 and a largest absolute z of 2.24. These were
  implementation-validation diagnostics, not the planned performance estimates or arm comparisons.
  No J value, contrast or arm comparison was looked at. The generated outputs were deleted unread
  and were never committed. `git log --all -- results/raw/stage3-test` lists nothing. This departed
  from the plan to keep the test markets unused until the official test run. The evaluation uses
  fixed random seeds for the test markets, the random quotes and the sampled PPO actions. Nothing
  in the freeze, the seeds, the metrics or the models was chosen from that run. No model selection
  or scientific decision was based on those outputs. Later functional checks on that computer used
  development seeds only.
- The freeze file, the b01/e01 hand-off, the k01/e01 smoke list, the probe outputs p01 and p02, and
  this notebook entry are not committed yet. They are the files for the freeze commit, which comes
  before t01. `results/raw/stage3-dev/` will be tracked in that commit as planned. I have yet to decide
  which files from `results/raw/stage3/` to track.
- Next: commit the freeze files and this notebook entry, then run t01 once.

## 2026-12-16 Module 6 official test and report

- After the freeze commit `4135909` (2026-12-16 00:42:27 UTC), I ran
  `scripts/eval_test.py run --id t01` once on the laptop. It started at
  2026-12-16T00:44:18Z and finished at 2026-12-16T00:48:47Z, in 269.6 s. The status
  was passed. The runtime was on the pin, and the source was clean. The run covered
  40 final models and 84 policy modes on 10 test markets, with 1,000 episodes per
  mode per market, 840,000 episodes in all.
- The largest reward-identity gap was 6.750e-14. Cash bound hits were 0. The largest
  regret-identity error was 7.605e-15. 800 cells were checked. The largest absolute
  z was 2.24 over 44 policies, and no absolute z was above 3.
  `results/raw/stage3-test/b01/t01/run.json` has SHA-256
  `41099c7c5fa59ee9576183f55361e3ae83ecaa2beeaaaf26462d7ee3d26c5f04`.
- I committed the 16 raw output files under `results/raw/stage3-test/b01/t01/` in
  `31a3608` (2026-12-16 01:01:18 UTC). That folder is the only test run under
  `results/raw/stage3-test/b01/`.
- I then ran `scripts/report_stage3.py --id t01`. The report reads the saved outputs
  and does not rerun the markets. It checked all 15 outputs and matched all 40 model
  grid hashes. `checks.json` records that the report is official, that the markets
  are the test markets, and that there are no warnings or notes. It wrote 26 files
  in `results/reports/stage3/b01/t01/` and 8 files in `figures/stage3/b01/t01/`.
- Across the 10 paired training seeds, the mean difference in exact J_1 (D minus A)
  was -0.0143802, with sample SD 0.0789803. The 95% paired t interval is
  [-0.0708753, 0.042115], with t = 2.262 and df 9. The interval includes zero, so
  the primary result is inconclusive. The interval is compatible with effects from
  -0.0708753 to 0.042115. This is not evidence that the arms are equal. The
  leave-one-out range of the mean is [-0.0369325, -0.00785093]. On 7 of the 10 seed
  pairs, D was below A.
- The other contrasts are descriptive and are not the primary result. Among the
  four arms, Arm C had the highest mean exact J_1, 4.971. The descriptive interval
  for C minus A is [0.03236, 0.09562].
- t01 was not rerun, and no training seed was dropped.
- The report files and the figure files are not committed yet. I have yet to decide
  which files from `results/raw/stage3/` to track.
- Next: commit the report files, the figure files and this notebook entry.

## 2026-12-16 Follow-up plan and swap check rules

### Follow-up direction after t01
- The official t01 result stays. D minus A on exact J_1 is inconclusive, and t01 is
  not rerun.
- The new method E is C plus one learnable shared scalar. The scalar starts at 0 and
  can be positive or negative. Its weight is 0 for k = 0 to 79 and
  w(k) = (k - 79) / 20 for k = 80 to 99. It is added equally to both Gaussian means
  after the mirror projection and before sampling and clipping. It is included in
  the PPO probability, with no Jacobian term.
- Deterministic evaluation uses the adjusted mean and clips once. The exact
  evaluator reads the executed quotes and must not add the adjustment a second time.
- For each training seed, E and C' share the initial actor, critic and log_std. The
  scalar is initialised as a constant 0 and consumes no random numbers.
- k is the integer decision step. If k is recovered from the time t, k is 100t
  rounded to the nearest integer.
- A later batch retrains A', C' and E on fresh paired seeds. The only primary
  comparison is full-horizon exact J_1 of E minus C'. C' minus A' is a pre-declared
  secondary replication.
- Plan.md line 88 named the last 20 steps only as a window for the regret
  diagnostic. Using that window for E is a new decision, made after t01.
- The seeds, the budget and the decision rule of the new batch are registered
  later, before training.

### Descriptive quote swap check: rules
- Before any new training, I check the saved t01 quote tables with a descriptive
  quote swap. The check does not train a model and does not rerun t01. Its result
  does not decide whether E is trained, and it does not change the time window,
  which is fixed as the last 20 steps, k = 80 to 99.
- I record these rules and commit them before any swap is computed.

- Data: the executed quote tables in
  `results/raw/stage3-test/b01/t01/policy_tables.csv.gz`, for the 10 paired
  training seeds 6000, 7000, ..., 15000. C and D are paired from the same training
  seed. The tables are aligned by policy_id, k and q, with columns bid and ask. The
  PPO depths are stored as float32 and are read and computed in float64. The DP
  gamma 1 table stays float64. The combined quotes are not cast back to float32.
  For swaps 5 and 6, I use the saved DP table as it is, including the side recorded
  as h at q = -100 and q = 100. That side is not set to zero or dropped.
- Definitions: half-spread m = (bid + ask) / 2 and centre c = (ask - bid) / 2, so
  bid = m - c and ask = m + c. h = 4.605170249938965. All inventories stored in the
  table are used. The core inventories |q| <= 3 are only for a separate summary.

- Six combinations, for each of the 10 paired seeds:
  1. Keep C's centre and use D's half-spread, for all steps. Compare with C.
  2. Keep C's centre and use D's half-spread, only on the last 20 steps k = 80 to
     99. The first 80 steps stay as C. Compare with C.
  3. Keep D's centre and use C's half-spread, for all steps. Compare with D.
  4. Keep D's centre and use C's half-spread, only on the last 20 steps. The first
     80 steps stay as D. Compare with D.
  5. Keep C's centre and use the DP gamma 1 half-spread, for all steps. Compare
     with C. This is a diagnostic that uses optimal-policy information. It is not
     an improvement achieved by PPO.
  6. Keep C's centre and use the DP gamma 1 half-spread, only on the last 20 steps.
     The first 80 steps stay as C. Compare with C. Same label as 5.
- I report only the six comparisons above. For each seed, I subtract the original
  policy's exact J_1 from the hybrid policy's exact J_1. The original policy is C
  for swaps 1, 2, 5 and 6, and D for swaps 3 and 4.

- Projection: keep the chosen centre and limit only the swapped half-spread m to
  the interval [|c|, h - |c|]. Bid and ask are not clipped separately, because that
  can change the centre. The projection counts as changed only if the raw swapped m
  lies strictly outside the interval. A value equal to an endpoint does not count.
- The share of changed projections is weighted by the combined policy's own
  probability of being in q before the action at step k, over all states in the
  replaced window. This includes cells whose value happens not to change. The share
  over all inventories is the main summary. The core share, with both the numerator
  and the denominator restricted to |q| <= 3, goes in the separate core summary.
- Implementation note, not a research rule: if a quote rebuilt from the projected m
  falls outside [0, h] by at most 1e-12 because of float rounding, it is set to the
  bound. This is not used to decide whether a projection happened. A larger
  violation is an error.

- Start and value: each table is evaluated from the t01 uniform start, the nine
  integers q = -4 to +4 with equal probability. I reuse the t01 conventions for the
  undiscounted exact evaluation (`exact_j` in `scripts/eval_test.py` and
  `total_by_start` in `scripts/dp_reference.py`), including the start-inventory
  constant term. Empirical start frequencies are not used. For each combined table,
  the transitions, the visit distribution and exact J_1 are recomputed. The ten
  quote tables are not averaged before the value is computed. The value is computed
  for each seed, then summarised.

- Anchor check, before any swap: with the same table reader and evaluation path, I
  recompute exact J_1 of the 20 unchanged C and D tables. Each must match the same
  policy_id in the t01 `exact.csv` with an absolute difference of at most 1e-9. If
  any one fails, I fix the reader or the evaluation first and do not interpret the
  swap differences. This check does not rerun t01 or change its values.

- What to report for each of the six combinations:
  - exact J_1 for each seed, and the paired difference from the reference policy
  - the mean and the sample SD of those values and paired differences
  - Bellman regret in the first 80 steps and in the last 20 steps
  - the share of visits where the projection changed the swapped half-spread
- No significance test is used.
- Regret is the Bellman regret of t01, V* - Q* against DP gamma 1,
  accumulated under each policy's own visit probabilities before the action. It
  does not take an absolute value in each cell and is not averaged by the number of
  steps. The first-80 and last-20 parts add up to J_1(DP) - J_1(policy). I report
  it for both the combined policy and its reference policy.
- For the swaps on the last 20 steps only, the first-80 part equals that of the
  reference policy, and the swap gain equals the reference policy's late regret
  minus the combined policy's late regret. I use this as an implementation check.
- Signed half-spread bias of C: e_m(k, q) = m_C(k, q) - m_DP(k, q). It is computed
  for each seed, then averaged over the 10 seeds at each core cell (k, q). I also
  report the sample SD across the 10 seeds. A positive value means C quotes wider
  than DP. The sign is kept.

- Notes:
  - A swap changes executed quotes. E would change the Gaussian mean before
    clipping. A swap result does not convert into an E minus C' result.
  - C with the DP half-spread is a diagnostic, not a ceiling.
  - Seeds 16000 to 20000 are not used.
  - New results are not pooled with the original 10 pairs.

- Outputs go into a new folder, `results/analysis/stage3/swap_t01/`, separate from
  `results/raw/stage3-test/` and from the official t01 report.
- Next: commit this notebook entry, then run the anchor check and the swap check.
