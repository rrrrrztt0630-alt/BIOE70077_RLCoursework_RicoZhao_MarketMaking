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
- Both checks passed. The closed-form agent earns clearly more than random quotes, so the market works.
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
