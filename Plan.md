# Plan

## Source
- Paper: J. Jerome, L. Sánchez-Betancourt, R. Savani and M. Herdegen, "Mbt-gym: Reinforcement learning for model-based limit order book trading," in Proc. 4th ACM International Conference on AI in Finance (ICAIF 2023), Brooklyn, NY, USA, 2023, pp. 619–627. doi: 10.1145/3604237.3626873
- Preprint: J. Jerome, L. Sánchez-Betancourt, R. Savani and M. Herdegen, "Model-based gym environments for limit order book trading," arXiv:2209.07823v1, 2022. I reproduce Figure 3 of this version, because the repository notebook uses the same market.
- Repository: mbt_gym, https://github.com/JJJerome/mbt_gym, commit `1e1aa38ca35c4fa472777e3574f9c907f89bb5b0`
- Method: PPO from Stable-Baselines3. It is an on-policy actor-critic method. I have SB3 1.6.2 in my current environment. I still need to check that PPO can train with this Gym setup and write down how to install the versions I end up using.
- Environment: I will start with the Cartea and Jaimungal market from the authors' PPO notebook. It uses 100 steps per episode, an order arrival rate of 10 on each side, and a starting inventory between −4 and 4. I will save the full settings with the run. The four markets I used to check the CJ value function have different settings, so I will report those results separately.

## Question
- Related papers:
- Limitation or open question:
- Coursework task or hypothesis:

## Experiment
- What I will change or study:
- CJ reproduction so far: I ran the four market settings from the authors' CJ notebook. With seed 410 and the same rollout order, my means match the outputs saved in the authors' `.html` copy of the CJ notebook to floating-point precision. My standard deviations also match once I use the same `ddof` as the authors. I also ran seeds 1 to 12 in single-rollout mode and kept all the results. I will put the authors' values and mine in the same table so I can show how close they are.
- PPO reproduction: I will try to reproduce the result in Figure 3 of the arXiv v1 paper. The figure shows how the trained PPO agent changes its bid and ask depths as its inventory changes. I will compare its quotes with the CJ agent at time 0.5 for inventories from −3 to 3. I will also plot the evaluation reward during training to see whether PPO is learning. If I use fewer steps or fewer parallel trajectories than the authors, I will write down what I changed and check whether I still get the same general quoting pattern.
- ACM version: The ACM paper shows the same comparison in Figure 4, but in a different market (arrival rate 30, σ = 0.001, a = 0.0001, φ = 0.0002). It does not state κ or the maximum inventory. After the main reproduction, I will check the CJ curve in ACM Figure 4 and train PPO in that market. I will say which settings I had to infer.
- Baseline: I will train standard PPO in the authors' PPO market and use it as my main comparison. The Cartea and Jaimungal agent gives me an analytical reference in that market. I can also use random quotes to check whether PPO has learned anything useful. When I compare their rewards, I will evaluate them under the same market settings.
- Fair comparison: Once I know what I want to change, I will write down what stays the same across the experiments. For training comparisons, I will give both PPO conditions the same number of environment steps and the same tuning budget. I will choose how to select the checkpoint before looking at the final test results. I will use separate market seeds for final evaluation and record them alongside the training seeds.
- Seeds: I will budget for five independent training seeds per condition and decide the final number after the pilot. I will choose the seeds before starting the main runs and use the same seed list for the PPO conditions where the comparison allows it. Evaluating one trained policy for 1,000 episodes tells me how it performs across markets. Training it again with a different seed tells me how much the result depends on the training run.
- Metrics: I plan to start with mean reward over 1,000 evaluation episodes for each trained policy. I will then compare the results across training seeds, show the individual runs, and report how much they vary. I will also record PnL and mean absolute inventory so I can see whether a change in reward comes from making more money, holding less inventory, or both. If I change the reward used during training, I will still evaluate both policies using the same scoring rule.
- Main metric for the contribution:
- Figures and tables: A table of the CJ theoretical values, the authors' saved results and my reproduced results. A learning curve for PPO with environment steps on the x-axis, plus a plot of PPO and CJ quote depths against inventory. Once I have the coursework question, I will choose the main figure and table for that comparison.
- Saving the runs: I will save the configuration, seeds, software versions, hardware, runtime and raw results for each run. I will keep failed and inconclusive runs in the log as well. I want to be able to make the final figures and tables again from the saved data.

## Practicalities
- Hardware: my laptop. Intel Core Ultra 9 275HX, 32 GB RAM, CPU only.
- Training time:
- Before the main runs: I will train PPO for a short run first. I want to check that it can update the policy, save and reload it, and finish a separate evaluation. I will time training and evaluation so I can estimate the cost of the whole experiment.
- Pilot result: training PPO for 1,000,000 steps took 46.8 s on my laptop. So one run of 10,000,000 steps should take about 8 minutes, and 5 seeds about 40 minutes.
- If training does not converge: I will first check that PPO sees the right observations, that the bid and ask actions are in the right order and range, and that the reward and episode endings look right. If I still cannot tell what is going wrong, I will try a simpler market to help find the problem and keep that run in the log.
- If compute runs out: I will drop extra market settings or secondary experiments first. If I still need to shorten training, I will use the same reduced budget for the PPO conditions I compare and explain what that limits.
- If results are unclear: Before the main experiment, I will decide how many more runs I can afford and when I would add them. If I add seeds, I will add them to both sides of the main comparison. If the results are still unclear after that, I will say which effect I could not establish and show how much the runs varied.

## Other
