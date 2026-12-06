"""Weights of the per-stroke correction of the sweep (read by sweep_blocks._actor; all zeros would be version 2's own strokes).

The correction has seven numbers (sweep_blocks.ACT). They were explored on restarts of saved sweep starts in the simulator (unseen
layouts, the deployed sweep code, live perception): a random correction per episode, a critic fitted on the outcomes (a number per
start plus a quadratic in the correction whose coefficients may depend on how big the things look and on how late the sweep starts;
1313 episodes on 182 starts). The only coefficient that stood apart from zero was the speed's: positive for both kinds of layouts
and for early and late starts (0.13-0.29 with standard error 0.08; the other six under two standard errors). A sweep's stroke takes
about 100 control steps and an episode that starts sweeping late has time for two; with the speed correction 1 (metres per step of
the stroke's legs x 1.57, the path's joint step limit 0.06 -> 0.094 rad) a stroke takes about 78. So the policy here gives the speed
correction 1 for every observation and nothing else: a network of one layer with zero weights and a bias (the same format a
state-dependent actor would have)."""

import numpy as np

WEIGHTS = {"mu": np.zeros(52), "sd": np.ones(52), "act_gain": 2.0, "W0": np.zeros((52, 7)), "b0": np.arctanh(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]) / 2.0)}
