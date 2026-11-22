# Old K-Means and Linear Probe Analysis (3000 Steps)

These notebooks are the first version of the K-Means and linear probe analysis. They used other hidden states than constrained Ward:

- **Evenly spaced tasks:** 20 tasks, each played once for 3000 steps without a reset. The hidden states were averaged over all steps, including the first steps of the run and the steps after the training horizon (1024 steps, 2000 in HalfCheetah).
- **Random tasks:** the same 400 random tasks as now, but also played for 3000 steps.
- **Prediction strength:** 20 more rollouts of the evenly spaced tasks with other seeds.

They were replaced by the notebooks in `trial_data/`, `kmeans/` and `linear_probe/`. All three analysis methods now use the trials of constrained Ward: 40 evenly spaced tasks with 9 trials each, as long as an update in training, with the hidden states from step 100 on.

The notebooks are kept with their outputs for reference, and their results are in `checkpoints/legacy_3000_steps/`. They are not meant to be run again: their import paths assume the old folder structure, and some of them would overwrite the checkpoints of the new notebooks.
