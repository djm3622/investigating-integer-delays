# Investigating integer delays

Code for the letter on learning the integer delays of a recursive comb by
gradient descent: which spectral losses give the delay a slope, and how many
restarts gradient descent needs for one to seven simultaneous plucked strings.

The model is a Karplus--Strong loop with integer loop delay `L` and pluck
position `p`, loop gain `K` and all-pass coefficient `a`, driven by a two-tap
comb or a triangle excitation.

This repository holds only the code needed for the letter. It was extracted from
[DiffClarinet](https://github.com/djm3622/DiffClarinet), where the model, the
losses and the fitting were developed and which keeps the full experiment
history (branch `search-prototypes`).

## Layout

- `model/kps/`: the string models. `base.py` holds the loop (gain, all-pass,
  integer grid), `pluck.py` and `triangle.py` the comb and triangle
  excitations, `fractional_delay.py` the Lagrange relaxation to continuous
  delays.
- `model/effects.py`: feedback-delay effects with their own delay `D`
  (echo, Schroeder comb, damped comb, Schroeder all-pass), and `StringWithEffect`,
  which cascades either string model into one of them.
- `fitting/losses.py`: the spectral losses (`log`, `lin`, `tilt`, and the
  multi-resolution `mr_lin` and `mr_log`).
- `fitting/stages.py`: the stages of a fit: descent on relaxed delays, integer
  polish, and refinement of `K` and `a`.
- `fitting/gradient_descent.py`: gradient descent with restarts,
  `fit_gradient_descent`, which runs the stages and keeps the history of a fit.
- `model/batched.py`: fast batched versions of the strings and of the delay
  effects with a known input (single reflection, echo, Schroeder comb, damped
  comb, pitch predictor), used by the comparison of standard losses.
- `fitting/standard_losses.py`: twelve losses: a single spectrum, the default
  multi-resolution loss of auraloss, the DDSP loss and the smooth loss, each as
  published, with linear magnitudes, and with linear magnitudes and the tilt.
- `matlab/`: the target generator (`make_targets`) and the two string models.
- `data/`: target loaders, and the test cases (files and noise) of the letter.
- `scripts/`: the loss comparison, its scoring, and the figures.
- `configs/loss_comparison.yaml`: every setting of the comparison. `model.half_string: true`
  measures pluck positions from the nearer end of the string (2p <= L + 1), so a position and its
  mirror L - p are not both searched; the letter's runs used `false`.
- `configs/standard_losses.yaml`: every setting of the comparison of standard
  losses, for the reduced and the extended delay ranges.

## Setup

```bash
pip install -r requirements.txt
```

The targets are not part of this repository. Generate them in MATLAB from the
repository root:

```matlab
addpath matlab
make_targets('comb')       % writes data/vary_all_pluck
make_targets('triangle')   % writes data/vary_all_triangle
```

Each set is 10,206 WAV/MAT pairs at 22,025 Hz: `L` = 100:5:200, `a` = 0.1:0.1:0.9,
`K` = 18 values from 0.7 to 0.999, and the pluck at 0.1, 0.3 and 0.5 of `L`.
`matlab/comb_pluck.m` and `matlab/triangle_pluck.m` synthesize one target each.

## Usage

Each fit writes `summary.json` under
`output/loss_comparison/<noise>_<loss>/<excitation>/n<sources>/i<instance>/gd/`;
finished fits are skipped, so a run can be resumed.
The scorer's bootstrap draws from one shared generator, so its intervals depend
on which fits are present: the letter's intervals were drawn from an output
tree that also held the parallel-tempering fits, and scoring a gradient-descent-only
tree gives the same point estimates with slightly different intervals.

```bash
python -m scripts.run_comparison --losses lin --filters triangle --counts 1
python -m scripts.score_comparison
python -m scripts.figures.notch
python -m scripts.figures.slope_direction
python -m scripts.figures.restart_curve
python -m scripts.figures.effect_delays
```

- `notch`: the log loss along integer errors in the loop delay `L` and the pluck position `p`,
  against the closed forms (P(K) for `L`, pi^2/6 (1 - gcd(p, p0)^2 / (p p0)) for the comb's `p`),
  and the width of the `L` notch across windows and signal lengths.
- `slope_direction`: how often each loss's slope points to the true `L` and to the true `p`.
- `restart_curve`: the share of starts with every source right, against the number of strings.
- `log_offset`: the ablation of the offset inside the log (below).
- `effect_delays`: the same tests for the delay of a feedback echo, a Schroeder comb and a damped
  comb (`model/effects.py`): the squared log plateau against Li2(g^2), and the slope by loss.

### Standard losses

One target and one random start per fit, with no restart and no polish. This
comparison synthesizes its own targets, so it does not need MATLAB.

```bash
python -m scripts.run_standard_losses --workers 4
python -m scripts.run_standard_losses --models comb triangle --snr-db 40   # noisy targets
python -m scripts.run_standard_losses --models reflection echo schroeder damped \
    --losses mr-lin --inputs scrambled_sweep flat_sweep --ranges reduced    # what the sweep needs
python -m scripts.score_standard_losses
python -m scripts.figures.loss_curves --runs output/standard_losses/reduced_clean
```

Each batch of fits writes one JSON under
`output/standard_losses/<range>_<noise>/<model>[_<input>]/`, with the loss and
the delays every ten steps. The descent is sensitive to rounding, on the
effects and with a log loss, so single fits can end elsewhere on another machine or
PyTorch version; compare the rates.

The log-offset ablation replaces the log of the single spectrum by `log(offset + magnitude)`, with
everything else unchanged. An offset of 1 gives `log(1 + magnitude)`; a large one approaches the linear loss.
The figure also needs the `one-std` and `one-lin` string runs from above.

```bash
for offset in 0.001 0.01 0.1 1 10 100; do
    python -m scripts.run_standard_losses --models comb triangle --losses one-std --offset $offset --workers 4
done
python -m scripts.figures.log_offset
```

## Acknowledgement

Claude (Anthropic) was used to help write the experiment code.
