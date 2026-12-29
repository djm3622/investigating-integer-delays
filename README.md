# Investigating integer delays

Code for the letter on learning an integer delay by gradient descent: which spectral losses give the delay a
usable slope, and which do not. Each fit has one target and one random start.

Project page, with sounds and gradient descent in the browser: https://notdavidmill.dev/investigating-integer-delays/

The systems are

- a Karplus--Strong string with integer loop delay `L` and pluck position `p`, loop gain `K` and all-pass
  coefficient `a`, plucked by a two-tap comb or a triangle;
- delay effects with a known input: a single reflection, an echo, a Schroeder comb, a damped comb, and the pitch
  predictor of speech coding.

The code was extracted from [DiffClarinet](https://github.com/djm3622/DiffClarinet), which keeps the full experiment
history. Earlier commits of this repository also hold descent with restarts on mixtures of up to seven strings, which
the letter does not report.

## Layout

- `model/`: `strings.py` (`BatchedString`) and `effects.py` (`DelayEffect`), batches of signals with continuous delays.
- `fitting/losses.py`: the sixteen losses, `StandardLoss`. Four families (a single spectrum `one`, the default
  multi-resolution loss of auraloss `mr`, the DDSP loss `ddsp`, the smooth loss `smooth`), each as published (`std`),
  with linear magnitudes (`lin`), with linear magnitudes and the low-frequency tilt (`tilt`), and with the tilt on
  the log magnitudes alone (`logtilt`), the tilt without removing the log. The log of `one-std` takes an offset,
  `log(offset + magnitude)`, `1e-7` by default. `mr-conv` and `mr-log` are the two terms of `mr-std` on their own.
- `fitting/descent.py`: the descent, `fit_strings` and `fit_effect`.
- `data/`: `standard_loss_strings.json`, the 32 test strings per excitation and delay range, and `excitations.py`,
  the inputs of the effects. `tuning_strings` makes the separate strings used to choose the multiples of the base
  learning rates (`rate_scale`) and the cutoff of the tilt.
- `configs/standard_losses.yaml`: delay ranges, learning rates, steps and seeds of the fits, for the reduced and the extended
  ranges.
- `scripts/`: `run_standard_losses.py` runs the fits, `score_standard_losses.py` prints the table, `figures/` draws
  the figures. `runs.py` holds the names of the run folders and reads them.
- `matlab/`: a separate generator of plucked strings as WAV files. The Python code synthesizes its own targets and
  does not need it.

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing the letter

```bash
python -m scripts.letter.fits --workers 4           # every fit behind the letter; --list prints the commands
python -m scripts.letter.numbers                    # every rate, gap and interval of the text
python -m scripts.letter.theory                     # every number that needs no fits
python -m scripts.figures.slope_shares              # slope directions, Fig. 1(d)
python -m scripts.letter.figures                    # Figs. 1 to 3 and the rows of Table I, in output/figures/
```

The fits take several hundred CPU hours, about 20 to 50 minutes for one string batch and more with `--longer 3`,
so they are best spread over many workers. `--groups strings`, `effects` or `tuning` runs a part of them, with the same
names for `--parts` of `scripts.letter.numbers`. The figures use LaTeX with the newtx fonts if `latex` is installed.
The letter calls the comb pluck of the code the flat pluck.

## Running the fits

```bash
python -m scripts.run_standard_losses --workers 4                                            # all clean fits
python -m scripts.run_standard_losses --models comb triangle --ranges extended --workers 4    # strings of the letter
python -m scripts.run_standard_losses --models comb triangle --snr-db 40 --workers 4         # noisy targets
python -m scripts.run_standard_losses --models reflection echo schroeder damped \
    --losses mr-lin --inputs scrambled_sweep flat_sweep --ranges reduced                     # what the sweep needs
python -m scripts.run_standard_losses --models reflection echo schroeder damped pitch_predictor \
    --losses mr-std mr-logtilt mr-lin mr-tilt smooth-std smooth-lin --inputs impulse noise \
    --ranges extended --integer-slope --workers 4                                            # integer delays only
python -m scripts.run_standard_losses --models comb triangle --losses ddsp-tilt \
    --centred --sizes 1024 2048 --ranges reduced                                             # windows of the DDSP loss
for offset in 0.001 0.01 0.1 1 10 100; do                                                    # offset inside the log
    python -m scripts.run_standard_losses --models comb triangle --losses one-std --offset $offset --workers 4
done
```

Each batch of fits writes one JSON to `output/standard_losses/<run>/<system>/<loss>_<batch>.json`; finished ones are
skipped, so a run can be resumed. `<run>` is the delay range and the noise, such as `reduced_clean`,
`extended_snr40` or `reduced_clean_offset1`; `<system>` is the string, or the effect and its input, such as
`echo_impulse`. A file holds the starts, the found parameters, the true delays, which fits are exact,
the loss at the end and at the truth, and `trace`: the loss and the delays every ten steps and at the last.
Finished files are kept even if the configuration changes, so use a new `--output` folder for new settings.

With `--integer-slope`, each effect runs at the integer nearest to its learned delay, and the slope in the delay is half
the difference of the losses one sample above and one below. A fractional ideal delay rings over the whole signal and
disturbs the ordinary slope; this setup leaves the ringing out. The runs go to `extended_clean_integer_slope`.
The strings take the option too, with the loop delay at integers and two starts.

`--rate` multiplies the base learning rates in place of the configured multiple, `--longer` multiplies the steps,
`--period` sets the cutoff of the tilt, and `--tuning` fits separate targets instead of the test targets. Each one adds
its value to the name of the run folder.

On the extended range, each form of the multi-resolution loss runs on the strings at its best learning rate, chosen on
separate strings (`rate_scale` in the configuration). Runs saved before this setting was added used one rate for all.

The descent is sensitive to rounding, on the effects and with a log loss, so single fits can end elsewhere on another
machine or PyTorch version; compare the rates.

## Tables and figures

| Result | Command | Reads |
|---|---|---|
| Rates of exact recovery with 95% intervals, by loss and system | `python -m scripts.score_standard_losses` | `reduced_clean`, `extended_clean`; others with `--runs` |
| Loss and share of correct delays against the step | `python -m scripts.figures.loss_curves` | `reduced_clean`; another with `--runs output/standard_losses/<run>` |
| Offset inside the log: recovery and slope direction | `python -m scripts.figures.log_offset` | the `one-std` and `one-lin` string runs and the `_offset` runs |
| Log loss around the true `L` and `p` against the closed forms, and the width of the notch | `python -m scripts.figures.notch` | nothing, computed in place |
| How often each loss's slope points to the true `L` and `p`, including whitened magnitudes | `python -m scripts.figures.slope_direction` | nothing, computed in place |
| The slope test on `L` for the extended range, single-spectrum and multi-resolution loss in all four forms, and for the triangle whitened, at equal energy and with an excitation of fixed length | `python -m scripts.figures.slope_shares` | nothing, computed in place |
| The slope test on the reduced range, and the closed form, for an echo, a Schroeder comb and a damped comb | `python -m scripts.figures.effect_delays` | nothing, computed in place |

Figures go to `output/figures/` as PDF. `log_offset`, `slope_direction`, `slope_shares` and `effect_delays` also write the plotted
numbers as a CSV beside the PDF. To use fits saved elsewhere, pass the
folder that holds the runs to the scorer (`--output`) and to `log_offset` (`--runs`), and the folder of one run to
`loss_curves` (`--runs`).

## Acknowledgement

Claude (Anthropic) was used to help write the experiment code.
