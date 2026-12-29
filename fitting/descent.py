"""Gradient descent from random starts on the delays and gains of single strings and delay effects."""

from math import cos, log, pi

import torch

from data import load_strings, tuning_strings
from data.excitations import make_excitation
from fitting.losses import StandardLoss
from model import DTYPE
from model.effects import DelayEffect
from model.strings import BatchedString

TRACE_EVERY = 10     # steps between recorded losses and delays
K_MAX, A_MAX = 0.9995, 0.99
STRINGS_PER_CHUNK = 8
EFFECTS_PER_CHUNK = 4
# losses in double precision, single for the rest
STRINGS_DOUBLE = ("one-std", "one-lin", "one-tilt", "one-logtilt", "mr-logtilt", "ddsp-std", "ddsp-logtilt")
EFFECTS_DOUBLE = ("one-std", "one-logtilt", "mr-std", "mr-logtilt", "ddsp-std", "ddsp-logtilt")


def cosine(rate: list[float], step: int, last: int) -> float:
    return rate[1] + 0.5 * (rate[0] - rate[1]) * (1 + cos(pi * step / last))


def scaled_rates(settings: dict, scales: dict, job: dict) -> dict:
    """The settings with both learning rates scaled and the steps multiplied.

    The scale is job["rate"], or else the one listed for the delay range and the loss, 1 if there is none.
    """
    scale = scales.get(job["range"], {}).get(job["loss"], 1) if job["rate"] is None else job["rate"]
    rates = {key: [scale * rate for rate in settings[key]] for key in ("delay_rate", "gain_rate")}
    return {**settings, **rates, "steps": settings["steps"] * job["longer"]}


def add_noise(x: torch.Tensor, snr_db: float | None, seed: int) -> torch.Tensor:
    if snr_db is None:
        return x
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=x.dtype)
    ratio = x.square().mean(1, keepdim=True) / noise.square().mean(1, keepdim=True)
    return x + noise * ratio.sqrt() * 10 ** (-snr_db / 20)


def logit(x: float) -> float:
    return log(x / (1 - x))


def chunk_losses(job: dict, target: torch.Tensor, double: tuple[str, ...], size: int,
                 repeats: int = 1) -> list[tuple[slice, StandardLoss]]:
    """The fits and the loss of every `size` targets, with `repeats` fits per target."""
    target = target.to(DTYPE if job["loss"] in double else torch.float32)
    return [(slice(first * repeats, (first + size) * repeats),
             StandardLoss(job["loss"], target[first:first + size], repeats, **job["options"]))
            for first in range(0, len(target), size)]


def evaluate(output, losses: list[tuple[slice, StandardLoss]], backward: bool = False,
             integer_delay: torch.Tensor | None = None) -> torch.Tensor:
    """One loss per fit; output(chunk) synthesizes the signals of a slice of the fits.

    With `integer_delay`, output(chunk, shift) synthesizes at the nearest integer delay plus `shift`, and the slope in
    the delay is half the difference of the losses one sample above and one below.
    """
    values = []
    with torch.set_grad_enabled(backward):
        for chunk, loss in losses:
            value = loss(output(chunk))
            if backward:
                value.sum().backward()
                if integer_delay is not None:
                    with torch.no_grad():
                        above, below = loss(output(chunk, 1)), loss(output(chunk, -1))
                    integer_delay[chunk].backward((above - below).to(integer_delay.dtype) / 2)
            values.append(value.detach())
    return torch.cat(values)


def descend(output, losses: list[tuple[slice, StandardLoss]], delays: list[torch.Tensor], gains: list[torch.Tensor],
            settings: dict, last: int, project, integer_delay: torch.Tensor | None = None) -> dict:
    """Adam from the given starts, with the last rate at step `last`; project() bounds the parameters."""
    optimizer = torch.optim.Adam([{"params": delays}, {"params": gains}])
    trace = {"step": [], "loss": [], "delays": []}
    for step in range(settings["steps"]):
        for group, rate in zip(optimizer.param_groups, (settings["delay_rate"], settings["gain_rate"])):
            group["lr"] = cosine(rate, step, last)
        optimizer.zero_grad()
        values = evaluate(output, losses, True, integer_delay)
        if step % TRACE_EVERY == 0 or step == settings["steps"] - 1:
            trace["step"].append(step)
            trace["loss"].append(values.tolist())
            trace["delays"].append([d.tolist() for d in delays])
        for parameter in (*delays, *gains):
            parameter.grad.nan_to_num_(0, 0, 0)
        optimizer.step()
        with torch.no_grad():
            project()
    return trace


def fit_strings(job: dict, config: dict) -> dict:
    """Every string of one excitation from `starts` random starts; L, p, K and a are learned.

    With job["integer_slope"], the strings run at the integer nearest to L, see evaluate(); p stays continuous.
    job["tuning"] takes other strings and starts.
    """
    config, kind = config["strings"], job["model"]
    if job["integer_slope"]:
        config = {**config, **config["integer_slope"]}
    if job["tuning"]:
        config = {**config, **config["tuning"]}
    settings = scaled_rates(config["ranges"][job["range"]], config["rate_scale"][kind], job)
    starts = config["starts"]
    (low, high), p_max, (K_low, K_high) = settings["L"], settings["p_max"], config["gain_range"]
    strings = torch.tensor((tuning_strings if job["tuning"] else load_strings)(job["range"], kind), dtype=DTYPE).T
    truth = strings.repeat_interleave(starts, 1)
    synthesize = BatchedString(kind, config["n_samples"], high)
    target = add_noise(synthesize(*strings), job["snr_db"], config["noise_seed"])
    losses = chunk_losses(job, target, STRINGS_DOUBLE, STRINGS_PER_CHUNK, starts)
    generator = torch.Generator().manual_seed(config["start_seed"] + job["batch"])
    count = truth.shape[1]
    L_start = low + (high - low) * torch.rand(count, generator=generator, dtype=DTYPE)
    p_start = 3 + ((L_start - 3).clamp(max=p_max) - 3) * torch.rand(count, generator=generator, dtype=DTYPE)
    L, p = L_start.clone().requires_grad_(), p_start.clone().requires_grad_()
    K_raw = torch.full_like(L, logit((config["initial_K"] - K_low) / (K_high - K_low)), requires_grad=True)
    a_raw = torch.full_like(L, logit(config["initial_a"]), requires_grad=True)

    def gains(chunk: slice) -> tuple[torch.Tensor, torch.Tensor]:
        return K_low + (K_high - K_low) * torch.sigmoid(K_raw[chunk]), torch.sigmoid(a_raw[chunk])

    def project() -> None:
        L.clamp_(low, high)
        p.copy_(torch.minimum(p.clamp(min=3), L.round() - 3).clamp(max=p_max))
        K_raw.clamp_(max=logit((K_MAX - K_low) / (K_high - K_low)))    # the raw values, so no gradient is lost
        a_raw.clamp_(max=logit(A_MAX))

    def output(chunk: slice, shift: int = 0) -> torch.Tensor:
        delay = L[chunk].detach().round() + shift if job["integer_slope"] else L[chunk]
        return synthesize(delay, p[chunk], *gains(chunk))

    trace = descend(output, losses, [L, p], [K_raw, a_raw], settings, settings["steps"] - 1, project,
                    L if job["integer_slope"] else None)
    K, a = gains(slice(None))
    final = evaluate(lambda chunk: synthesize(L[chunk].round(), p[chunk].round(), *gains(chunk)), losses)
    at_truth = evaluate(lambda chunk: synthesize(*truth[:, chunk]), losses)
    L_true, p_true = truth[:2]
    same_L, same_p = L.round() == L_true, p.round() == p_true
    if kind == "triangle":              # p and L - p give the same spectrum
        same_p |= p.round() == L_true - p_true
    return {"starts": starts, "exact": (same_L & same_p).tolist(), "delay_exact": same_L.tolist(),
            "L": L.tolist(), "p": p.tolist(), "K": K.tolist(), "a": a.tolist(), "final_loss": final.tolist(),
            "loss_at_truth": at_truth.tolist(), "true_delay": L_true.tolist(), "true_p": p_true.tolist(),
            "start": [L_start.tolist(), p_start.tolist()], "trace": trace}


def fit_effect(job: dict, config: dict) -> dict:
    """One batch of targets, each from one random start; the delay, the gain and the damping are learned.

    With job["integer_slope"], the model runs at integer delays only, see evaluate(). job["tuning"] takes other
    targets and starts.
    """
    config = config["effects"]
    if job["tuning"]:
        config = {**config, **config["tuning"]}
    settings, (g_low, g_high) = config["ranges"][job["range"]][job["model"]], config["models"][job["model"]]
    scales = config["integer_slope"]["rate_scale"] if job["integer_slope"] else config["rate_scale"]
    settings = scaled_rates(settings, scales, job)
    (low, high), count = settings["D"], config["batch"]
    effect = DelayEffect(job["model"], torch.from_numpy(make_excitation(job["input"])), config["n_samples"])
    generator = torch.Generator().manual_seed(job["batch"])     # same targets and starts for every loss and input

    def uniform() -> torch.Tensor:
        return torch.rand(count, generator=generator, dtype=DTYPE)

    D_true = torch.randint(low, high + 1, (count,), generator=generator).to(DTYPE)
    g_true = g_low + (g_high - g_low) * uniform()
    d_true = 0.1 + 0.4 * uniform() if effect.damped else torch.zeros(count, dtype=DTYPE)
    start = low + (high - low) * uniform()
    target = add_noise(effect(D_true, g_true, d_true), job["snr_db"], 100 + job["batch"])
    losses = chunk_losses(job, target, EFFECTS_DOUBLE, EFFECTS_PER_CHUNK)
    D = start.clone().requires_grad_()
    g_raw = torch.zeros(count, dtype=DTYPE, requires_grad=True)
    d_raw = torch.full((count,), -1.0, dtype=DTYPE, requires_grad=True)

    def output(chunk: slice, shift: int = 0) -> torch.Tensor:
        delay = D[chunk].detach().round() + shift if job["integer_slope"] else D[chunk]
        return effect(delay, 0.99 * torch.sigmoid(g_raw[chunk]), 0.9 * torch.sigmoid(d_raw[chunk]))

    trace = descend(output, losses, [D], [g_raw, d_raw] if effect.damped else [g_raw], settings, settings["steps"],
                    lambda: D.clamp_(low, high), D if job["integer_slope"] else None)
    at_truth = evaluate(lambda chunk: effect(D_true[chunk], g_true[chunk], d_true[chunk]), losses)
    exact = (D.round() == D_true).tolist()
    return {"starts": 1, "exact": exact, "delay_exact": exact, "D": D.tolist(),
            "gain": (0.99 * torch.sigmoid(g_raw)).tolist(), "final_loss": evaluate(output, losses).tolist(),
            "loss_at_truth": at_truth.tolist(), "true_delay": D_true.tolist(), "true_gain": g_true.tolist(),
            "start": [start.tolist()], "trace": trace}
