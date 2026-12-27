"""Compare standard spectral losses on single strings and delay effects: one JSON per batch, finished ones skipped."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import cos, log, pi
from pathlib import Path
import time

import torch
import yaml

from data import ROOT, load_strings
from data.excitations import make_excitation
from fitting.standard_losses import STANDARD_LOSSES, StandardLoss
from model import DTYPE
from model.effects import DelayEffect
from model.strings import BatchedString

STRINGS = ("comb", "triangle")
TRACE_EVERY = 10     # steps between recorded losses and delays
K_MAX, A_MAX = 0.9995, 0.99
STRINGS_PER_CHUNK = 8
EFFECTS_PER_CHUNK = 4


def loss_dtype(name: str, double: tuple[str, ...]) -> torch.dtype:
    """Double precision for the named losses, single for the rest."""
    return DTYPE if name in double else torch.float32


def cosine(rate: list[float], step: int, last: int) -> float:
    return rate[1] + 0.5 * (rate[0] - rate[1]) * (1 + cos(pi * step / last))


def add_noise(x: torch.Tensor, snr_db: float | None, seed: int) -> torch.Tensor:
    if snr_db is None:
        return x
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=x.dtype)
    ratio = x.square().mean(1, keepdim=True) / noise.square().mean(1, keepdim=True)
    return x + noise * ratio.sqrt() * 10 ** (-snr_db / 20)


def logit(x: float) -> float:
    return log(x / (1 - x))


def descend(evaluate, delays: list[torch.Tensor], gains: list[torch.Tensor], settings: dict, last: int, project):
    """Adam from the given starts. evaluate() backpropagates and returns one loss per fit; project() bounds the delays."""
    optimizer = torch.optim.Adam([{"params": delays}, {"params": gains}])
    trace = {"step": [], "loss": [], "delays": []}
    for step in range(settings["steps"]):
        for group, rate in zip(optimizer.param_groups, (settings["delay_rate"], settings["gain_rate"])):
            group["lr"] = cosine(rate, step, last)
        optimizer.zero_grad()
        losses = evaluate()
        if step % TRACE_EVERY == 0 or step == settings["steps"] - 1:
            trace["step"].append(step)
            trace["loss"].append(losses.tolist())
            trace["delays"].append([d.detach().tolist() for d in delays])
        for parameter in (*delays, *gains):
            parameter.grad.nan_to_num_(0, 0, 0)
        optimizer.step()
        with torch.no_grad():
            project()
    return trace


def fit_strings(job: dict, config: dict) -> dict:
    """Every string of one excitation from `starts` random starts; L, p, K and a are learned."""
    config, kind = config["strings"], job["model"]
    settings, starts = config["ranges"][job["range"]], config["starts"]
    truth = torch.tensor(load_strings(job["range"], kind), dtype=DTYPE).T
    (low, high), p_max = settings["L"], settings["p_max"]
    synthesize = BatchedString(kind, config["n_samples"], high)
    target = add_noise(synthesize(*truth), job["snr_db"], config["noise_seed"])
    generator = torch.Generator().manual_seed(config["start_seed"] + job["batch"])
    count = truth.shape[1] * starts
    L_start = low + (high - low) * torch.rand(count, generator=generator, dtype=DTYPE)
    p_start = 3 + ((L_start - 3).clamp(max=p_max) - 3) * torch.rand(count, generator=generator, dtype=DTYPE)
    K_low, K_high = config["gain_range"]
    unit = (config["initial_K"] - K_low) / (K_high - K_low)
    dtype = loss_dtype(job["loss"], ("one-std", "one-lin", "one-tilt", "ddsp-std"))
    parts = []
    for first in range(0, truth.shape[1], STRINGS_PER_CHUNK):
        chunk = slice(first * starts, (first + STRINGS_PER_CHUNK) * starts)
        L, p = L_start[chunk].clone().requires_grad_(), p_start[chunk].clone().requires_grad_()
        K_raw = torch.full_like(L, logit(unit), requires_grad=True)
        a_raw = torch.full_like(L, logit(config["initial_a"]), requires_grad=True)
        loss = StandardLoss(job["loss"], target[first:first + STRINGS_PER_CHUNK].to(dtype), starts, **job["options"])

        def gains() -> tuple[torch.Tensor, torch.Tensor]:
            return K_low + (K_high - K_low) * torch.sigmoid(K_raw), torch.sigmoid(a_raw)

        def evaluate() -> torch.Tensor:
            losses = loss(synthesize(L, p, *gains()).to(dtype)).to(DTYPE)
            losses.sum().backward()
            return losses.detach()

        def project() -> None:
            L.clamp_(low, high)
            p.copy_(torch.minimum(p.clamp(min=3), L.round() - 3).clamp(max=p_max))
            K_raw.clamp_(max=logit((K_MAX - K_low) / (K_high - K_low)))    # the raw values, so no gradient is lost
            a_raw.clamp_(max=logit(A_MAX))

        trace = descend(evaluate, [L, p], [K_raw, a_raw], settings, settings["steps"] - 1, project)
        with torch.no_grad():
            K, a = gains()
            final = loss(synthesize(L.round(), p.round(), K, a).to(dtype))
            at_truth = loss(synthesize(*truth[:, first:first + STRINGS_PER_CHUNK].repeat_interleave(starts, 1)).to(dtype))
        parts.append({"L": L.tolist(), "p": p.tolist(), "K": K.tolist(), "a": a.tolist(),
                      "final_loss": final.tolist(), "loss_at_truth": at_truth.tolist(), "trace": trace})
    found = {k: [v for part in parts for v in part[k]] for k in parts[0] if k != "trace"}
    L, p = torch.tensor(found["L"]).round(), torch.tensor(found["p"]).round()
    L_true, p_true = truth[:2].repeat_interleave(starts, 1)
    same_p = p == p_true
    if kind == "triangle":              # p and L - p give the same spectrum
        same_p |= p == L_true - p_true
    joined = {"step": parts[0]["trace"]["step"],
              "loss": [sum(rows, []) for rows in zip(*(part["trace"]["loss"] for part in parts))],
              "delays": [[sum(d, []) for d in zip(*rows)] for rows in zip(*(part["trace"]["delays"] for part in parts))]}
    return {"starts": starts, "exact": ((L == L_true) & same_p).tolist(), "delay_exact": (L == L_true).tolist(), **found,
            "true_delay": L_true.tolist(), "true_p": p_true.tolist(),
            "start": [L_start.tolist(), p_start.tolist()], "trace": joined}


def fit_effect(job: dict, config: dict) -> dict:
    """One batch of targets, each from one random start; the delay, the gain and the damping are learned."""
    config = config["effects"]
    settings, gain_range = config["ranges"][job["range"]][job["model"]], config["models"][job["model"]]
    (low, high), count = settings["D"], config["batch"]
    signal = torch.from_numpy(make_excitation(job["input"]))
    effect = DelayEffect(job["model"], signal, config["n_samples"])
    generator = torch.Generator().manual_seed(job["batch"])     # same targets and starts for every loss and input

    def uniform() -> torch.Tensor:
        return torch.rand(count, generator=generator, dtype=DTYPE)

    D_true = torch.randint(low, high + 1, (count,), generator=generator).to(DTYPE)
    g_true = gain_range[0] + (gain_range[1] - gain_range[0]) * uniform()
    d_true = 0.1 + 0.4 * uniform() if effect.damped else torch.zeros(count, dtype=DTYPE)
    start = low + (high - low) * uniform()
    target = add_noise(effect(D_true, g_true, d_true), job["snr_db"], 100 + job["batch"])
    dtype = loss_dtype(job["loss"], ("one-std", "mr-std", "ddsp-std"))
    D = start.clone().requires_grad_()
    g_raw = torch.zeros(count, dtype=DTYPE, requires_grad=True)
    d_raw = torch.full((count,), -1.0, dtype=DTYPE, requires_grad=True)
    chunks = [slice(i, i + EFFECTS_PER_CHUNK) for i in range(0, count, EFFECTS_PER_CHUNK)]
    losses = [StandardLoss(job["loss"], target[chunk].to(dtype), **job["options"]) for chunk in chunks]

    def output(chunk: slice) -> torch.Tensor:
        return effect(D[chunk], 0.99 * torch.sigmoid(g_raw[chunk]), 0.9 * torch.sigmoid(d_raw[chunk]))

    def evaluate() -> torch.Tensor:
        values = []
        for chunk, loss in zip(chunks, losses):
            value = loss(output(chunk).to(dtype))
            value.sum().backward()
            values.append(value.detach().to(DTYPE))
        return torch.cat(values)

    gains = [g_raw, d_raw] if effect.damped else [g_raw]
    trace = descend(evaluate, [D], gains, settings, settings["steps"], lambda: D.clamp_(low, high))
    with torch.no_grad():
        final = torch.cat([loss(output(c).to(dtype)) for c, loss in zip(chunks, losses)])
        at_truth = torch.cat([loss(effect(D_true[c], g_true[c], d_true[c]).to(dtype)) for c, loss in zip(chunks, losses)])
    exact = D.detach().round() == D_true
    return {"starts": 1, "exact": exact.tolist(), "delay_exact": exact.tolist(), "D": D.tolist(),
            "gain": (0.99 * torch.sigmoid(g_raw)).tolist(), "final_loss": final.tolist(),
            "loss_at_truth": at_truth.tolist(), "true_delay": D_true.tolist(), "true_gain": g_true.tolist(),
            "start": [start.tolist()], "trace": trace}


def make_jobs(config: dict, args: argparse.Namespace) -> list[dict]:
    jobs, snr_db = [], args.snr_db
    options = {"centred": args.centred, "sizes": args.sizes}
    noise = "clean" if snr_db is None else f"snr{snr_db:g}"
    if (args.centred or args.sizes) and any(not loss.startswith("ddsp") for loss in args.losses):
        raise SystemExit("--centred and --sizes check the DDSP windows only: add --losses ddsp-tilt")
    if args.offset is not None:
        if any(loss != "one-std" for loss in args.losses):
            raise SystemExit("--offset changes the log of the single spectrum only: add --losses one-std")
        options["offset"] = args.offset
        noise += f"_offset{args.offset:g}"
    if args.centred:
        noise += "_centred"
    if args.sizes:
        noise += "_sizes" + "-".join(str(size) for size in sorted(set(args.sizes)))
    for range_name in args.ranges:
        for model in args.models:
            effects = config["effects"]
            inputs = [None] if model in STRINGS else args.inputs or effects["inputs"]
            for loss in args.losses:
                batches = 1 if model in STRINGS else effects["batches"][loss.split("-")[0]]
                for name in inputs:
                    for batch in range(batches):
                        label = model if name is None else f"{model}_{name}"
                        jobs.append({"model": model, "input": name, "loss": loss, "range": range_name, "batch": batch,
                                     "snr_db": snr_db, "options": options,
                                     "run_id": f"{range_name}_{noise}/{label}/{loss}_{batch}"})
    return jobs


def run_job(job: dict, config: dict, root: Path) -> str:
    torch.set_num_threads(1)
    path = root / f"{job['run_id']}.json"
    if not path.exists():
        begin = time.perf_counter()
        result = (fit_strings if job["model"] in STRINGS else fit_effect)(job, config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**job, "seconds": time.perf_counter() - begin, **result}) + "\n")
    exact = json.loads(path.read_text())["exact"]
    return f"{job['run_id']} {sum(exact)}/{len(exact)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/standard_losses.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "output/standard_losses")
    parser.add_argument("--models", nargs="+", choices=STRINGS + DelayEffect.NAMES, default=STRINGS + DelayEffect.NAMES)
    parser.add_argument("--losses", nargs="+", choices=STANDARD_LOSSES, default=STANDARD_LOSSES)
    parser.add_argument("--ranges", nargs="+", choices=("reduced", "extended"), default=("reduced", "extended"))
    parser.add_argument("--inputs", nargs="+", help="Inputs of the effects, from data/excitations.py")
    parser.add_argument("--snr-db", type=float, help="White noise in the target; clean if left out")
    parser.add_argument("--centred", action="store_true", help="Centre the frames of the DDSP loss")
    parser.add_argument("--sizes", type=int, nargs="+", help="Keep only these FFT sizes")
    parser.add_argument("--offset", type=float, help="Offset inside the log of one-std, 1e-7 if left out")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    jobs = make_jobs(config, args)
    print(f"{len(jobs)} batches", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(run_job, job, config, args.output.resolve()) for job in jobs]):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
