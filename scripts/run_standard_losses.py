"""Compare standard spectral losses on single strings and delay effects: one JSON per batch, finished ones skipped."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path
import time

import torch
import yaml

from fitting.descent import fit_effect, fit_strings
from fitting.losses import STANDARD_LOSSES
from model.effects import DelayEffect
from scripts.runs import CONFIG, INPUTS, RUNS, STRINGS, run_name, system_name


def make_jobs(config: dict, args: argparse.Namespace) -> list[dict]:
    options = {"centred": args.centred, "sizes": args.sizes}
    if (args.centred or args.sizes) and any(not loss.startswith("ddsp") for loss in args.losses):
        raise SystemExit("--centred and --sizes check the DDSP windows only: add --losses ddsp-tilt")
    if args.offset is not None:
        if any(loss != "one-std" for loss in args.losses):
            raise SystemExit("--offset changes the log of the single spectrum only: add --losses one-std")
        options["offset"] = args.offset
    batches_of = dict(config["effects"]["batches"])
    if args.integer_slope:
        if any(model in STRINGS for model in args.models):
            raise SystemExit("--integer-slope is for the effects only: add --models with effects")
        batches_of.update(config["effects"]["integer_slope"]["batches"])
    jobs = []
    for range_name, model, loss in product(args.ranges, args.models, args.losses):
        run = run_name(range_name, args.snr_db, args.offset, args.centred, args.sizes, args.integer_slope)
        inputs, batches = args.inputs, batches_of[loss.split("-")[0]]
        if model in STRINGS:
            inputs, batches = [None], 1
        for name, batch in product(inputs, range(batches)):
            jobs.append({"model": model, "input": name, "loss": loss, "range": range_name, "batch": batch,
                         "snr_db": args.snr_db, "options": options, "integer_slope": args.integer_slope,
                         "run_id": f"{run}/{system_name(model, name)}/{loss}_{batch}"})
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
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=RUNS)
    parser.add_argument("--models", nargs="+", choices=STRINGS + DelayEffect.NAMES, default=STRINGS + DelayEffect.NAMES)
    parser.add_argument("--losses", nargs="+", choices=STANDARD_LOSSES, default=STANDARD_LOSSES)
    parser.add_argument("--ranges", nargs="+", choices=("reduced", "extended"), default=("reduced", "extended"))
    parser.add_argument("--inputs", nargs="+", default=INPUTS, help="Inputs of the effects, from data/excitations.py")
    parser.add_argument("--snr-db", type=float, help="White noise in the target; clean if left out")
    parser.add_argument("--centred", action="store_true", help="Centre the frames of the DDSP loss")
    parser.add_argument("--sizes", type=int, nargs="+", help="Keep only these FFT sizes")
    parser.add_argument("--offset", type=float, help="Offset inside the log of one-std, 1e-7 if left out")
    parser.add_argument("--integer-slope", action="store_true",
                        help="Run the effects at integer delays, with the slope between the neighbouring integers")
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
