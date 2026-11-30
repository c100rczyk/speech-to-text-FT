#!/usr/bin/env python3
"""
Collects the records of the training runs into one page: a table of the runs, the models and methods side by
side, what a result costs, and charts of how the runs trained.

    python summarize_runs.py                                  # results/records/ -> results/index.html
    python summarize_runs.py --records <directory> --out <file.html>

The table is also printed to the terminal. The script only reads the records, so it can be run while a run
trains, and it needs neither the weights nor a GPU: PyYAML only.

Where the numbers come from. train.py writes one record per run,
results/records/<data>/<model>__<experiment>.json (run_record.py lists its fields). For the page a record becomes:
    before training    the evaluation at step 0: the model as it was downloaded
    best               the evaluation with the lowest WER after that. With load_best_model_at_end and
                       metric_for_best_model: wer (base.yaml) it is the checkpoint train.py saves to final/.
    training loss      the loss of one batch, see below
    training time      wall time of training without the evaluations after each epoch
    settings           every setting, and the file that changed it: the experiment file or the model file

results/notes.yaml (optional, written by hand) holds what you concluded from a run, one text per run:
`<data>/<model>__<experiment>: text`. The page shows the text with the run. A mistake in the file stops the
script and says where it is.

To keep in mind when reading the page:
    - The lowest WER of a run is found on the validation split and measured on that same split, so it is
      a little too good, and the split is synthetic. Compare the final models on the test sets:
      evaluation/evaluate.py --model <run>/final for every run, then evaluation/compare.py.
    - With gradient_accumulation_steps the trainer logs the training loss summed over the batches of one
      update. It is divided back here, so in every run the training loss is the loss of one batch.
    - WER is comparable only between runs that were validated on the same files. The page says so when the
      runs it shows were not.
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import yaml

import run_record

PIPELINE_DIR = Path(__file__).resolve().parent
TEMPLATE = PIPELINE_DIR / "runs_template.html"      # the page without numbers
NOTES = "notes.yaml"                                # conclusions written by hand, next to the folder of records
PAGE = "index.html"


def number(value, digits=4):
    """A number for the page: rounded, and None for a missing or non-finite value (JSON has no NaN)."""
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def percent(fraction):
    """0.2664 -> 26.64. The records hold error rates as fractions, the page shows percent."""
    return number(fraction * 100, 3) if fraction is not None else None


def flatten(settings, prefix=""):
    """{"lora": {"r": 8}} -> {"lora.r": 8}: one entry per setting, also for the settings of a section."""
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def shown(value):
    """A setting as text. The page compares the settings of runs as text, so one value has one spelling:
    3 and 3.0 are both "3", and a list of names is sorted (target_modules means the same in any order)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        items = sorted(value) if all(isinstance(item, str) for item in value) else value
        return ", ".join(shown(item) for item in items)
    return "none" if value is None else str(value)


def load_records(records_dir):
    """Every record in the directory, one folder per name of the training data. A file that cannot be read,
    or that a newer train.py wrote in a format this script does not know, is named and left out."""
    records = []
    for path in sorted(records_dir.glob("*/*.json")):
        record = run_record.read_record(path)
        if not isinstance(record, dict):
            print(f"Left out, not a record that can be read: {path}")
        elif record.get("schema", 0) > run_record.SCHEMA:
            print(f"Left out, written in a newer format (schema {record['schema']}): {path}")
        else:
            records.append(record)
    return records


def read_notes(notes_file):
    """notes.yaml -> {"<data>/<model>__<experiment>": text}. The file is written by hand. A mistake in it stops
    the script and says where it is: a page made without the notes would look as if there were none."""
    form = "`<data>/<model>__<experiment>: text`"
    try:
        notes = yaml.safe_load(notes_file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        raise SystemExit(f"{notes_file}{f', line {mark.line + 1}' if mark else ''}: not read as YAML "
                         f"({getattr(error, 'problem', None) or error}). A note is a line of {form}; "
                         'a text with ": " in it has to be in quotes, or on the lines after `|`.')
    if not isinstance(notes, dict):
        raise SystemExit(f"{notes_file}: a note is a line of {form}")
    for name, note in notes.items():
        if isinstance(note, (dict, list)):
            raise SystemExit(f"{notes_file}: the note of {name} is not one text. Put it in quotes, "
                             "or on the lines after `|`.")
    return {str(name): str(note).strip() for name, note in notes.items() if note is not None and str(note).strip()}


def summarize(record, note=None):
    """Everything the page shows about one run."""
    settings = record.get("settings") or {}
    cost = record.get("cost") or {}

    # Training loss of one batch at every logging point, as (epoch, loss, learning rate). The trainer logs the
    # loss summed over the batches of one update, so with gradient accumulation it is divided back.
    batches_per_update = settings.get("gradient_accumulation_steps") or 1
    points = [(epoch, loss / batches_per_update, rate) for _, epoch, loss, rate in record.get("train") or []
              if epoch is not None and loss is not None]

    # One row per evaluation. Its training loss is the mean since the evaluation before: with an evaluation
    # after every epoch that is the mean of the epoch.
    evaluations = []
    previous = 0
    for entry in record.get("evaluations") or []:
        epoch = entry.get("epoch") or 0
        losses = [loss for at, loss, _ in points if previous < at <= epoch]
        evaluations.append({
            "epoch": number(epoch, 2),
            "step": entry["step"],
            "train_loss": number(sum(losses) / len(losses)) if losses else None,
            "eval_loss": number(entry.get("loss")),
            "wer": percent(entry.get("wer")),
            "cer": percent(entry.get("cer")),
        })
        previous = epoch

    # The evaluation at step 0 is the model before training. The best one is the lowest WER after that.
    before = next((evaluation for evaluation in evaluations if evaluation["step"] == 0), None)
    scored = [evaluation for evaluation in evaluations if evaluation["step"] > 0 and evaluation["wer"] is not None]
    best = min(scored, key=lambda evaluation: evaluation["wer"]) if scored else None

    # train_seconds is the wall time of training, with an evaluation after every epoch in it. Evaluating takes
    # as long for every method, so it is taken out: what is left is what training itself cost.
    seconds = cost.get("train_seconds")
    evaluating = sum(entry.get("seconds") or 0 for entry in record.get("evaluations") or [] if entry["step"] > 0)

    of_experiment = record.get("experiment_settings") or {}
    of_model = record.get("model_settings") or {}

    def changed_by(key):
        section = key.split(".")[0]             # lora.r is set by the file that has the `lora` section
        return "experiment" if section in of_experiment else "model" if section in of_model else None

    return {
        "id": f"{record['data']}/{record['name']}",
        "name": record["name"],
        "data": record["data"],
        "model": record["model_config"],
        "model_id": record["model"],
        "experiment": record["experiment"],
        "core": bool(record.get("core")),
        "method": record["method"],
        "description": record.get("description"),
        "note": note,
        "status": record["status"],
        "error": record.get("error"),
        "started": record.get("started"),
        "updated": record.get("updated"),
        "finished": record.get("finished"),
        "settings": [[key, shown(value), changed_by(key)] for key, value in flatten(settings).items()],
        "parameters": record.get("parameters"),
        "training_data": record.get("training_data"),
        "validation_data": record.get("validation_data"),
        "environment": record.get("environment") or {},
        "epochs_done": number(record.get("epoch"), 2),
        "epochs_planned": record.get("epochs_planned") or settings.get("num_train_epochs"),
        "before": before,
        "best": best,
        "evaluations": evaluations,
        "train": [[number(epoch, 3), number(loss)] for epoch, loss, _ in points],
        "rates": [[number(epoch, 3), rate] for epoch, _, rate in points if rate is not None],
        "minutes": number((seconds - evaluating) / 60, 2) if seconds is not None else None,
        "minutes_with_evaluations": number(seconds / 60, 2) if seconds is not None else None,
        "gpu_gib": cost.get("peak_gpu_memory_gib"),
    }


def print_table(runs):
    """The table of the page, in the terminal."""
    def show(value, pattern):
        return pattern.format(value) if value is not None else "-"

    rows = [("run", "method", "epochs", "WER before", "best WER", "at epoch", "CER", "training", "GPU memory", "status")]
    for run in runs:
        before, best = run["before"] or {}, run["best"] or {}
        rows.append((
            run["id"],
            "LoRA" if run["method"] == "lora" else "full",
            f"{show(run['epochs_done'], '{:g}')} of {show(run['epochs_planned'], '{:g}')}",
            show(before.get("wer"), "{:.2f}%"),
            show(best.get("wer"), "{:.2f}%"),
            show(best.get("epoch"), "{:g}"),
            show(best.get("cer"), "{:.2f}%"),
            show(run["minutes"], "{:.1f} min"),
            show(run["gpu_gib"], "{:.1f} GiB"),
            run["status"],
        ))
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=run_record.RECORDS_DIR,
                        help="directory with the records, one folder per name of the training data "
                             "(default: results/records/)")
    parser.add_argument("--out", type=Path, help=f"the page to write (default: {PAGE} next to the directory of records)")
    args = parser.parse_args()
    out = args.out or args.records.parent / PAGE

    records = load_records(args.records)
    if not records:
        raise SystemExit(f"No records in {args.records}: train first (python train.py --model <model>, "
                         "or multiple_experiments.sh).")

    notes_file = args.records.parent / NOTES
    notes = read_notes(notes_file) if notes_file.exists() else {}
    runs = [summarize(record, notes.pop(f"{record['data']}/{record['name']}", None)) for record in records]
    for name in notes:
        print(f"{notes_file.name}: there is no run called {name}")

    # Models from the smallest to the largest. A run that broke off before its model was loaded has no number
    # of weights: it takes the one of another run of the same model.
    weights = {run["model"]: run["parameters"]["total"] for run in runs if run["parameters"]}
    models = sorted({run["model"] for run in runs}, key=lambda model: (weights.get(model, math.inf), model))
    # One data set after another, within it the smallest model first, within a model "base" first and then
    # the experiments by name. The experiment files are numbered, so that is the order they were written in.
    runs.sort(key=lambda run: (run["data"], models.index(run["model"]), run["experiment"] != run_record.BASE, run["experiment"]))
    print_table(runs)

    def as_json(value):
        # "<" is escaped so that no text from a record (a description, an error) can end the <script> element.
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")

    # One run per line: after a new run the page differs from the one in git by one line.
    data_json = ("{" + f'"generated": {as_json(datetime.now().strftime("%Y-%m-%d %H:%M"))},\n'
                 + f'"models": {as_json([{"name": model, "weights": weights.get(model)} for model in models])},\n'
                 + '"runs": [\n' + ",\n".join(as_json(run) for run in runs) + "\n]}")
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data_json, 1), encoding="utf-8")
    print(f"\nPage written to {out}")


if __name__ == "__main__":
    main()
