#!/usr/bin/env python3
"""
Fine-tunes Whisper on the synthetic conversations in data/training/.

    python train.py --model whisper-tiny                                              # configs/base.yaml as it is
    python train.py --model whisper-tiny --config configs/experiments/core/01_6_epochs.yaml
    python train.py --model whisper-tiny --config <experiment file> --overwrite       # train a finished run again

multiple_experiments.sh runs every experiment on every model.

The settings of a run come from three files laid over each other: configs/base.yaml, the file of the model
(configs/models/<model>.yaml) and the experiment file, which repeats only the settings it changes.
run_record.py describes the files and how a run gets its name, <data>/<model>__<experiment>. Four keys are
read by the scripts:
    data           (base.yaml) a name for what is in data/training/ now
    model          (model file) the Whisper model that is fine-tuned
    description    (experiment file) one sentence on what the run is to show
    lora           optional section. Without it all weights of the model are trained. With it the weights are
                   frozen and only LoRA adapters are trained; its keys are the arguments of peft.LoraConfig
                   (r, lora_alpha, target_modules, lora_dropout, ...).
Every other key is an argument of Seq2SeqTrainingArguments under its own name, so any of them can be set
in a config without a change here.

Reads data/training/train/ and, when it exists, data/training/validation/. With a validation split the model
is evaluated before training and during it (WER, CER), and the checkpoint with the lowest WER wins.

Writes two things, both named after the run:
    results/records/<data>/<model>__<experiment>.json
        The record of the run: its settings, the data, how training went and what it cost. It is small, kept
        in git and current while the run trains. summarize_runs.py makes results/index.html from the records.
    runs/<data>/<model>__<experiment>/        (--output_dir puts it elsewhere; kept out of git)
        settings.yaml        the settings of this run
        checkpoint-<step>/   the state at a save; only the last ones are kept.
                             With LoRA a checkpoint holds the adapters only, not the whole model.
        final/               the model after training, with its feature extractor and tokenizer:
                             the best checkpoint when there is a validation split, otherwise the last one.
                             With LoRA the adapters are merged into the weights, so final/ is a whole model
                             here too.
The record does not need the weights: the folder in runs/ can be deleted when the model is not needed.

A run that is already finished is not trained again (--overwrite does it and replaces the record). When a run
is trained again, after --overwrite or because it broke off, the checkpoints and final/ of the earlier attempt
are removed from its folder in runs/ first. In a folder given with --output_dir nothing is removed: it has to
be without checkpoints.

final/ can be evaluated on the test sets: evaluation/evaluate.py --model <path to final/>.
"""
import argparse
import dataclasses
import re
import shutil
import signal
import sys
import time
from functools import partial
from pathlib import Path

from peft import LoraConfig, get_peft_model

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

import run_record
from training_metrics import IGNORE_INDEX, compute_metrics

PIPELINE_DIR = Path(__file__).resolve().parent

DATA_DIR = PIPELINE_DIR.parent / "data" / "training"        # made by synthetic-data-creation/export_dataset.py


def trainer_settings(settings, has_validation):
    """Settings from the configs -> the arguments Seq2SeqTrainingArguments is given: how long and how fast the
    model learns, when it is evaluated and what is saved. Every key has to be the name of one of its arguments.

    Two things are decided here and not in a config:
        fp16       - half precision (less memory, faster steps) is on when there is a GPU, unless a config sets it
        evaluation - switched off when the data has no validation split
    output_dir is not a setting: it follows from the name of the run, or comes from the command line.
    """
    arguments = {field.name: field for field in dataclasses.fields(Seq2SeqTrainingArguments)}
    del arguments["output_dir"]
    unknown = sorted(set(settings) - set(arguments))
    if unknown:
        sys.exit(f"Config: {', '.join(unknown)}: not a setting that can be given here "
                 "(the arguments of Seq2SeqTrainingArguments, except output_dir)")

    # PyYAML reads 1e-5 as text (a number needs the dot: 1.0e-5). Where a number is expected, text is converted.
    settings = {key: float(value) if arguments[key].type is float and isinstance(value, str) else value
                for key, value in settings.items()}
    settings.setdefault("fp16", torch.cuda.is_available())
    if not has_validation:
        print("No validation split: the model is only trained and the last checkpoints are kept.", flush=True)
        settings |= {"eval_strategy": "no", "load_best_model_at_end": False}
    return settings


def prepare_dataset(sample, feature_extractor, tokenizer):
    """One dataset row -> what the model learns from: the spectrogram of the audio and the token IDs of the text.

    feature_extractor: turns raw audio into a log-mel spectrogram, filled up to 30 s
    tokenizer:         turns the transcription into token IDs, with the special tokens around it
                       (<|startoftranscript|><|pl|><|transcribe|><|notimestamps|> ... <|endoftext|>)
    """
    audio = sample["audio"]
    return {
        "input_features": feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0],
        "labels": tokenizer(sample["text"]).input_ids,
    }


def prepare_batch(samples, decoder_start_id):
    """Join single samples into one batch of tensors for the model.

    samples: list of dataset rows after `prepare_dataset`. Only two fields are read:
        "input_features" - log-mel spectrogram, 80 x 3000
        "labels"         - token IDs of the transcription
    decoder_start_id: ID of <|startoftranscript|>, the token every decoder input begins with.

    Returns a dict that can be passed straight to the model:
        "input_features" - float32 tensor, shape (batch, 80, 3000)
        "labels"         - int64 tensor, shape (batch, longest transcription in the batch)
    """
    # 1. Spectrograms. The feature extractor already filled every recording up to 30 s,
    #    so all spectrograms have the same shape and can be stacked as they are.
    #    (Going through numpy is much faster than building a tensor from nested lists.)
    input_features = torch.stack(
        [torch.from_numpy(np.asarray(sample["input_features"], dtype=np.float32)) for sample in samples]
    )

    # 2. Transcriptions.
    token_ids = [torch.as_tensor(sample["labels"], dtype=torch.long) for sample in samples]

    # The model builds the decoder input on its own: it shifts the labels one position
    # to the right and puts <|startoftranscript|> in front. The tokenizer has already
    # put this token in front too, so it is cut off here. Without that the decoder
    # would get it twice.
    token_ids = [ids[1:] if ids[0] == decoder_start_id else ids for ids in token_ids]

    # Transcriptions differ in length and a tensor has to be a rectangle. Start from
    # a tensor filled with IGNORE_INDEX, as wide as the longest transcription,
    # and write each transcription into the beginning of its row.
    longest = max(len(ids) for ids in token_ids)
    labels = torch.full((len(samples), longest), IGNORE_INDEX, dtype=torch.long)
    for row, ids in enumerate(token_ids):
        labels[row, : len(ids)] = ids

    return {"input_features": input_features, "labels": labels}


def lora_configuration(settings):
    """Settings of the `lora` section of a config -> LoraConfig: which layers get an adapter (target_modules),
    how large an adapter is (r) and how strongly it acts (lora_alpha / r).
    LoraConfig(
            r= 8,
            lora_alpha= 16,
            target_modules= [q_proj, k_proj, v_proj, out_proj, fc1, fc2],
            lora_dropout= 0.1
            )
    """
    unknown = sorted(set(settings) - {field.name for field in dataclasses.fields(LoraConfig)})
    if unknown:
        sys.exit(f"Config, lora: {', '.join(unknown)}: not a setting that can be given here "
                 "(the arguments of peft.LoraConfig)")
    return LoraConfig(**settings)


class RecordWriter(TrainerCallback):
    """Passes what the trainer reports on to the record of the run (run_record.py), so that the record is
    current while the run trains."""

    def __init__(self, record):
        self.record = record

    def on_train_begin(self, args, state, control, **kwargs):
        self.record.set(epochs_planned=args.num_train_epochs, steps_planned=state.max_steps)

    def on_log(self, args, state, control, logs=None, **kwargs):
        # The trainer logs three kinds of things here. Only a logging point of training has "loss":
        # an evaluation comes through on_evaluate, and the summary at the end of training is not needed.
        if logs and "loss" in logs:
            self.record.add_loss(state.global_step, state.epoch, logs["loss"], logs.get("learning_rate"))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # Before training the trainer has no epoch yet (None): that evaluation is recorded at epoch 0.
        self.record.add_evaluation(state.global_step, state.epoch or 0, metrics or {})


def earlier_attempt(output_dir):
    """checkpoint-<step>/ and final/ that an earlier training left in a folder.

    A new training cannot share the folder with them. The trainer keeps "the last checkpoints" by their step
    numbers: next to the checkpoints of an earlier, longer training it deletes the new ones and keeps the old.
    And a final/ from before would stay as the model of a run whose record then says something else.
    """
    if not output_dir.is_dir():
        return []
    return sorted(path for path in output_dir.iterdir()
                  if path.is_dir() and re.fullmatch(r"checkpoint-\d+|final", path.name))


def peak_gpu_memory():
    """The most GPU memory PyTorch held since the script started, in GiB. None without a GPU."""
    return round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None


def fine_tune(run, record, dataset, training_args, lora_config, output_dir):
    """The run itself: prepares the data, loads the model, trains it and saves the result to final/.
    What happens on the way goes to `record`."""
    # Evaluation needs the validation split (data/training/validation/).
    has_validation = "validation" in dataset

    feature_extractor = WhisperFeatureExtractor.from_pretrained(run.model)
    tokenizer = WhisperTokenizer.from_pretrained(run.model, language="polish", task="transcribe")

    # Spectrograms and token IDs for every clip. The columns the data came with (audio, text, voice, ...)
    # are not needed after this step, so only the two new ones stay.
    dataset = dataset.map(
        prepare_dataset,
        fn_kwargs={"feature_extractor": feature_extractor, "tokenizer": tokenizer},
        remove_columns=dataset["train"].column_names,
    )

    # --- Model ---
    model = WhisperForConditionalGeneration.from_pretrained(run.model)
    weights = sum(parameter.numel() for parameter in model.parameters())

    # Used when the model writes transcriptions during evaluation: the language and the task are known,
    # so Whisper does not have to guess the language of every clip.
    model.generation_config.language = "polish"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    # --- LoRA ---
    # The weights of the model are frozen. Every layer named in target_modules gets an adapter (two small
    # matrices), and only the adapters are trained. The printed line says how many parameters that is.
    if lora_config is not None:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # How many weights the model has and how many of them training updates: all of them, or the adapters.
    record.set(parameters={"total": weights,
                           "trained": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)})

    # --- Training ---
    # Trainer: joins the model, the data and the functions defined above, and runs the training loop.
    # It calls the two functions with one argument each, so the rest is bound here with partial.
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if has_validation else None,
        data_collator=partial(prepare_batch, decoder_start_id=model.config.decoder_start_token_id),
        compute_metrics=partial(compute_metrics, tokenizer=tokenizer),
        # Feature extractor and tokenizer are saved next to the weights, so a saved directory
        # can be loaded on its own (evaluation/evaluate.py --model <directory>).
        processing_class=WhisperProcessor(feature_extractor, tokenizer),
        callbacks=[RecordWriter(record)],
    )

    # The model before training, measured on the validation split: the point every run of this model starts
    # from. Without it a result does not say how much of it is fine-tuning and how much the model already could.
    if has_validation:
        trainer.evaluate()

    started = time.monotonic()
    trainer.train()
    record.set(cost={"train_seconds": round(time.monotonic() - started), "peak_gpu_memory_gib": None})

    # The model that is in memory now: the best checkpoint with a validation split, otherwise the last state.
    final_dir = output_dir / "final"
    if lora_config is not None:
        # Every adapter is added into the weights of its layer, so final/ is a whole Whisper model, like after
        # training all weights, and is loaded the same way. The adapters alone stay in checkpoint-<step>/.
        trainer.model = trainer.model.merge_and_unload()
    trainer.save_model(str(final_dir))
    print(f"Model saved to {final_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the model to fine-tune: name of a file in configs/models/, "
                                                       "e.g. whisper-tiny")
    parser.add_argument("--config", help="experiment file: its settings replace those of configs/base.yaml and "
                                         "of the model file (without it: base.yaml as it is)")
    parser.add_argument("--output_dir", help="where the checkpoints and the final model go "
                                             "(default: runs/<data>/<model>__<experiment>/ next to this script)")
    parser.add_argument("--overwrite", action="store_true", help="train a run again that is already finished; "
                                                                 "its record is replaced")
    args = parser.parse_args()

    # --- Which run ---
    # The config files give the settings of the run and its name (run_record.py).
    run = run_record.identify(args.model, args.config)
    if run_record.status_of(run) == "finished" and not args.overwrite:
        print(f"{run.id} is already trained ({run.record_path}). --overwrite trains it again and replaces its record.")
        return
    output_dir = Path(args.output_dir) if args.output_dir else run.weights_dir
    # The folder in runs/ is named after the run: what is in it is an earlier training of this run, and is
    # replaced further down. A folder given by hand can hold anything, so nothing is deleted there.
    if args.output_dir and earlier_attempt(output_dir):
        sys.exit(f"{output_dir} already holds checkpoints or a final model, and a new training cannot share "
                 "the folder with them. Give a folder without them, or delete them first.")

    # --- Settings ---
    settings_text = yaml.safe_dump({"data": run.data, "model": run.model, **run.settings},
                                   sort_keys=False, allow_unicode=True)
    print(f"Run {run.id}; checkpoints and the final model go to {output_dir}", flush=True)
    print(settings_text, flush=True)
    config = dict(run.settings)
    lora = config.pop("lora", None)         # None: the configs have no `lora` section, all weights are trained
    # Everything that is left in config goes to Seq2SeqTrainingArguments.

    # --- Data ---
    # Synthetic conversations, one clip per turn (data/training/README.md describes the folder).
    dataset = load_dataset("audiofolder", data_dir=str(DATA_DIR))
    has_validation = "validation" in dataset

    # Both are made before the long steps below, so that a wrong name in a config stops the run at once.
    settings = trainer_settings(config, has_validation)
    training_args = Seq2SeqTrainingArguments(output_dir=str(output_dir), **settings)
    lora_config = lora_configuration(lora) if lora is not None else None

    # What the model learns from, and a check that the name of the data still stands for these files.
    data = run_record.describe_data(DATA_DIR)
    run_record.check_data_name(run, data)

    # --- The record of the run ---
    # Nothing above this line changed a file: a wrong config or changed data stops the run before the earlier
    # training of it is removed.
    for path in earlier_attempt(output_dir):
        print(f"Removing {path}: left by an earlier training of this run", flush=True)
        shutil.rmtree(path)
    # settings.yaml says what a folder in runs/ was trained with, also when the folder is copied elsewhere.
    # The record holds the same settings and everything the run reports; from this line on its file exists.
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "settings.yaml").write_text(settings_text, encoding="utf-8")
    record = run_record.Record(run, settings if lora is None else {**settings, "lora": lora}, data)

    # kill and a closed terminal end the run the way Ctrl+C does, so that its record says "stopped"
    # and does not stay "running". A signal the run was started to ignore stays ignored: under nohup
    # a closed terminal does not stop it.
    for stop_signal in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(stop_signal) is not signal.SIG_IGN:
            signal.signal(stop_signal, signal.default_int_handler)

    try:
        fine_tune(run, record, dataset, training_args, lora_config, output_dir)
    except BaseException as error:
        # Ctrl+C and kill stop a run. Anything else, such as running out of GPU memory, makes it a failed one.
        stopped = isinstance(error, KeyboardInterrupt)
        record.end("stopped" if stopped else "failed", None if stopped else error, peak_gpu_memory())
        raise
    record.end("finished", peak_gpu_memory_gib=peak_gpu_memory())
    print(f"Record of the run: {record.path}", flush=True)


if __name__ == "__main__":
    main()
