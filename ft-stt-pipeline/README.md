# Fine tuning of Whisper model



**Objective function:** for training Whisper can be "cross-enthropy".
For training sequence-to-sequence systems on classification tasks this is good choice.

Whisper generates transcription token-by-token. 

![](../images_for_documentation/images-ft-stt-pipe/prediction-of-next-token-1.png)
To predict each next token of the transcript, the decoder uses the audio recording together
with the tokens that precede it. During training these are the reference (groud-truth)
tokens, a technique called teacher forcing; at inference time, they are the tokens the
model has generated so far. The loss depends on the probability the model assigns to the
correct token: the lower that probability, the higher the loss. When whisper is uncertain
this shows in the output distribution, which spreads probability across several candidate 
tokens instead of concentrating it on one. The higher the loss on a given token, the
larger its gradient, so tokens the model predicts poorly push the weight update
harder than tokens it already predicts well.
In the example below, the model assigned a much lower probability to the correct token
than in the example above, so the loss was considerably higher.

![](../images_for_documentation/images-ft-stt-pipe/prediction-of-next-token-2.png)


# How do an extraction of features
Base on the frequencies, there can be extracted information about the sound.

![](../images_for_documentation/images-ft-stt-pipe/feature_extraction.png)

Feature extraction from audio:
1. Table of amplitudes. We need to store audio at specified frequency. For whisper
it is 16kHz. The result of it is the one dimension table x.
2. Window. From table, we split short overlapping fragments. In whisper it is 25ms per each 10ms of audio.
3. Spectrum. Fourier Transform (FFT) - breaks the window down into frequencies.
4. Log-mel spectogram. Spectrum of each window is the next column in this spectogram.
On x-axis we have time, on y-axis next windows of audio. Color is related to 
band intensity.

**Prepared audio that we work on during fine-tuning need to have 16kHz frequency**

# Tokenize text

We want use transcription of audio during fine-tuning. For that reason we need to have
this text in numeric format. So we tokenize text into token IDs good for further calculations.

In addition to this, special tokens are also important. In below example we have 
special tokens: <|startoftranscript|>, <|pl|>, <|transcribe|>, <|notimestamps|> 
and also more popular <|endoftext|> special token.
This first four tokens are specifics for whisper, they tell what to do.

![](../images_for_documentation/images-ft-stt-pipe/tokenizer.png)


# Prepare batch for transcriptions of audios
From list of single samples, we need to create a batch of tensors, to run training
with batches.

![](../images_for_documentation/images-ft-stt-pipe/prepare_batch_for_transcriptions_of_audios.png)
1. Step 1: Spectograms are already in same dimensions, so we simply combine them
2. Step 2: Remove SOT special token, because model will put this token 
3. Step 3: Fill empty transcriptions (if audio is shorter, then the longest audio)



# Running the experiments

A run is one model, trained with one set of settings on one version of the training data. Its settings
come from three files, each laid over the one before:

| File | What it holds |
|---|---|
| `configs/base.yaml` | the settings every run starts from, and `data`: a name for what is in `data/training/` now |
| `configs/models/<model>.yaml` | the model, and what it needs to fit on the GPU (batch size, accumulation) |
| `configs/experiments/core/*.yaml` | the experiments that are run on every model |
| `configs/experiments/<model>/*.yaml` | the experiments of that model only |

```bash
python train.py --model whisper-tiny                                            # base.yaml as it is
python train.py --model whisper-tiny --config configs/experiments/core/04_lora_r8.yaml
bash multiple_experiments.sh                  # every experiment on every model; finished runs are left out
bash multiple_experiments.sh whisper-small    # the same for one model
python summarize_runs.py                      # results/index.html from the records
```

A run is named `<data>/<model>__<experiment>` (`base` without an experiment file) and leaves two things:

- `results/records/<data>/<model>__<experiment>.json`: the record of the run. Its settings, the data, how
  training went and what it cost. Small, kept in git, and current while the run trains.
- `runs/<data>/<model>__<experiment>/`: the checkpoints, `final/` (the model), `settings.yaml` and, from
  `multiple_experiments.sh`, `train.log`. Large, not in git. It can be deleted when the model is not needed;
  the record stays.

A finished run is not trained again; `python train.py ... --overwrite` does it and replaces the record. A run
that failed or was stopped is trained again from the start the next time it is asked for, and the checkpoints
of the earlier attempt are removed from its folder first.

`results/index.html` shows all runs: a table with filters (model, method, data, status), the models side by
side, quality against cost, and the curves of the runs ticked in the table. The address of the page keeps the
view, so a link opens the same filters and the same run. `results/notes.yaml` is for what you concluded from
a run; the page shows it with the run.

A new model is a new file in `configs/models/` with `model: <Hugging Face id>`.

When the files in `data/training/` change, give the data a new name in `base.yaml` (`data: data-v2`).
`train.py` stops when the files changed and the name did not, so the results of two data sets never end up
under one name.

The page has validation numbers. The final models are compared on the test sets, with
`evaluation/evaluate.py` and `evaluation/compare.py`.

Materials:
+ https://huggingface.co/blog/fine-tune-whisper
+ 