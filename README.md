<img src="docs/images/banner.png" alt="Baboons: a Khmer voice with feeling" width="100%">

# Baboons-TTS

[![CI](https://github.com/tangheng05/baboons-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/tangheng05/baboons-tts/actions/workflows/ci.yml)
[![Status: foundation](https://img.shields.io/badge/status-foundation-E8643C)](#roadmap)
[![Built on StyleTTS 2](https://img.shields.io/badge/built%20on-StyleTTS%202-1D4FD8)](https://github.com/yl4579/StyleTTS2)
[![License: MIT](https://img.shields.io/badge/license-MIT-A83A1E.svg)](LICENSE)

Baboons is an open Khmer text-to-speech model in the making. Its goal is a voice whose melody fits what it says: a question sounds like a question, praise sounds happy, and a story sounds told.

It is built on [StyleTTS 2](https://github.com/yl4579/StyleTTS2) and on everything we learned making [Samleng-TTS](https://github.com/tangheng05/samleng-tts), our small Khmer voice that runs in real time on a CPU.

> **Status:** foundation. The text reader, the 2-hour pilot data and the training code are ready. No voice has been trained yet, so there is nothing to listen to.

## Why a second model

| | Samleng | Baboons |
|---|---|---|
| **Model** | VITS, small | StyleTTS 2, larger |
| **Melody** | One average way of speaking | A style for each sentence, or copied from a short example clip |
| **English inside Khmer** | Read from its spelling | Read from its pronunciation (IPA) |
| **State** | Working, real time on a CPU | Foundation, no voice yet |

Better melody is the goal, not yet a result. A blind listening test against Samleng decides it.

## How it works

```mermaid
flowchart LR
    T[Khmer and English text] --> R[Text reader: 178 symbols]
    R --> B[Khmer PL-BERT]
    B --> S[Style and melody]
    E[Example clip, optional] --> S
    R --> V[StyleTTS 2 voice]
    S --> V
    V --> A[24 kHz speech]
```

- **Text reader:** Khmer keeps its spelling, one symbol per character. English words become IPA, which the pretrained model already knows.
- **Khmer PL-BERT:** the language model that lets the voice choose a melody from the text, taught to read Khmer.
- **Situations:** every recording is labelled lively, calm, happy, serious, story or asking, so an example clip always matches its sentence. The pilot data is all lively; the others are still to be recorded.

## What Samleng taught us

| Lesson | In Baboons |
|---|---|
| A phonemizer's mistakes made the voice clearly worse than plain spelling | Khmer is read as spelled |
| English words inside Khmer were the weakest part: 83% heard, against 97% for the teacher | English is read as IPA |
| With fewer than about 3 audio frames per letter, sounds get swallowed | Lines spoken too fast are refused |
| Clean recordings matter more than many | Only the best checked take of each sentence is used |
| Words heard too rarely stay weak | Lines are chosen so that every pair of sounds is heard often |
| The speech recognizer passed "noteses" for notes and "stock" for stop | A native listener judges English words, blind |
| A single score misled us more than once | Three seeds, a retest on fresh seeds, then a native listener, blind |

## Roadmap

| | Step | Done when |
|---|---|---|
| ✅ | **Foundation:** text reader, pilot data, training code | Tests pass and one training step runs |
| ⏳ | **Khmer PL-BERT** | It guesses hidden symbols in unseen Khmer far better than the English one |
| | **Pilot voice** on 2 hours of speech | The Khmer is understandable, with an error close to Samleng's |
| | **Recordings for each situation** | A native listener hears the right mood |
| | **Full training** | It wins the blind test against Samleng |
| | **Real time on a CPU** | It speaks faster than real time on a Mac mini |

## Quick start

Needs [uv](https://docs.astral.sh/uv/). `MANIFEST` is the list of recordings that Samleng's [distillation pipeline](https://github.com/tangheng05/samleng-tts/blob/main/docs/pipeline.md) writes; the recordings themselves are not published.

```bash
git clone https://github.com/tangheng05/baboons-tts && cd baboons-tts
uv sync
uv run pytest -q

scripts/setup.sh   # StyleTTS 2 at a fixed commit, our patch, and its pretrained voice

uv run python -m baboons.data MANIFEST data/pilot --samleng ../samleng-tts --hours 2
uv run python -m baboons.corpus data/plbert.txt MANIFEST
uv run python -m baboons.plbert data/plbert.txt runs/plbert --init third_party/voice/epochs_2nd_00020.pth
```

The voice itself trains with [`configs/pilot.yml`](configs/pilot.yml). Run the same command again after a stop, and it goes on from the newest checkpoint in `runs/pilot`:

```bash
uv sync --group train
cd third_party/StyleTTS2 && uv run --group train python train_finetune_accelerate.py -p ../../configs/pilot.yml
```

The full recipe needs an NVIDIA GPU; `scripts/light_trial.py` measures whether a lighter one fits a 16 GB Mac. The smallest one does, and `scripts/mini_pilot.py` trains it on clips of up to 5 seconds, without the WavLM judge:

```bash
uv run --group train python scripts/mini_pilot.py --check   # a few steps, a restart, a spoken line
uv run --group train python scripts/mini_pilot.py           # start, or go on after a stop
```

Every 5 epochs it speaks 8 unseen lines into `runs/mini/clips`. `scripts/speak.py` speaks any text with any checkpoint.

## What the patch fixes

The official fine-tuning script can waste a training run without a word. [`patches/styletts2.patch`](patches/styletts2.patch) and [`weights.py`](src/baboons/weights.py) fix that:

- **Lost language model:** a PL-BERT for a new language is loaded, then overwritten by the English one in the checkpoint.
- **Skipped batches:** a batch that fails in the aligner is dropped silently. It is now an error, and batches with too short a clip are counted.
- **Hidden validation errors:** they are now shown.
- **Restarts:** a stopped run began again from the pretrained voice, or repeated a finished epoch. It now goes on from its newest checkpoint, and a stop while saving can't leave a broken one.
- **An old weights file:** the text aligner does not open in current PyTorch. We make a clean copy without running any code from it.
- **Memory:** the WavLM judge and the discriminators can be switched off.

## Project layout

| Path | What it is |
|---|---|
| [`src/baboons/symbols.py`](src/baboons/symbols.py) | Text reader: Khmer spelling and English IPA to model symbols |
| [`src/baboons/data.py`](src/baboons/data.py) | Picks, checks and exports the training clips |
| [`src/baboons/corpus.py`](src/baboons/corpus.py), [`plbert.py`](src/baboons/plbert.py) | Reading material and training for the Khmer PL-BERT |
| [`configs/`](configs), [`patches/`](patches), [`scripts/`](scripts) | Pilot settings, fixes to StyleTTS 2, setup, the memory trial, the small Mac pilot and speaking |

## Credits

[StyleTTS 2](https://github.com/yl4579/StyleTTS2) is by Yinghao Aaron Li and others (MIT). Its pretrained voices ask that listeners are told the speech is synthetic, unless the speaker gave permission, and so will Baboons. The recordings come from [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) through Samleng-TTS, and pronunciations from the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).

The code and artwork here are under the [MIT license](LICENSE).
