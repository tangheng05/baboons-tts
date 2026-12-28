# Baboons-TTS

A Khmer voice that changes its melody with what it is saying. It is a new model built on
[StyleTTS 2](https://github.com/yl4579/StyleTTS2), and it starts from what we learned while
building [Samleng-TTS](https://github.com/tangheng05/samleng-tts).

**Status: foundation.** The text reader and the 2-hour pilot data are ready, and the Khmer PL-BERT
trainer runs. The patched voice training has done one full step on a CPU, in its light setting. No
Khmer voice exists yet, so there is nothing to listen to.

## Why a second model

Samleng is small and runs in real time on a CPU, but it learned one average way of speaking.
StyleTTS 2 chooses a style for each sentence, or copies it from a short example clip. That should
give questions, praise and stories their own melody. It is a bet, and a blind listening test
against Samleng decides it.

## What Samleng taught us, and where it lives here

| Lesson | In Baboons |
|---|---|
| A phonemizer's mistakes made the voice clearly worse than plain spelling | Khmer keeps its spelling, one symbol per character (`symbols.py`) |
| English words inside Khmer were the weakest part (83% heard, teacher 97%) | English is written as IPA, which the pretrained model already speaks |
| The voice needs about 3 audio frames per letter, or it swallows sounds | Lines spoken too fast are refused (`data.py`) |
| Clean takes matter more than many takes | Only the best checked take of each sentence |
| Words heard too rarely stay weak | Lines are chosen so every pair of sounds is heard often |
| One lively style everywhere sounds flat | Every line carries a situation: lively, calm, happy, serious, story, asking |
| A single score fooled us more than once | Three seeds, a retest on fresh seeds, then a native listener, blind |
| Benchmark words in training text make scores meaningless | Samleng's text filter keeps them out before anything is recorded |

## Silent traps in the official training script

`patches/styletts2.patch` turns these into errors or fixes them:

- a PL-BERT for a new language is loaded, then overwritten by the English one in the checkpoint;
- a batch that fails in the aligner is skipped without a word;
- a batch with a clip under about a second is skipped too (now counted, and our data has none);
- validation errors are hidden;
- the text aligner's file does not open in current PyTorch (`weights.py` makes a clean copy).

## Steps

| | Step | Pass rule |
|---|---|---|
| 1 | Text reader, data, training code | Tests pass, one real training step runs |
| 2 | Khmer PL-BERT | Guesses hidden symbols of unseen Khmer far better than the English one |
| 3 | Pilot voice on 2 hours of speech | Understandable Khmer, error close to Samleng's |
| 4 | Recordings for each situation | A native listener hears the right mood |
| 5 | Full training | Wins the blind test against Samleng |
| 6 | Real time on a CPU | Faster than speech on a Mac mini |

## Use

```bash
uv sync
scripts/setup.sh                                  # official code + fixes + pretrained voice
uv run python -m baboons.data MANIFEST data/pilot --samleng ../samleng-tts --hours 2
uv run python -m baboons.corpus data/plbert.txt MANIFEST
uv run python -m baboons.plbert data/plbert.txt runs/plbert --init third_party/voice/epochs_2nd_00020.pth
```

The pilot then runs in `third_party/StyleTTS2` with `configs/pilot.yml`, on an NVIDIA GPU: the full
recipe does not fit a 16 GB Mac. `scripts/light_trial.py` measures whether a lighter one does, with short
pieces of speech and without the WavLM judge (`lambda_slm: 0`).

## Credits

StyleTTS 2 by Yinghao Aaron Li and others (MIT). Its pretrained voices ask that listeners are told
the speech is synthetic, and that a voice is cloned only with its speaker's permission. The teacher
recordings come from VoxCPM2 through Samleng-TTS. The code here is MIT.
