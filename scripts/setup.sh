#!/bin/bash
# The official StyleTTS 2 code at a fixed commit with our fixes, and its pretrained voice.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=5cedc71c333f8d8b8551ca59378bdcc7af4c9529
WEIGHTS=3aa7ba7f8f275ec13dce21682a61494c35089e2a
D=third_party/StyleTTS2
if [[ ! -d $D ]]; then
  git clone -q https://github.com/yl4579/StyleTTS2 $D.part
  git -C $D.part checkout -q $COMMIT
  git -C $D.part apply ../../patches/styletts2.patch
  mv $D.part $D
  uv run python -m baboons.weights $D/Utils/ASR/epoch_00080.pth
fi
W=third_party/voice/epochs_2nd_00020.pth
if [[ ! -s $W ]]; then
  mkdir -p third_party/voice
  curl -fL --retry 5 -C - -o $W.part \
    https://huggingface.co/yl4579/StyleTTS2-LibriTTS/resolve/$WEIGHTS/Models/LibriTTS/epochs_2nd_00020.pth
  mv $W.part $W
fi
echo ready
