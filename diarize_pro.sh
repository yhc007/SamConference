#!/bin/bash
# pyannote.audio 기반 화자 분리 (정확한 speaker embedding)
cd "$(dirname "$0")"
source .venv/bin/activate
python diarize_pyannote.py "$@"
