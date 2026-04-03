#!/usr/bin/env python3
"""
Speaker Diarization with pyannote.audio
진짜 speaker embedding 기반 화자 분리

요구사항:
1. HuggingFace 토큰 (HF_TOKEN 환경변수)
2. 모델 access 승인: https://huggingface.co/pyannote/speaker-diarization-3.1

사용법:
    python diarize_pyannote.py <audio_file> [--speakers N] [--output json|txt]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

def check_hf_token() -> str:
    """HuggingFace 토큰 확인"""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        # ~/.huggingface/token 파일 확인
        token_file = Path.home() / ".huggingface" / "token"
        if token_file.exists():
            token = token_file.read_text().strip()
    
    if not token:
        print("❌ HuggingFace 토큰이 필요합니다!")
        print("   export HF_TOKEN='your_token_here'")
        print("   또는: huggingface-cli login")
        print()
        print("📝 모델 access도 승인해야 합니다:")
        print("   https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("   https://huggingface.co/pyannote/segmentation-3.0")
        sys.exit(1)
    
    return token

def diarize_audio(audio_path: str,
                  num_speakers: Optional[int] = None,
                  min_speakers: Optional[int] = None,
                  max_speakers: Optional[int] = None,
                  hf_token: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    pyannote.audio로 화자 분리
    
    Args:
        audio_path: 오디오 파일 경로
        num_speakers: 정확한 화자 수 (알면 지정)
        min_speakers: 최소 화자 수
        max_speakers: 최대 화자 수
        hf_token: HuggingFace 토큰
    
    Returns:
        [{"speaker": "SPEAKER_00", "start": 0.5, "end": 2.3}, ...]
    """
    from pyannote.audio import Pipeline
    import torch
    
    # 디바이스 설정
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    
    # 파이프라인 로드
    print("📦 Loading pyannote pipeline...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token
    )
    pipeline.to(device)
    
    # 화자 분리 실행
    print("🎤 Running diarization...")
    diarization_params = {}
    if num_speakers:
        diarization_params["num_speakers"] = num_speakers
    if min_speakers:
        diarization_params["min_speakers"] = min_speakers
    if max_speakers:
        diarization_params["max_speakers"] = max_speakers
    
    diarization = pipeline(audio_path, **diarization_params)
    
    # 결과 변환 (pyannote 4.x: DiarizeOutput 객체)
    results = []
    annotation = getattr(diarization, 'speaker_diarization', diarization)
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        results.append({
            "speaker": speaker,
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
            "duration": round(turn.end - turn.start, 2)
        })
    
    print(f"✅ Found {len(results)} segments, {len(set(r['speaker'] for r in results))} speakers")
    return results

def transcribe_segments(audio_path: str, 
                        segments: List[Dict[str, Any]],
                        language: str = "auto") -> List[Dict[str, Any]]:
    """Whisper로 각 구간 텍스트 변환"""
    print(f"📝 Transcribing {len(segments)} segments...")
    
    for i, seg in enumerate(segments):
        print(f"  [{i+1}/{len(segments)}] {seg['speaker']} ({seg['start']:.1f}s - {seg['end']:.1f}s)")
        
        # 구간 추출
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            subprocess.run([
                'ffmpeg', '-y', '-i', audio_path,
                '-ss', str(seg['start']), '-t', str(seg['duration']),
                '-ar', '16000', '-ac', '1', tmp_path
            ], capture_output=True, check=True)
            
            # Whisper 실행
            cmd = ['whisper-cli', '-m', str(Path.home() / '.cache/whisper/ggml-base.bin'),
                   '-f', tmp_path, '--no-timestamps']
            if language != "auto":
                cmd.extend(['-l', language])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            text = result.stdout.strip()
            lines = [l for l in text.split('\n') if not l.startswith('[')]
            seg['text'] = ' '.join(lines).strip()
        except Exception as e:
            seg['text'] = f"[Error: {e}]"
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    return segments

def merge_consecutive(segments: List[Dict[str, Any]], 
                      gap_threshold: float = 0.5) -> List[Dict[str, Any]]:
    """같은 화자의 연속 구간 병합"""
    if not segments:
        return []
    
    merged = [segments[0].copy()]
    for seg in segments[1:]:
        last = merged[-1]
        # 같은 화자이고 간격이 짧으면 병합
        if (seg['speaker'] == last['speaker'] and 
            seg['start'] - last['end'] < gap_threshold):
            last['end'] = seg['end']
            last['duration'] = round(last['end'] - last['start'], 2)
            if 'text' in seg and 'text' in last:
                last['text'] = (last['text'] + ' ' + seg['text']).strip()
        else:
            merged.append(seg.copy())
    
    return merged

def format_output(results: List[Dict[str, Any]], format: str = "txt") -> str:
    """출력 포맷팅"""
    if format == "json":
        return json.dumps(results, ensure_ascii=False, indent=2)
    else:
        lines = []
        for seg in results:
            time_str = f"[{seg['start']:.1f}s - {seg['end']:.1f}s]"
            speaker = seg['speaker']
            text = seg.get('text', '')
            lines.append(f"{time_str} {speaker}: {text}")
        return '\n'.join(lines)

def main():
    parser = argparse.ArgumentParser(description='화자 분리 (pyannote.audio)')
    parser.add_argument('audio', help='오디오 파일 경로')
    parser.add_argument('-s', '--speakers', type=int, help='정확한 화자 수')
    parser.add_argument('--min-speakers', type=int, help='최소 화자 수')
    parser.add_argument('--max-speakers', type=int, help='최대 화자 수')
    parser.add_argument('-l', '--language', default='auto', help='언어 (ko, en, auto)')
    parser.add_argument('-o', '--output', choices=['txt', 'json'], default='txt', help='출력 형식')
    parser.add_argument('--no-transcribe', action='store_true', help='텍스트 변환 생략')
    parser.add_argument('--no-merge', action='store_true', help='구간 병합 생략')
    
    args = parser.parse_args()
    
    if not Path(args.audio).exists():
        print(f"❌ File not found: {args.audio}")
        sys.exit(1)
    
    # HF 토큰 확인
    hf_token = check_hf_token()
    
    print(f"🎤 화자 분리 시작: {args.audio}")
    if args.speakers:
        print(f"   화자 수: {args.speakers}")
    print()
    
    # 화자 분리
    segments = diarize_audio(
        args.audio,
        num_speakers=args.speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        hf_token=hf_token
    )
    
    # 연속 구간 병합
    if not args.no_merge:
        segments = merge_consecutive(segments)
        print(f"📎 Merged to {len(segments)} segments")
    
    # 텍스트 변환
    if not args.no_transcribe:
        segments = transcribe_segments(args.audio, segments, args.language)
    
    print()
    print("=" * 60)
    print(format_output(segments, args.output))
    print("=" * 60)

if __name__ == '__main__':
    main()
