#!/usr/bin/env python3
"""
Speaker Diarization - 화자 분리 도구
누가 언제 말했는지 분리하고, Whisper로 텍스트 변환

사용법:
    python diarize.py <audio_file> [--speakers N] [--output json|txt]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple
import wave
import struct

# VAD (Voice Activity Detection) 기반 간단한 화자 분리
# pyannote 없이도 작동하는 경량 버전

def get_audio_info(audio_path: str) -> Tuple[int, int, int]:
    """오디오 파일 정보 (샘플레이트, 채널, 샘플수)"""
    with wave.open(audio_path, 'rb') as w:
        return w.getframerate(), w.getnchannels(), w.getnframes()

def convert_to_wav(input_path: str, output_path: str) -> bool:
    """ffmpeg으로 WAV 변환 (16kHz mono)"""
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', input_path,
            '-ar', '16000', '-ac', '1', '-f', 'wav', output_path
        ], capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False

def detect_speech_segments(audio_path: str, 
                           frame_duration_ms: int = 30,
                           aggressiveness: int = 2) -> List[Tuple[float, float]]:
    """
    WebRTC VAD로 음성 구간 검출
    Returns: [(start_sec, end_sec), ...]
    """
    try:
        import webrtcvad
    except ImportError:
        print("webrtcvad not installed, using simple energy-based VAD")
        return detect_speech_simple(audio_path)
    
    vad = webrtcvad.Vad(aggressiveness)  # 0-3, 높을수록 엄격
    
    with wave.open(audio_path, 'rb') as w:
        sample_rate = w.getframerate()
        if sample_rate not in (8000, 16000, 32000, 48000):
            print(f"Warning: Sample rate {sample_rate} not optimal for VAD")
            return detect_speech_simple(audio_path)
        
        num_channels = w.getnchannels()
        sample_width = w.getsampwidth()
        audio = w.readframes(w.getnframes())
    
    # 프레임 크기 계산
    frame_size = int(sample_rate * frame_duration_ms / 1000) * sample_width * num_channels
    
    segments = []
    is_speech = False
    speech_start = 0
    
    for i in range(0, len(audio) - frame_size, frame_size):
        frame = audio[i:i + frame_size]
        timestamp = i / (sample_rate * sample_width * num_channels)
        
        try:
            if vad.is_speech(frame, sample_rate):
                if not is_speech:
                    speech_start = timestamp
                    is_speech = True
            else:
                if is_speech:
                    segments.append((speech_start, timestamp))
                    is_speech = False
        except:
            continue
    
    # 마지막 구간 처리
    if is_speech:
        segments.append((speech_start, len(audio) / (sample_rate * sample_width * num_channels)))
    
    # 짧은 간격 병합 (0.3초 이내)
    merged = merge_segments(segments, gap_threshold=0.3)
    return merged

def detect_speech_simple(audio_path: str, 
                         threshold: float = 0.02,
                         min_duration: float = 0.3) -> List[Tuple[float, float]]:
    """
    간단한 에너지 기반 VAD (webrtcvad 없이)
    """
    import numpy as np
    
    with wave.open(audio_path, 'rb') as w:
        sample_rate = w.getframerate()
        num_frames = w.getnframes()
        audio = w.readframes(num_frames)
    
    # 16bit PCM to numpy
    samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32)
    samples = samples / 32768.0  # Normalize
    
    # 프레임별 에너지 계산 (30ms 프레임)
    frame_size = int(sample_rate * 0.03)
    segments = []
    is_speech = False
    speech_start = 0
    
    for i in range(0, len(samples) - frame_size, frame_size):
        frame = samples[i:i + frame_size]
        energy = np.sqrt(np.mean(frame ** 2))
        timestamp = i / sample_rate
        
        if energy > threshold:
            if not is_speech:
                speech_start = timestamp
                is_speech = True
        else:
            if is_speech and timestamp - speech_start >= min_duration:
                segments.append((speech_start, timestamp))
            is_speech = False
    
    if is_speech:
        segments.append((speech_start, len(samples) / sample_rate))
    
    return merge_segments(segments, gap_threshold=0.3)

def merge_segments(segments: List[Tuple[float, float]], 
                   gap_threshold: float = 0.3) -> List[Tuple[float, float]]:
    """가까운 구간 병합"""
    if not segments:
        return []
    
    merged = [segments[0]]
    for start, end in segments[1:]:
        if start - merged[-1][1] < gap_threshold:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged

def assign_speakers(segments: List[Tuple[float, float]], 
                    num_speakers: int = 2) -> List[Dict[str, Any]]:
    """
    간단한 화자 할당 (턴테이킹 기반)
    실제 화자 분리를 위해서는 speaker embedding 필요
    """
    results = []
    current_speaker = 0
    
    for i, (start, end) in enumerate(segments):
        # 간격이 길면 화자 교체 가능성 높음
        if i > 0 and start - segments[i-1][1] > 1.0:
            current_speaker = (current_speaker + 1) % num_speakers
        
        results.append({
            "speaker": f"SPEAKER_{current_speaker:02d}",
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2)
        })
    
    return results

def transcribe_segment(audio_path: str, start: float, end: float, 
                       language: str = "auto") -> str:
    """Whisper로 구간 텍스트 변환"""
    # 구간 추출
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp_path = tmp.name
    
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', audio_path,
            '-ss', str(start), '-t', str(end - start),
            '-ar', '16000', '-ac', '1', tmp_path
        ], capture_output=True, check=True)
        
        # Whisper 실행
        cmd = ['whisper-cli', '-m', str(Path.home() / '.cache/whisper/ggml-base.bin'),
               '-f', tmp_path, '--no-timestamps']
        if language != "auto":
            cmd.extend(['-l', language])
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        text = result.stdout.strip()
        # 타임스탬프 라인 제거
        lines = [l for l in text.split('\n') if not l.startswith('[')]
        return ' '.join(lines).strip()
    except Exception as e:
        return f"[Error: {e}]"
    finally:
        Path(tmp_path).unlink(missing_ok=True)

def diarize_audio(audio_path: str, 
                  num_speakers: int = 2,
                  language: str = "auto",
                  transcribe: bool = True) -> List[Dict[str, Any]]:
    """
    메인 화자 분리 + 텍스트 변환
    """
    audio_path = str(Path(audio_path).resolve())
    
    # 항상 16kHz 모노 WAV로 변환 (VAD 호환성)
    print(f"Converting to 16kHz mono WAV...")
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        wav_path = tmp.name
    if not convert_to_wav(audio_path, wav_path):
        raise RuntimeError("Failed to convert audio")
    converted = True
    
    try:
        print("Detecting speech segments...")
        segments = detect_speech_segments(wav_path)
        print(f"Found {len(segments)} speech segments")
        
        print("Assigning speakers...")
        results = assign_speakers(segments, num_speakers)
        
        if transcribe:
            print("Transcribing segments...")
            for i, seg in enumerate(results):
                print(f"  [{i+1}/{len(results)}] {seg['speaker']} ({seg['start']:.1f}s - {seg['end']:.1f}s)")
                seg['text'] = transcribe_segment(wav_path, seg['start'], seg['end'], language)
        
        return results
    finally:
        if converted:
            Path(wav_path).unlink(missing_ok=True)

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
    parser = argparse.ArgumentParser(description='화자 분리 (Speaker Diarization)')
    parser.add_argument('audio', help='오디오 파일 경로')
    parser.add_argument('-s', '--speakers', type=int, default=2, help='화자 수 (기본: 2)')
    parser.add_argument('-l', '--language', default='auto', help='언어 (ko, en, auto)')
    parser.add_argument('-o', '--output', choices=['txt', 'json'], default='txt', help='출력 형식')
    parser.add_argument('--no-transcribe', action='store_true', help='텍스트 변환 생략')
    
    args = parser.parse_args()
    
    if not Path(args.audio).exists():
        print(f"Error: File not found: {args.audio}")
        sys.exit(1)
    
    print(f"🎤 화자 분리 시작: {args.audio}")
    print(f"   화자 수: {args.speakers}, 언어: {args.language}")
    print()
    
    results = diarize_audio(
        args.audio,
        num_speakers=args.speakers,
        language=args.language,
        transcribe=not args.no_transcribe
    )
    
    print()
    print("=" * 50)
    print(format_output(results, args.output))
    print("=" * 50)

if __name__ == '__main__':
    main()
