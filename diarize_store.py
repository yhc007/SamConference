#!/usr/bin/env python3
"""
화자 분리 + CoreVecDB 저장
발화를 벡터로 임베딩하여 시맨틱 검색 가능하게 저장

사용법:
    python diarize_store.py <audio_file> [--speakers N] [--session SESSION_NAME]
"""

import argparse
import json
import os
import requests
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# 서버 설정
COREVECDB_URL = os.environ.get("COREVECDB_URL", "http://localhost:3100")
EMBEDDING_URL = os.environ.get("EMBEDDING_URL", "http://localhost:3201")
COLLECTION_NAME = "utterances"

def check_servers() -> bool:
    """서버 상태 확인"""
    try:
        # CoreVecDB
        r = requests.get(f"{COREVECDB_URL}/collections", timeout=5)
        if r.status_code != 200:
            print(f"❌ CoreVecDB not responding: {COREVECDB_URL}")
            return False
        
        # Embedding server
        r = requests.get(f"{EMBEDDING_URL}/health", timeout=5)
        if r.status_code != 200:
            print(f"❌ Embedding server not responding: {EMBEDDING_URL}")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Server check failed: {e}")
        return False

def ensure_collection():
    """utterances 컬렉션 생성 (없으면)"""
    # 기존 컬렉션 확인
    r = requests.get(f"{COREVECDB_URL}/collections")
    collections = [c["name"] for c in r.json()]
    
    if COLLECTION_NAME in collections:
        print(f"📦 Collection '{COLLECTION_NAME}' exists")
        return
    
    # 새 컬렉션 생성
    print(f"📦 Creating collection '{COLLECTION_NAME}'...")
    r = requests.post(f"{COREVECDB_URL}/collections", json={
        "name": COLLECTION_NAME,
        "dim": 1024,  # BGE-M3 dimension
        "distance_metric": "cosine",
        "indexed_fields": ["speaker", "session", "source_file"],
        "numeric_fields": ["start_time", "end_time", "duration", "timestamp"]
    })
    
    if r.status_code == 200:
        print(f"✅ Collection created")
    else:
        print(f"⚠️ Collection creation: {r.text}")

def get_embedding(text: str) -> List[float]:
    """BGE-M3로 텍스트 임베딩"""
    r = requests.post(f"{EMBEDDING_URL}/embed", json={"texts": [text]})
    if r.status_code != 200:
        raise RuntimeError(f"Embedding failed: {r.text}")
    data = r.json()
    # BGE-M3 서버는 "dense" 키 사용
    return data.get("dense", data.get("embeddings", [[]]))[0]

def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """배치 임베딩"""
    if not texts:
        return []
    r = requests.post(f"{EMBEDDING_URL}/embed", json={"texts": texts})
    if r.status_code != 200:
        raise RuntimeError(f"Embedding failed: {r.text}")
    data = r.json()
    # BGE-M3 서버는 "dense" 키 사용
    return data.get("dense", data.get("embeddings", []))

def store_utterances(segments: List[Dict[str, Any]], 
                     session_name: str,
                     source_file: str) -> int:
    """발화들을 CoreVecDB에 저장"""
    if not segments:
        return 0
    
    # 텍스트가 있는 세그먼트만 필터링
    valid_segments = [s for s in segments if s.get("text", "").strip()]
    if not valid_segments:
        print("⚠️ No segments with text to store")
        return 0
    
    print(f"🧠 Embedding {len(valid_segments)} utterances...")
    texts = [s["text"] for s in valid_segments]
    embeddings = get_embeddings_batch(texts)
    
    print(f"💾 Storing to CoreVecDB...")
    timestamp = int(time.time())
    
    # 배치 upsert 요청 생성
    vectors = []
    for i, (seg, embedding) in enumerate(zip(valid_segments, embeddings)):
        # metadata는 문자열 값만 지원
        metadata = {
            "speaker": seg["speaker"],
            "text": seg["text"],
            "start_time": str(seg["start"]),
            "end_time": str(seg["end"]),
            "duration": str(seg["duration"]),
            "session": session_name,
            "source_file": source_file,
            "timestamp": str(timestamp),
            "segment_index": str(i)
        }
        vectors.append({
            "vector": embedding,
            "metadata": metadata
        })
    
    # 배치 upsert
    r = requests.post(f"{COREVECDB_URL}/collections/{COLLECTION_NAME}/upsert_batch", json={
        "vectors": vectors
    })
    
    if r.status_code == 200:
        result = r.json()
        return result.get("count", len(vectors))
    else:
        print(f"  ⚠️ Batch upsert failed: {r.text}")
        return 0

def search_utterances(query: str, 
                      speaker: Optional[str] = None,
                      session: Optional[str] = None,
                      limit: int = 5) -> List[Dict[str, Any]]:
    """발화 시맨틱 검색"""
    embedding = get_embedding(query)
    
    search_req = {
        "vector": embedding,
        "k": limit,
        "include_metadata": True
    }
    
    # 필터 추가 (key-value 맵)
    filter_map = {}
    if speaker:
        filter_map["speaker"] = speaker
    if session:
        filter_map["session"] = session
    
    if filter_map:
        search_req["filter"] = filter_map
    
    r = requests.post(f"{COREVECDB_URL}/collections/{COLLECTION_NAME}/search", json=search_req)
    
    if r.status_code != 200:
        print(f"Search error: {r.text}")
        return []
    
    # 결과 변환 (metadata -> payload)
    results = r.json().get("results", [])
    for res in results:
        if "metadata" in res:
            res["payload"] = res.pop("metadata")
    
    return results

def run_diarization(audio_path: str, 
                    num_speakers: Optional[int] = None,
                    language: str = "ko") -> List[Dict[str, Any]]:
    """pyannote로 화자 분리 실행"""
    hf_token = ""
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        hf_token = token_file.read_text().strip()
    
    cmd = [
        sys.executable, 
        str(Path(__file__).parent / "diarize_pyannote.py"),
        audio_path,
        "-l", language,
        "-o", "json"
    ]
    if num_speakers:
        cmd.extend(["-s", str(num_speakers)])
    
    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token
    
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    
    if result.returncode != 0:
        print(f"Diarization failed: {result.stderr}")
        return []
    
    # JSON 출력 파싱 (마지막 JSON 블록)
    output = result.stdout
    try:
        # "====" 사이의 JSON 추출
        lines = output.split("\n")
        json_lines = []
        in_json = False
        for line in lines:
            if line.startswith("="):
                if in_json:
                    break
                in_json = True
                continue
            if in_json:
                json_lines.append(line)
        
        json_str = "\n".join(json_lines)
        return json.loads(json_str)
    except json.JSONDecodeError:
        print(f"Failed to parse diarization output")
        print(output[:500])
        return []

def main():
    parser = argparse.ArgumentParser(description='화자 분리 + CoreVecDB 저장')
    parser.add_argument('audio', nargs='?', help='오디오 파일 경로')
    parser.add_argument('-s', '--speakers', type=int, help='화자 수')
    parser.add_argument('-l', '--language', default='ko', help='언어')
    parser.add_argument('--session', default=None, help='세션 이름 (기본: 파일명)')
    parser.add_argument('--search', help='저장 대신 검색 모드')
    parser.add_argument('--speaker-filter', help='화자 필터 (검색용)')
    
    args = parser.parse_args()
    
    # 검색 모드
    if args.search:
        if not check_servers():
            sys.exit(1)
        
        print(f"🔍 Searching: {args.search}")
        results = search_utterances(
            args.search, 
            speaker=args.speaker_filter,
            session=args.session
        )
        
        if not results:
            print("No results found")
            return
        
        print(f"\n📋 Found {len(results)} results:\n")
        for r in results:
            p = r.get("payload", {})
            score = r.get("score", 0)
            start_time = p.get('start_time', '0')
            print(f"[{p.get('speaker', '?')}] ({start_time}s) score={score:.3f}")
            print(f"  {p.get('text', '')}")
            print(f"  📁 {p.get('source_file', '')} / {p.get('session', '')}")
            print()
        return
    
    # 서버 확인
    if not check_servers():
        sys.exit(1)
    
    # 컬렉션 확인
    ensure_collection()
    
    # 세션 이름
    session_name = args.session or Path(args.audio).stem
    source_file = Path(args.audio).name
    
    print(f"\n🎤 화자 분리 + 저장: {args.audio}")
    print(f"   세션: {session_name}")
    print()
    
    # 화자 분리 실행
    segments = run_diarization(args.audio, args.speakers, args.language)
    
    if not segments:
        print("❌ No segments from diarization")
        sys.exit(1)
    
    print(f"\n✅ {len(segments)} segments from diarization")
    
    # CoreVecDB에 저장
    stored = store_utterances(segments, session_name, source_file)
    
    print(f"\n🎉 Stored {stored} utterances to CoreVecDB")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Session: {session_name}")
    print()
    print("🔍 검색 예시:")
    print(f"   python {Path(__file__).name} --search '자신감' --session {session_name}")

if __name__ == '__main__':
    main()
