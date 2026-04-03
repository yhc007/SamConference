# 🎤 SamConference

**화자 분리 + 시맨틱 검색** - 음성/영상에서 "누가 뭐라고 했지?" 검색하기

## ✨ Features

- **화자 분리** - pyannote.audio로 정확한 speaker embedding 기반 분리
- **음성 인식** - Whisper로 한국어/영어 자동 전사
- **벡터 저장** - BGE-M3 임베딩 → CoreVecDB 저장
- **시맨틱 검색** - "자신감" 검색 → 관련 발화 찾기 (화자/세션 필터)

## 🚀 Quick Start

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 화자 분리 + 저장
./diarize_store.py meeting.wav -s 3 --session "팀미팅"

# 3. 검색
./diarize_store.py --search "프로젝트 일정" --session "팀미팅"
```

## 📋 Requirements

### HuggingFace 설정 (pyannote용)
1. https://huggingface.co/settings/tokens 에서 토큰 발급
2. 아래 모델들 access 승인:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/speaker-diarization-community-1

```bash
# 토큰 저장
mkdir -p ~/.cache/huggingface
echo "hf_xxxxx" > ~/.cache/huggingface/token
```

### 서버 (검색용)
- **CoreVecDB**: `localhost:3100`
- **Embedding Server (BGE-M3)**: `localhost:3201`

## 🔧 Scripts

| Script | Description |
|--------|-------------|
| `diarize.py` | 경량 화자 분리 (WebRTC VAD) |
| `diarize_pyannote.py` | pyannote 화자 분리 (정확) |
| `diarize_store.py` | 화자 분리 + CoreVecDB 저장/검색 |

## 📊 Output Example

```
🔍 Searching: 자신감

📋 Found 3 results:

[SPEAKER_01] (34.3s) score=0.802
  오랫동안 준비해 왔으니까 자신감을 가져
  📁 interview.wav / interview_test

[SPEAKER_00] (30.4s) score=0.851
  자신감도 점점 없어지네요.
  📁 interview.wav / interview_test
```

## 🏗️ Tech Stack

- **pyannote.audio** - Speaker Diarization
- **Whisper (whisper.cpp)** - Speech-to-Text
- **BGE-M3** - Text Embedding (1024 dim)
- **CoreVecDB** - Vector Database

## 📄 License

MIT

## 👤 Author

- GitHub: [@yhc007](https://github.com/yhc007)
