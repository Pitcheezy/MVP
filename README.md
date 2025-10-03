# 투수 운동학 분석 및 경기 예측 시스템

선발 투수의 40여 경기 중계영상에서 운동학적 정보를 추출하고 분석하여 경기 결과와 흐름을 예측하는 AI 시스템입니다.

## 📋 프로젝트 개요

이 프로젝트는 다음과 같은 단계로 진행됩니다:

1. **비디오 전처리**: 중계영상에서 투구 장면 추출
2. **포즈 추정**: MediaPipe/OpenPose를 활용한 투수의 관절 위치 추적
3. **운동학적 특징 추출**: 각도, 속도, 타이밍, 공간적 특징 계산
4. **모델 학습**: 운동학적 데이터를 활용한 경기 결과 예측 모델 구축
5. **분석 및 시각화**: 투구 동작 분석 및 예측 결과 시각화

## 🛠 시스템 요구사항

- Python 3.8 이상
- CUDA 11.x (GPU 사용 시)
- FFmpeg (비디오 처리용)
- 최소 16GB RAM 권장
- 100GB 이상의 저장 공간 (비디오 파일용)

## 📦 설치 방법

### 1. 가상환경 생성 및 활성화

```bash
# venv 사용
python -m venv venv
source venv/bin/activate  # Mac/Linux
# 또는
venv\Scripts\activate  # Windows

# 또는 conda 사용
conda create -n pitcher_analysis python=3.9
conda activate pitcher_analysis
```

### 2. 패키지 설치

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. FFmpeg 설치 (필요 시)

```bash
# Mac
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Windows
# https://ffmpeg.org/download.html 에서 다운로드
```

## 📁 프로젝트 구조

```
mvp/
├── app/                    # 웹 애플리케이션 (향후 개발)
├── config.yaml             # 프로젝트 설정 파일
├── data/
│   ├── raw/               # 원본 중계영상
│   │   ├── lotte21/
│   │   └── samsung18/
│   └── processed/         # 처리된 데이터
│       ├── videos/        # 전처리된 비디오
│       ├── frames/        # 추출된 프레임
│       ├── pose_data/     # 포즈 추정 결과
│       └── features/      # 추출된 특징값
├── models/                # 학습된 모델 저장
├── notebooks/             # Jupyter 노트북 (실험 및 분석)
├── outputs/               # 결과 출력 (그래프, 리포트 등)
├── scripts/               # 실행 스크립트
├── src/                   # 소스 코드
│   ├── data/             # 데이터 처리 모듈
│   ├── models/           # 모델 정의
│   ├── features/         # 특징 추출
│   ├── visualization/    # 시각화
│   └── utils/            # 유틸리티 함수
├── requirements.txt       # 패키지 의존성
└── README.md             # 프로젝트 문서
```

## 🚀 사용 방법

### 1. 설정 파일 확인

`config.yaml` 파일에서 데이터 경로, 모델 파라미터 등을 확인하고 필요시 수정합니다.

### 2. 데이터 준비

원본 중계영상을 `data/raw/` 디렉토리에 배치합니다.

```bash
# 예시
data/raw/lotte21/
  ├── game_001.mp4
  ├── game_002.mp4
  └── ...
```

### 3. 파이프라인 실행 (예정)

```bash
# 전체 파이프라인 실행
python scripts/run_pipeline.py --config config.yaml

# 단계별 실행
python scripts/01_preprocess_videos.py
python scripts/02_extract_pose.py
python scripts/03_extract_features.py
python scripts/04_train_model.py
python scripts/05_predict.py
```

## 📊 주요 기능

### 운동학적 특징 분석

- **속도 특징**: 팔 각속도, 엘보우 신전 속도, 고관절 회전 속도
- **각도 특징**: 어깨 외전각, 엘보우 굴곡각, 몸통 회전각, 힙-숄더 분리각
- **타이밍 특징**: 와인드업 시간, 다리 들기 시간, 스트라이드 시간, 릴리즈 시간
- **공간 특징**: 스트라이드 길이, 릴리즈 포인트 위치

### 예측 목표

- 경기 결과 (승/패)
- 투구 이닝 수
- 실점
- 탈삼진
- 볼넷
- 총 투구수

## 🔬 개발 로드맵

- [ ] Phase 1: 비디오 전처리 모듈 개발
- [ ] Phase 2: 포즈 추정 및 트래킹 시스템 구축
- [ ] Phase 3: 운동학적 특징 추출 알고리즘 구현
- [ ] Phase 4: 머신러닝 모델 학습 및 검증
- [ ] Phase 5: 실시간 분석 시스템 개발
- [ ] Phase 6: 웹 인터페이스 구축

## 📝 참고 자료

### 관련 논문
- [Biomechanical analysis of baseball pitching](https://pubmed.ncbi.nlm.nih.gov/)
- [Machine learning for sports performance prediction](https://arxiv.org/)

### 라이브러리 문서
- [MediaPipe](https://google.github.io/mediapipe/)
- [OpenCV](https://docs.opencv.org/)
- [scikit-learn](https://scikit-learn.org/)

## 📄 라이선스

이 프로젝트는 연구 및 교육 목적으로 개발되었습니다.

## 👥 기여자

- [Your Name]

## 📧 문의

프로젝트 관련 문의사항은 이슈를 등록해주세요.

