# ✅ 환경 설정 완료!

투수 운동학 분석 및 경기 예측 프로그램의 개발 환경이 성공적으로 설정되었습니다.

## 📊 설치된 주요 패키지

### 데이터 분석 & 시각화
- ✅ NumPy 2.2.6
- ✅ Pandas 2.3.3
- ✅ Matplotlib 3.10.6
- ✅ Seaborn 0.13.2
- ✅ Plotly 6.3.0

### 컴퓨터 비전
- ✅ OpenCV 4.12.0
- ✅ MediaPipe 0.10.21 - **포즈 추정 완료!**

### 머신러닝
- ✅ scikit-learn 1.7.2
- ✅ XGBoost 3.0.5
- ✅ LightGBM 4.6.0

### 개발 도구
- ✅ Jupyter Lab 4.4.9
- ✅ FastAPI 0.118.0
- ✅ Pytest 8.4.2

## ✅ MediaPipe 설치 완료!

Python 3.11.13 환경에서 MediaPipe가 성공적으로 설치되어 모든 기능이 정상 작동합니다!

### 🎯 현재 환경
- **Python**: 3.11.13 (pyenv로 관리)
- **MediaPipe**: 0.10.21 ✅
- **모든 패키지**: 정상 설치 및 작동 ✅

### 💡 Python 버전 관리
현재 프로젝트는 pyenv로 Python 3.11.13을 사용합니다:
```bash
# Python 버전 확인
python --version  # Python 3.11.13

# 다른 프로젝트에서도 Python 3.11 사용하려면
pyenv global 3.11.13

# 시스템 기본 Python으로 돌아가려면
pyenv global system
```

## 🚀 다음 단계

### 1. 중계영상 준비
```bash
# 40여 경기의 중계영상을 다음 경로에 배치
data/raw/lotte21/
  ├── game_001.mp4
  ├── game_002.mp4
  └── ...
```

### 2. Jupyter Notebook으로 데이터 탐색
```bash
# 가상환경 활성화
source venv/bin/activate

# Jupyter Lab 실행
jupyter lab
```

그리고 `notebooks/01_data_exploration.ipynb` 파일을 열어서 시작하세요.

### 3. 프로그래밍 방식으로 사용
```python
from src.data.video_processor import VideoProcessor
from src.features.kinematic_analyzer import KinematicAnalyzer
from src.models.predictor import GamePredictor

# 비디오 처리
processor = VideoProcessor()
frames = processor.extract_frames("data/raw/lotte21/game_001.mp4", "output/")

# 운동학적 분석
analyzer = KinematicAnalyzer()
features = analyzer.extract_all_features(pose_data)

# 경기 예측
predictor = GamePredictor()
prediction = predictor.predict(features, 'game_result', 'xgboost')
```

## 📁 프로젝트 구조

```
mvp/
├── config.yaml           # 전체 설정
├── requirements.txt      # 패키지 의존성
├── README.md            # 프로젝트 문서
│
├── data/                # 데이터
│   ├── raw/            # 원본 중계영상
│   └── processed/      # 처리된 데이터
│
├── src/                 # 소스 코드
│   ├── data/           # 비디오 처리, 데이터 로딩
│   ├── features/       # 포즈 추정, 특징 추출
│   ├── models/         # 예측 모델
│   └── utils/          # 로깅, 시각화
│
├── scripts/            # 실행 스크립트
├── notebooks/          # Jupyter 노트북
├── models/             # 학습된 모델 저장
└── outputs/            # 결과 출력
```

## 🔧 유용한 명령어

```bash
# 가상환경 활성화
source venv/bin/activate

# 패키지 업데이트
pip install --upgrade -r requirements.txt

# 테스트 실행
pytest

# Jupyter Lab 실행
jupyter lab

# 예제 파이프라인 실행
python scripts/example_pipeline.py
```

## 📝 개발 로드맵

- [ ] Phase 1: 비디오 전처리 및 투구 장면 추출
- [ ] Phase 2: 포즈 추정 시스템 구축 (MediaPipe 또는 대체)
- [ ] Phase 3: 운동학적 특징 추출 알고리즘
- [ ] Phase 4: 머신러닝 모델 학습 및 검증
- [ ] Phase 5: 시각화 및 분석 도구
- [ ] Phase 6: 웹 인터페이스 (FastAPI)

## 💡 팁

1. **Git 버전 관리**: `.gitignore`가 설정되어 있어 대용량 비디오 파일은 자동으로 제외됩니다
2. **FFmpeg 설치 권장**: 비디오 처리 성능 향상을 위해 `brew install ffmpeg` 실행
3. **GPU 지원**: PyTorch/TensorFlow GPU 버전 설치 시 성능 대폭 향상
4. **메모리 관리**: 40여 경기의 비디오 처리 시 충분한 저장 공간 확보 (100GB 이상 권장)

## 🆘 문제 해결

### 패키지 설치 오류
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### OpenMP 오류 (XGBoost)
```bash
brew install libomp
```

### FFmpeg 오류
```bash
brew install ffmpeg
```

## 📧 도움이 필요하신가요?

프로젝트 관련 문의나 버그 리포트는 이슈를 등록해주세요.

---

**설정 완료 일시**: 2025-10-02  
**Python 버전**: 3.13.5  
**시스템**: macOS (Apple Silicon)

