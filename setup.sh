#!/bin/bash

# 투수 운동학 분석 프로젝트 초기 설정 스크립트

echo "======================================"
echo "투수 운동학 분석 프로젝트 설정"
echo "======================================"

# 1. Python 버전 확인
echo -e "\n[1/6] Python 버전 확인..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python 버전: $python_version"

# 2. 가상환경 생성
echo -e "\n[2/6] 가상환경 생성..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ 가상환경 생성 완료"
else
    echo "✓ 가상환경이 이미 존재합니다"
fi

# 3. 가상환경 활성화
echo -e "\n[3/6] 가상환경 활성화..."
source venv/bin/activate
echo "✓ 가상환경 활성화 완료"

# 4. pip 업그레이드
echo -e "\n[4/6] pip 업그레이드..."
pip install --upgrade pip
echo "✓ pip 업그레이드 완료"

# 5. 패키지 설치
echo -e "\n[5/6] 필요한 패키지 설치 중..."
echo "이 작업은 수 분이 소요될 수 있습니다..."
pip install -r requirements.txt
echo "✓ 패키지 설치 완료"

# 6. 디렉토리 구조 확인 및 생성
echo -e "\n[6/6] 디렉토리 구조 확인..."
mkdir -p data/raw/lotte21
mkdir -p data/raw/samsung18
mkdir -p data/processed/videos
mkdir -p data/processed/frames
mkdir -p data/processed/pose_data
mkdir -p data/processed/features
mkdir -p models
mkdir -p outputs
mkdir -p logs
echo "✓ 디렉토리 구조 생성 완료"

# 7. FFmpeg 확인
echo -e "\n[추가] FFmpeg 설치 확인..."
if command -v ffmpeg &> /dev/null; then
    ffmpeg_version=$(ffmpeg -version | head -n1)
    echo "✓ FFmpeg 설치됨: $ffmpeg_version"
else
    echo "⚠ FFmpeg가 설치되어 있지 않습니다"
    echo "  Mac: brew install ffmpeg"
    echo "  Ubuntu: sudo apt-get install ffmpeg"
fi

echo -e "\n======================================"
echo "설정 완료!"
echo "======================================"
echo -e "\n다음 단계:"
echo "1. 가상환경 활성화: source venv/bin/activate"
echo "2. 중계영상을 data/raw/lotte21/ 에 배치"
echo "3. 예제 실행: python scripts/example_pipeline.py"
echo "4. Jupyter 노트북: jupyter notebook notebooks/"
echo ""

