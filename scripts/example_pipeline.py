"""
전체 파이프라인 예시 스크립트
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.video_processor import VideoProcessor
from src.features.pose_estimator import PoseEstimator
from src.features.kinematic_analyzer import KinematicAnalyzer
from src.models.predictor import GamePredictor
from src.utils.logger import setup_logger
from src.utils.visualization import Visualizer


def main():
    """
    전체 파이프라인 실행 예시
    """
    # 로거 설정
    logger = setup_logger(
        name="pipeline",
        log_file="logs/pipeline.log",
        level="INFO"
    )
    
    logger.info("=" * 50)
    logger.info("투수 운동학 분석 파이프라인 시작")
    logger.info("=" * 50)
    
    # 설정 파일 경로
    config_path = project_root / "config.yaml"
    
    try:
        # 1. 비디오 처리
        logger.info("\n[1단계] 비디오 전처리")
        video_processor = VideoProcessor(str(config_path))
        logger.info("✓ VideoProcessor 초기화 완료")
        
        # 2. 포즈 추정
        logger.info("\n[2단계] 포즈 추정 모델 로드")
        pose_estimator = PoseEstimator(str(config_path))
        logger.info("✓ PoseEstimator 초기화 완료")
        
        # 3. 운동학적 분석
        logger.info("\n[3단계] 운동학적 분석기 로드")
        kinematic_analyzer = KinematicAnalyzer(str(config_path))
        logger.info("✓ KinematicAnalyzer 초기화 완료")
        
        # 4. 예측 모델
        logger.info("\n[4단계] 예측 모델 로드")
        predictor = GamePredictor(str(config_path))
        logger.info("✓ GamePredictor 초기화 완료")
        
        # 5. 시각화
        logger.info("\n[5단계] 시각화 도구 로드")
        visualizer = Visualizer()
        logger.info("✓ Visualizer 초기화 완료")
        
        logger.info("\n" + "=" * 50)
        logger.info("모든 모듈 초기화 완료!")
        logger.info("=" * 50)
        logger.info("\n다음 단계:")
        logger.info("1. data/raw/ 디렉토리에 중계영상 배치")
        logger.info("2. 개별 스크립트로 단계별 실행")
        logger.info("3. notebooks/에서 실험 및 분석 수행")
        
    except Exception as e:
        logger.error(f"오류 발생: {str(e)}", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

