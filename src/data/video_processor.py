"""
비디오 전처리 및 프레임 추출 모듈
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import yaml
from tqdm import tqdm


class VideoProcessor:
    """
    중계영상에서 투구 장면을 추출하고 전처리하는 클래스
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Args:
            config_path: 설정 파일 경로
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.video_config = self.config['video_processing']
        self.target_fps = self.video_config['target_fps']
        self.frame_size = (
            self.video_config['frame_width'],
            self.video_config['frame_height']
        )
        
    def load_video(self, video_path: str) -> cv2.VideoCapture:
        """
        비디오 파일 로드
        
        Args:
            video_path: 비디오 파일 경로
            
        Returns:
            VideoCapture 객체
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        return cap
    
    def extract_frames(
        self, 
        video_path: str, 
        output_dir: str,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None
    ) -> List[str]:
        """
        비디오에서 프레임 추출
        
        Args:
            video_path: 비디오 파일 경로
            output_dir: 프레임 저장 디렉토리
            start_frame: 시작 프레임 (None이면 처음부터)
            end_frame: 종료 프레임 (None이면 끝까지)
            
        Returns:
            추출된 프레임 파일 경로 리스트
        """
        cap = self.load_video(video_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        frame_paths = []
        frame_count = 0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_frame = start_frame or 0
        end_frame = end_frame or total_frames
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        with tqdm(total=end_frame - start_frame, desc="프레임 추출 중") as pbar:
            while frame_count < (end_frame - start_frame):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 프레임 리사이즈
                frame_resized = cv2.resize(frame, self.frame_size)
                
                # 프레임 저장
                frame_filename = output_path / f"frame_{start_frame + frame_count:06d}.jpg"
                cv2.imwrite(str(frame_filename), frame_resized)
                frame_paths.append(str(frame_filename))
                
                frame_count += 1
                pbar.update(1)
        
        cap.release()
        return frame_paths
    
    def detect_pitch_moments(
        self, 
        video_path: str,
        method: str = "motion_detection"
    ) -> List[Tuple[int, int]]:
        """
        비디오에서 투구 순간 감지
        
        Args:
            video_path: 비디오 파일 경로
            method: 감지 방법 ('motion_detection', 'ml_based')
            
        Returns:
            (시작 프레임, 종료 프레임) 튜플의 리스트
        """
        # TODO: 실제 투구 감지 알고리즘 구현
        # 현재는 플레이스홀더
        cap = self.load_video(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        # 임시: 전체 비디오를 하나의 투구로 간주
        return [(0, total_frames)]
    
    def extract_pitch_clips(
        self,
        video_path: str,
        output_dir: str,
        pitch_moments: Optional[List[Tuple[int, int]]] = None
    ) -> List[str]:
        """
        투구 장면만 추출하여 별도 비디오로 저장
        
        Args:
            video_path: 원본 비디오 경로
            output_dir: 출력 디렉토리
            pitch_moments: 투구 순간 리스트 (None이면 자동 감지)
            
        Returns:
            생성된 클립 파일 경로 리스트
        """
        if pitch_moments is None:
            pitch_moments = self.detect_pitch_moments(video_path)
        
        cap = self.load_video(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        clip_paths = []
        buffer_before = self.video_config['buffer_frames_before']
        buffer_after = self.video_config['buffer_frames_after']
        
        for idx, (start, end) in enumerate(pitch_moments):
            # 버퍼 프레임 추가
            clip_start = max(0, start - buffer_before)
            clip_end = end + buffer_after
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)
            
            # 클립 저장
            clip_filename = output_path / f"pitch_clip_{idx:03d}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(clip_filename),
                fourcc,
                fps,
                self.frame_size
            )
            
            for _ in range(clip_end - clip_start):
                ret, frame = cap.read()
                if not ret:
                    break
                frame_resized = cv2.resize(frame, self.frame_size)
                out.write(frame_resized)
            
            out.release()
            clip_paths.append(str(clip_filename))
        
        cap.release()
        return clip_paths
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        프레임 전처리 (정규화, 노이즈 제거 등)
        
        Args:
            frame: 입력 프레임
            
        Returns:
            전처리된 프레임
        """
        # 노이즈 제거
        denoised = cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)
        
        # 대비 향상
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced

