"""Core movement analysis pipeline for dance videos."""
from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from typing import Dict

import cv2
import mediapipe as mp
import numpy as np


@dataclasses.dataclass
class AnalysisSummary:
    """Structured data describing the outcome of the analysis."""

    frame_count: int
    frames_with_pose: int
    avg_detection_confidence: float
    fps: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "frame_count": self.frame_count,
            "frames_with_pose": self.frames_with_pose,
            "avg_detection_confidence": self.avg_detection_confidence,
            "fps": self.fps,
        }


class MovementAnalysisError(RuntimeError):
    """Raised when the movement analysis pipeline fails."""


def process_dance_video(
    input_path: Path,
    output_path: Path,
    *,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> AnalysisSummary:
    """Analyse a dance video and produce an overlaid skeleton video.

    Args:
        input_path: Path to the source video file.
        output_path: Destination path for the annotated video file.
        min_detection_confidence: Pose detection threshold.
        min_tracking_confidence: Pose tracking threshold.

    Returns:
        Metadata describing the processed clip.

    Raises:
        MovementAnalysisError: If the pipeline cannot read or write video data.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise MovementAnalysisError(f"Input video not found: {input_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise MovementAnalysisError(f"Unable to open video stream: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width == 0 or height == 0:
        cap.release()
        raise MovementAnalysisError("Invalid video dimensions")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, max(fps, 24.0), (width, height))

    if not writer.isOpened():
        cap.release()
        raise MovementAnalysisError(f"Unable to open writer for {output_path}")

    pose = mp.solutions.pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    frame_count = 0
    frames_with_pose = 0
    detection_conf_sum = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            # MediaPipe expects RGB input
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                frames_with_pose += 1
                detection_conf_sum += results.pose_landmarks.landmark[0].visibility

                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style(),
                )

            writer.write(frame)

    finally:
        cap.release()
        writer.release()
        with contextlib.suppress(Exception):
            pose.close()

    if frame_count == 0:
        raise MovementAnalysisError("The input video contains no readable frames")

    avg_conf = detection_conf_sum / frames_with_pose if frames_with_pose else 0.0
    summary = AnalysisSummary(
        frame_count=frame_count,
        frames_with_pose=frames_with_pose,
        avg_detection_confidence=float(np.clip(avg_conf, 0.0, 1.0)),
        fps=float(fps),
    )
    return summary
