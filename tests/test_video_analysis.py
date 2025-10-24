from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
mp = pytest.importorskip("mediapipe")

from app.video_analysis import MovementAnalysisError, process_dance_video


@pytest.fixture
def dummy_video_file(tmp_path: Path) -> Path:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake-video")
    return video_path


def test_missing_input(tmp_path: Path) -> None:
    with pytest.raises(MovementAnalysisError):
        process_dance_video(tmp_path / "missing.mp4", tmp_path / "out.mp4")


def test_process_pipeline(monkeypatch: pytest.MonkeyPatch, dummy_video_file: Path, tmp_path: Path) -> None:
    frames = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(3)]

    class DummyCapture:
        def __init__(self, *_: object) -> None:
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            if self.index >= len(frames):
                return False, None
            frame = frames[self.index]
            self.index += 1
            return True, frame

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return frames[0].shape[1]
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return frames[0].shape[0]
            return 0.0

        def release(self) -> None:
            return None

    class DummyWriter:
        def __init__(self, *_: object) -> None:
            self.frames_written = 0

        def isOpened(self) -> bool:
            return True

        def write(self, frame) -> None:
            assert frame.shape == frames[0].shape
            self.frames_written += 1

        def release(self) -> None:
            return None

    detections = [0.9, 0.8, 0.0]

    class DummyPose:
        def __init__(self, *_: object, **__: object) -> None:  # pragma: no cover - trivial
            self.index = 0

        def process(self, frame):
            confidence = detections[self.index]
            self.index += 1
            if confidence == 0:
                return SimpleNamespace(pose_landmarks=None)
            landmark = SimpleNamespace(visibility=confidence)
            return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=[landmark]))

        def close(self) -> None:
            return None

    def fake_draw_landmarks(*args, **kwargs):  # pragma: no cover - drawing is side-effect only
        return None

    monkeypatch.setattr(cv2, "VideoCapture", DummyCapture)
    monkeypatch.setattr(cv2, "VideoWriter", DummyWriter)
    monkeypatch.setattr(cv2, "VideoWriter_fourcc", lambda *args: 0)
    monkeypatch.setattr(mp.solutions.pose, "Pose", DummyPose)
    monkeypatch.setattr(mp.solutions.drawing_utils, "draw_landmarks", fake_draw_landmarks)
    monkeypatch.setattr(
        mp.solutions.drawing_styles,
        "get_default_pose_landmarks_style",
        lambda: None,
    )

    output_path = tmp_path / "out.mp4"
    summary = process_dance_video(dummy_video_file, output_path)

    assert summary.frame_count == len(frames)
    assert summary.frames_with_pose == 2
    assert pytest.approx(summary.avg_detection_confidence, rel=1e-6) == sum(detections[:2]) / 2
    assert summary.fps == 30.0
    assert output_path.exists()
