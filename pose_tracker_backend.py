"""
UI-ready pose tracking backend for the Activity Tracker project.

This file contains no terminal input(), cv2.imshow(), or keyboard controls.
A UI can import PoseTrackerEngine, pass workout settings from buttons/text boxes,
and call process_frame() for each webcam frame.

Example:
    engine = PoseTrackerEngine(
        exercise="curl",
        target_reps=10,
        total_sets=3,
        rest_seconds=60,
    )

    annotated_frame, status = engine.process_frame(frame)
    print(status["valid_reps"])
    print(status["correctness_score"])

When the workout is finished, engine.get_workout_result() returns a small
serializable dictionary that can be stored in workout history.
"""

from __future__ import annotations

import math
import time
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


# -----------------------------------------------------------------------------
# MediaPipe setup
# -----------------------------------------------------------------------------

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

REQUIRED_UPPER_BODY = (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
)

UPPER_BODY_CONNECTIONS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
)

VISIBILITY_THRESHOLD = 0.55


# -----------------------------------------------------------------------------
# Form thresholds
# -----------------------------------------------------------------------------

# Dumbbell curls
CURL_START_EXTENSION = 150.0
CURL_BEGIN_MOVEMENT = 135.0
CURL_TOP_FLEXION = 70.0
CURL_MAX_UPPER_ARM_ANGLE = 35.0
CURL_MAX_SYMMETRY_DIFF = 30.0
CURL_MAX_WRIST_SHOULDER_RATIO = 1.20

# Lateral raises
LATERAL_START_ANGLE = 25.0
LATERAL_BEGIN_MOVEMENT = 35.0
LATERAL_TOP_MIN = 75.0
LATERAL_TOO_HIGH = 110.0
LATERAL_MIN_ELBOW_ANGLE = 145.0
LATERAL_MAX_SYMMETRY_DIFF = 18.0
LATERAL_MAX_WRIST_ELBOW_HEIGHT = 0.20

# Shared
MAX_TORSO_LEAN_RATIO = 0.25
FAULT_FRAME_RATIO = 0.35
SMOOTHING_WINDOW = 5


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------


def point_xy(landmark) -> np.ndarray:
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def distance_2d(a, b) -> float:
    return float(np.linalg.norm(point_xy(a) - point_xy(b)))


def midpoint(a, b) -> np.ndarray:
    return (point_xy(a) + point_xy(b)) / 2.0


def angle_2d(a, b, c) -> float:
    """Return angle ABC in degrees."""
    a_xy = point_xy(a)
    b_xy = point_xy(b)
    c_xy = point_xy(c)

    ba = a_xy - b_xy
    bc = c_xy - b_xy

    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-8:
        return 0.0

    cosine = float(np.dot(ba, bc) / denom)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def landmark_is_visible(landmark, threshold: float = VISIBILITY_THRESHOLD) -> bool:
    visibility = float(getattr(landmark, "visibility", 1.0))
    presence = float(getattr(landmark, "presence", 1.0))
    return visibility >= threshold and presence >= threshold


def upper_body_visible(landmarks) -> bool:
    return all(landmark_is_visible(landmarks[i]) for i in REQUIRED_UPPER_BODY)


def torso_lean_ratio(landmarks) -> float:
    shoulder_mid = midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    torso_length = float(np.linalg.norm(shoulder_mid - hip_mid))

    if torso_length < 1e-8:
        return 0.0

    return abs(float(shoulder_mid[0] - hip_mid[0])) / torso_length


# -----------------------------------------------------------------------------
# Workout / rep logic
# -----------------------------------------------------------------------------


class WorkoutTracker:
    def __init__(
        self,
        exercise: str,
        target_reps: int,
        total_sets: int,
        rest_seconds: int,
    ) -> None:
        if exercise not in ("curl", "lateral_raise"):
            raise ValueError("exercise must be 'curl' or 'lateral_raise'")
        if target_reps <= 0:
            raise ValueError("target_reps must be greater than 0")
        if total_sets <= 0:
            raise ValueError("total_sets must be greater than 0")
        if rest_seconds < 0:
            raise ValueError("rest_seconds cannot be negative")

        self.exercise = exercise
        self.target_reps = target_reps
        self.total_sets = total_sets
        self.rest_seconds = rest_seconds

        # Current-set counters shown by the UI.
        self.current_set = 1
        self.valid_reps = 0
        self.invalid_attempts = 0

        # Whole-workout counters. These do NOT reset between sets and are used
        # to calculate the workout correctness score.
        self.total_valid_reps = 0
        self.total_invalid_attempts = 0

        self.phase = "down"
        self.rep_frames = 0
        self.fault_counts: Counter[str] = Counter()
        self.hard_faults: set[str] = set()

        self.rest_until: Optional[float] = None
        self.next_set: Optional[int] = None
        self.finished = False

        self.status_message = "Get into the starting position."
        self.status_until = 0.0

        self.smoothing: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=SMOOTHING_WINDOW)
        )
        self.metrics: Dict[str, float] = {}

    # -------------------------- scoring --------------------------

    def correctness_score(self) -> float:
        """
        Return workout correctness from 0-100.

        Score = correct completed reps / all completed rep attempts * 100

        Example:
            10 valid reps + 2 invalid attempts = 10 / 12 * 100 = 83.3
        """
        total_attempts = self.total_valid_reps + self.total_invalid_attempts
        if total_attempts == 0:
            return 0.0
        return round((self.total_valid_reps / total_attempts) * 100.0, 1)

    # -------------------------- state helpers --------------------------

    def smooth(self, key: str, value: float) -> float:
        values = self.smoothing[key]
        values.append(float(value))
        return float(sum(values) / len(values))

    def set_status(self, message: str, seconds: float = 1.2) -> None:
        self.status_message = message
        self.status_until = time.monotonic() + seconds

    def begin_rep(self) -> None:
        self.rep_frames = 0
        self.fault_counts.clear()
        self.hard_faults.clear()

    def record_faults(self, issues: Iterable[str]) -> None:
        self.rep_frames += 1
        for issue in issues:
            self.fault_counts[issue] += 1

    def persistent_faults(self) -> List[str]:
        if self.rep_frames <= 0:
            return sorted(self.hard_faults)

        faults = set(self.hard_faults)
        for issue, count in self.fault_counts.items():
            if count / self.rep_frames >= FAULT_FRAME_RATIO:
                faults.add(issue)
        return sorted(faults)

    def finish_attempt(self, extra_fault: Optional[str] = None) -> None:
        if extra_fault:
            self.hard_faults.add(extra_fault)

        faults = self.persistent_faults()

        if faults:
            self.invalid_attempts += 1
            self.total_invalid_attempts += 1
            self.set_status(f"Rep not counted: {faults[0]}", 2.0)
        else:
            self.valid_reps += 1
            self.total_valid_reps += 1
            self.set_status("Good rep!", 1.2)

            if self.valid_reps >= self.target_reps:
                self.complete_set()

        self.phase = "down"
        self.rep_frames = 0
        self.fault_counts.clear()
        self.hard_faults.clear()

    def complete_set(self) -> None:
        if self.current_set >= self.total_sets:
            self.finished = True
            self.set_status("Workout complete!", 3600.0)
            return

        self.next_set = self.current_set + 1
        self.rest_until = time.monotonic() + self.rest_seconds
        self.set_status(
            f"Set {self.current_set} complete. Rest before set {self.next_set}.",
            max(1.0, float(self.rest_seconds)),
        )

    def update_rest(self) -> bool:
        if self.rest_until is None:
            return False

        if time.monotonic() < self.rest_until:
            return True

        self.current_set = self.next_set or (self.current_set + 1)
        self.next_set = None
        self.rest_until = None
        self.valid_reps = 0
        self.invalid_attempts = 0
        self.phase = "down"
        self.smoothing.clear()
        self.set_status(f"Start set {self.current_set}.", 1.5)
        return False

    def rest_remaining(self) -> int:
        if self.rest_until is None:
            return 0
        return max(0, int(math.ceil(self.rest_until - time.monotonic())))

    def live_feedback(self, current_issues: Sequence[str], default: str) -> str:
        if time.monotonic() < self.status_until:
            return self.status_message
        if current_issues:
            return current_issues[0]
        return default

    # -------------------------- top-level analysis --------------------------

    def analyze(self, landmarks) -> Tuple[str, List[str], Dict[str, float]]:
        if self.finished:
            return "Workout complete!", [], self.metrics

        if self.update_rest():
            return f"Rest: {self.rest_remaining()} seconds", [], self.metrics

        if self.exercise == "curl":
            return self.analyze_curl(landmarks)
        return self.analyze_lateral_raise(landmarks)

    # -------------------------- dumbbell curls --------------------------

    def analyze_curl(self, lm) -> Tuple[str, List[str], Dict[str, float]]:
        left_elbow = self.smooth(
            "curl_left_elbow",
            angle_2d(lm[LEFT_SHOULDER], lm[LEFT_ELBOW], lm[LEFT_WRIST]),
        )
        right_elbow = self.smooth(
            "curl_right_elbow",
            angle_2d(lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW], lm[RIGHT_WRIST]),
        )
        avg_elbow = (left_elbow + right_elbow) / 2.0

        left_upper_arm = self.smooth(
            "curl_left_upper_arm",
            angle_2d(lm[LEFT_HIP], lm[LEFT_SHOULDER], lm[LEFT_ELBOW]),
        )
        right_upper_arm = self.smooth(
            "curl_right_upper_arm",
            angle_2d(lm[RIGHT_HIP], lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW]),
        )

        lean = self.smooth("curl_torso_lean", torso_lean_ratio(lm))
        symmetry = abs(left_elbow - right_elbow)

        upper_arm_left_len = max(
            distance_2d(lm[LEFT_SHOULDER], lm[LEFT_ELBOW]), 1e-6
        )
        upper_arm_right_len = max(
            distance_2d(lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW]), 1e-6
        )

        left_wrist_shoulder_ratio = (
            distance_2d(lm[LEFT_WRIST], lm[LEFT_SHOULDER]) / upper_arm_left_len
        )
        right_wrist_shoulder_ratio = (
            distance_2d(lm[RIGHT_WRIST], lm[RIGHT_SHOULDER]) / upper_arm_right_len
        )

        issues: List[str] = []

        if max(left_upper_arm, right_upper_arm) > CURL_MAX_UPPER_ARM_ANGLE:
            issues.append("Keep your elbows close to your sides")
        if lean > MAX_TORSO_LEAN_RATIO:
            issues.append("Keep your torso upright; avoid swinging")
        if symmetry > CURL_MAX_SYMMETRY_DIFF:
            issues.append("Move both arms more evenly")

        self.metrics = {
            "left_elbow": left_elbow,
            "right_elbow": right_elbow,
            "left_upper_arm": left_upper_arm,
            "right_upper_arm": right_upper_arm,
            "torso_lean": lean,
        }

        if self.phase == "down":
            if avg_elbow < CURL_BEGIN_MOVEMENT:
                self.begin_rep()
                self.phase = "up"
            default = "Curl the weights upward."

        elif self.phase == "up":
            self.record_faults(issues)

            if left_elbow <= CURL_TOP_FLEXION and right_elbow <= CURL_TOP_FLEXION:
                if (
                    left_wrist_shoulder_ratio > CURL_MAX_WRIST_SHOULDER_RATIO
                    or right_wrist_shoulder_ratio > CURL_MAX_WRIST_SHOULDER_RATIO
                ):
                    self.hard_faults.add("Bring the wrists closer to the shoulders")

                self.phase = "returning"
                self.set_status("Top reached - lower the weights with control.", 0.8)

            elif avg_elbow >= CURL_START_EXTENSION:
                self.finish_attempt("Curl higher to complete the full range")

            default = "Curl higher until the forearms are close to the upper arms."

        else:  # returning
            self.record_faults(issues)
            if left_elbow >= CURL_START_EXTENSION and right_elbow >= CURL_START_EXTENSION:
                self.finish_attempt()
            default = "Lower the weights until your arms are nearly straight."

        return self.live_feedback(issues, default), issues, self.metrics

    # -------------------------- lateral raises --------------------------

    def analyze_lateral_raise(self, lm) -> Tuple[str, List[str], Dict[str, float]]:
        left_shoulder_angle = self.smooth(
            "lat_left_shoulder",
            angle_2d(lm[LEFT_HIP], lm[LEFT_SHOULDER], lm[LEFT_ELBOW]),
        )
        right_shoulder_angle = self.smooth(
            "lat_right_shoulder",
            angle_2d(lm[RIGHT_HIP], lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW]),
        )
        avg_shoulder_angle = (left_shoulder_angle + right_shoulder_angle) / 2.0

        left_elbow = self.smooth(
            "lat_left_elbow",
            angle_2d(lm[LEFT_SHOULDER], lm[LEFT_ELBOW], lm[LEFT_WRIST]),
        )
        right_elbow = self.smooth(
            "lat_right_elbow",
            angle_2d(lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW], lm[RIGHT_WRIST]),
        )

        lean = self.smooth("lat_torso_lean", torso_lean_ratio(lm))
        symmetry = abs(left_shoulder_angle - right_shoulder_angle)

        shoulder_width = max(
            distance_2d(lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]), 1e-6
        )
        left_wrist_elbow_height = (
            abs(lm[LEFT_WRIST].y - lm[LEFT_ELBOW].y) / shoulder_width
        )
        right_wrist_elbow_height = (
            abs(lm[RIGHT_WRIST].y - lm[RIGHT_ELBOW].y) / shoulder_width
        )

        issues: List[str] = []

        if min(left_elbow, right_elbow) < LATERAL_MIN_ELBOW_ANGLE:
            issues.append("Keep only a slight bend in the elbows")
        if lean > MAX_TORSO_LEAN_RATIO:
            issues.append("Keep your torso upright; avoid leaning")
        if symmetry > LATERAL_MAX_SYMMETRY_DIFF:
            issues.append("Raise both arms at the same height")
        if max(left_shoulder_angle, right_shoulder_angle) > LATERAL_TOO_HIGH:
            issues.append("Do not raise the arms much above shoulder height")

        if avg_shoulder_angle >= 60.0 and (
            left_wrist_elbow_height > LATERAL_MAX_WRIST_ELBOW_HEIGHT
            or right_wrist_elbow_height > LATERAL_MAX_WRIST_ELBOW_HEIGHT
        ):
            issues.append("Keep the wrists roughly level with the elbows")

        self.metrics = {
            "left_shoulder": left_shoulder_angle,
            "right_shoulder": right_shoulder_angle,
            "left_elbow": left_elbow,
            "right_elbow": right_elbow,
            "torso_lean": lean,
        }

        if self.phase == "down":
            if avg_shoulder_angle > LATERAL_BEGIN_MOVEMENT:
                self.begin_rep()
                self.phase = "up"
            default = "Raise both arms out to the sides."

        elif self.phase == "up":
            self.record_faults(issues)

            if (
                avg_shoulder_angle >= LATERAL_TOP_MIN
                and min(left_shoulder_angle, right_shoulder_angle) >= 65.0
            ):
                self.phase = "returning"
                self.set_status("Shoulder height reached - lower with control.", 0.8)

            elif avg_shoulder_angle <= LATERAL_START_ANGLE:
                self.finish_attempt("Raise the arms to about shoulder height")

            default = "Raise the elbows until the arms are near shoulder height."

        else:  # returning
            self.record_faults(issues)
            if (
                left_shoulder_angle <= LATERAL_START_ANGLE
                and right_shoulder_angle <= LATERAL_START_ANGLE
            ):
                self.finish_attempt()
            default = "Lower both arms back to your sides."

        return self.live_feedback(issues, default), issues, self.metrics


# -----------------------------------------------------------------------------
# Optional skeleton drawing
# -----------------------------------------------------------------------------


def draw_upper_body(frame: np.ndarray, landmarks, issues: Sequence[str]) -> None:
    """Draw only the upper-body joints used by the tracker."""
    height, width = frame.shape[:2]
    line_color = (0, 180, 0) if not issues else (0, 165, 255)

    for start_idx, end_idx in UPPER_BODY_CONNECTIONS:
        a = landmarks[start_idx]
        b = landmarks[end_idx]

        if not landmark_is_visible(a) or not landmark_is_visible(b):
            continue

        p1 = (int(a.x * width), int(a.y * height))
        p2 = (int(b.x * width), int(b.y * height))
        cv2.line(frame, p1, p2, line_color, 3)

    for idx in REQUIRED_UPPER_BODY:
        p = landmarks[idx]
        if not landmark_is_visible(p):
            continue

        center = (int(p.x * width), int(p.y * height))
        cv2.circle(frame, center, 5, (255, 255, 255), -1)
        cv2.circle(frame, center, 7, line_color, 2)


# -----------------------------------------------------------------------------
# Model helper
# -----------------------------------------------------------------------------


def ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# -----------------------------------------------------------------------------
# UI-facing engine
# -----------------------------------------------------------------------------


class PoseTrackerEngine:
    """
    Main class that the UI should use.

    The UI is responsible for:
      - exercise selection controls
      - reps / sets / rest input fields
      - Start/Stop buttons
      - opening the webcam
      - showing the returned frame
      - displaying values from the returned status dictionary
      - saving get_workout_result() when the workout finishes

    This class is responsible for:
      - MediaPipe pose detection
      - joint-angle calculations
      - form feedback
      - rep counting
      - set/rest logic
      - correctness score
    """

    def __init__(
        self,
        exercise: str,
        target_reps: int,
        total_sets: int,
        rest_seconds: int,
    ) -> None:
        self.tracker = WorkoutTracker(
            exercise=exercise,
            target_reps=target_reps,
            total_sets=total_sets,
            rest_seconds=rest_seconds,
        )

        model_path = ensure_model()

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55,
            min_tracking_confidence=0.55,
            output_segmentation_masks=False,
        )

        self.landmarker = PoseLandmarker.create_from_options(options)
        self.start_time = time.monotonic()
        self.last_timestamp_ms = -1
        self.closed = False

    def process_frame(
        self,
        frame: np.ndarray,
        draw_skeleton: bool = True,
        mirror_output: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        Process one OpenCV BGR webcam frame.

        Returns:
            annotated_frame, status

        The UI can put annotated_frame into its video widget and use status
        to update labels, progress bars, score fields, etc.
        """
        if self.closed:
            raise RuntimeError("PoseTrackerEngine has already been closed")

        if frame is None:
            raise ValueError("frame cannot be None")

        working_frame = frame.copy()

        rgb_frame = cv2.cvtColor(working_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((time.monotonic() - self.start_time) * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        feedback = "No person detected"
        pose_detected = False
        current_issues: List[str] = []

        resting = (
            self.tracker.rest_until is not None
            and time.monotonic() < self.tracker.rest_until
        )

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

            if upper_body_visible(landmarks):
                pose_detected = True

                if not resting and not self.tracker.finished:
                    feedback, current_issues, _ = self.tracker.analyze(landmarks)
                else:
                    if self.tracker.update_rest():
                        feedback = f"Rest: {self.tracker.rest_remaining()} seconds"
                    else:
                        feedback = self.tracker.status_message

                if draw_skeleton:
                    draw_upper_body(working_frame, landmarks, current_issues)
            else:
                if self.tracker.update_rest():
                    feedback = f"Rest: {self.tracker.rest_remaining()} seconds"
                else:
                    feedback = "Upper body not fully visible"
        else:
            if self.tracker.update_rest():
                feedback = f"Rest: {self.tracker.rest_remaining()} seconds"

        if mirror_output:
            working_frame = cv2.flip(working_frame, 1)

        status = self.get_status(
            feedback=feedback,
            pose_detected=pose_detected,
            issues=current_issues,
        )

        return working_frame, status

    def get_status(
        self,
        feedback: Optional[str] = None,
        pose_detected: bool = False,
        issues: Optional[Sequence[str]] = None,
    ) -> Dict[str, object]:
        """Return values that a UI can display directly."""
        return {
            "exercise": self.tracker.exercise,
            "current_set": self.tracker.current_set,
            "total_sets": self.tracker.total_sets,
            "valid_reps": self.tracker.valid_reps,
            "target_reps": self.tracker.target_reps,
            "invalid_attempts": self.tracker.invalid_attempts,
            "total_valid_reps": self.tracker.total_valid_reps,
            "total_invalid_attempts": self.tracker.total_invalid_attempts,
            "total_attempts": (
                self.tracker.total_valid_reps + self.tracker.total_invalid_attempts
            ),
            "correctness_score": self.tracker.correctness_score(),
            "phase": self.tracker.phase,
            "resting": self.tracker.rest_until is not None,
            "rest_remaining": self.tracker.rest_remaining(),
            "finished": self.tracker.finished,
            "pose_detected": pose_detected,
            "feedback": feedback or self.tracker.status_message,
            "issues": list(issues or []),
            "metrics": dict(self.tracker.metrics),
        }

    def get_workout_result(self) -> Dict[str, object]:
        """
        Return the compact result that can be passed to workout-history code.

        No database/storage work is done here.
        """
        return {
            "exercise": self.tracker.exercise,
            "sets": self.tracker.total_sets,
            "reps_per_set": self.tracker.target_reps,
            "planned_reps": self.tracker.target_reps * self.tracker.total_sets,
            "correct_reps": self.tracker.total_valid_reps,
            "invalid_attempts": self.tracker.total_invalid_attempts,
            "total_attempts": (
                self.tracker.total_valid_reps + self.tracker.total_invalid_attempts
            ),
            "correctness_score": self.tracker.correctness_score(),
            "completed": self.tracker.finished,
        }

    def close(self) -> None:
        """Release the MediaPipe model when the UI ends the workout/app."""
        if not self.closed:
            self.landmarker.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
