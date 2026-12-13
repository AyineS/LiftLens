"""
Standalone upper-body exercise tracker for:
1. Dumbbell curls
2. Dumbbell lateral raises

Features:
- MediaPipe Pose Landmarker + OpenCV webcam input
- Only uses upper-body landmarks needed by the exercises
- Lets the user choose exercise, reps, sets, and rest duration
- Counts only reps that satisfy the configured form criteria
- Gives live posture feedback
- Handles frames where no person / incomplete upper body is detected
- Uses short rolling averages to reduce landmark jitter

Install:
    python -m pip install mediapipe opencv-python numpy

Run:
    python pose_workout_tracker.py

The MediaPipe Pose Landmarker Full model is downloaded automatically on first run
into a local "models" folder.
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

# MediaPipe Pose landmark indexes we actually use.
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
# Tune these after testing with your teammates and camera setup.
# -----------------------------------------------------------------------------

# Dumbbell curl thresholds
CURL_START_EXTENSION = 150.0       # elbows should be close to straight at bottom
CURL_BEGIN_MOVEMENT = 135.0        # movement below this angle begins a rep
CURL_TOP_FLEXION = 70.0            # both elbows should reach <= this at top
CURL_MAX_UPPER_ARM_ANGLE = 35.0    # elbow should stay near torso
CURL_MAX_SYMMETRY_DIFF = 30.0      # left/right elbow-angle difference
CURL_MAX_WRIST_SHOULDER_RATIO = 1.20

# Lateral raise thresholds
LATERAL_START_ANGLE = 25.0         # arm near side at start/end
LATERAL_BEGIN_MOVEMENT = 35.0
LATERAL_TOP_MIN = 75.0             # arm should reach roughly shoulder height
LATERAL_TOO_HIGH = 110.0           # avoid significantly raising past shoulder level
LATERAL_MIN_ELBOW_ANGLE = 145.0    # allow a small elbow bend
LATERAL_MAX_SYMMETRY_DIFF = 18.0
LATERAL_MAX_WRIST_ELBOW_HEIGHT = 0.20  # normalized by shoulder width

# Shared thresholds
MAX_TORSO_LEAN_RATIO = 0.25         # horizontal torso offset / torso length
FAULT_FRAME_RATIO = 0.35            # issue must persist for 35% of rep to invalidate it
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
    """Return angle ABC in degrees using normalized image coordinates."""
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
    """
    Approximate side-to-side torso lean from a front-facing camera.
    Ratio is horizontal shoulder/hip-center shift divided by torso length.
    """
    shoulder_mid = midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip_mid = midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    torso_length = float(np.linalg.norm(shoulder_mid - hip_mid))
    if torso_length < 1e-8:
        return 0.0
    return abs(float(shoulder_mid[0] - hip_mid[0])) / torso_length


# -----------------------------------------------------------------------------
# Exercise tracker
# -----------------------------------------------------------------------------


class WorkoutTracker:
    def __init__(
        self,
        exercise: str,
        target_reps: int,
        total_sets: int,
        rest_seconds: int,
    ) -> None:
        self.exercise = exercise
        self.target_reps = target_reps
        self.total_sets = total_sets
        self.rest_seconds = rest_seconds

        self.current_set = 1
        self.valid_reps = 0
        self.invalid_attempts = 0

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
            self.set_status(f"Rep not counted: {faults[0]}", 2.0)
        else:
            self.valid_reps += 1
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
        """Return True while the workout should stay in rest mode."""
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
            return "Workout complete! Press Q to exit.", [], self.metrics

        if self.update_rest():
            return (
                f"Rest: {self.rest_remaining()} seconds",
                [],
                self.metrics,
            )

        if self.exercise == "curl":
            return self.analyze_curl(landmarks)
        return self.analyze_lateral_raise(landmarks)

    # -------------------------- dumbbell curl --------------------------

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
            "Left elbow": left_elbow,
            "Right elbow": right_elbow,
            "Left upper arm": left_upper_arm,
            "Right upper arm": right_upper_arm,
            "Torso lean": lean,
        }

        if self.phase == "down":
            if avg_elbow < CURL_BEGIN_MOVEMENT:
                self.begin_rep()
                self.phase = "up"
            default = "Curl the weights upward."

        elif self.phase == "up":
            self.record_faults(issues)

            # The user's wrist-to-shoulder idea is checked at the top of the curl.
            if left_elbow <= CURL_TOP_FLEXION and right_elbow <= CURL_TOP_FLEXION:
                if (
                    left_wrist_shoulder_ratio > CURL_MAX_WRIST_SHOULDER_RATIO
                    or right_wrist_shoulder_ratio > CURL_MAX_WRIST_SHOULDER_RATIO
                ):
                    self.hard_faults.add("Bring the wrists closer to the shoulders")
                self.phase = "returning"
                self.set_status("Top reached - lower the weights with control.", 0.8)

            elif avg_elbow >= CURL_START_EXTENSION:
                # User started moving but returned to the bottom without reaching top.
                self.finish_attempt("Curl higher to complete the full range")

            default = "Curl higher until the forearms are close to the upper arms."

        else:  # returning
            self.record_faults(issues)
            if left_elbow >= CURL_START_EXTENSION and right_elbow >= CURL_START_EXTENSION:
                self.finish_attempt()
            default = "Lower the weights until your arms are nearly straight."

        return self.live_feedback(issues, default), issues, self.metrics

    # -------------------------- lateral raise --------------------------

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
        left_wrist_elbow_height = abs(lm[LEFT_WRIST].y - lm[LEFT_ELBOW].y) / shoulder_width
        right_wrist_elbow_height = abs(lm[RIGHT_WRIST].y - lm[RIGHT_ELBOW].y) / shoulder_width

        issues: List[str] = []
        if min(left_elbow, right_elbow) < LATERAL_MIN_ELBOW_ANGLE:
            issues.append("Keep only a slight bend in the elbows")
        if lean > MAX_TORSO_LEAN_RATIO:
            issues.append("Keep your torso upright; avoid leaning")
        if symmetry > LATERAL_MAX_SYMMETRY_DIFF:
            issues.append("Raise both arms at the same height")
        if max(left_shoulder_angle, right_shoulder_angle) > LATERAL_TOO_HIGH:
            issues.append("Do not raise the arms much above shoulder height")

        # Wrist/elbow level is most meaningful once the arms are well away from the body.
        if avg_shoulder_angle >= 60.0 and (
            left_wrist_elbow_height > LATERAL_MAX_WRIST_ELBOW_HEIGHT
            or right_wrist_elbow_height > LATERAL_MAX_WRIST_ELBOW_HEIGHT
        ):
            issues.append("Keep the wrists roughly level with the elbows")

        self.metrics = {
            "Left shoulder": left_shoulder_angle,
            "Right shoulder": right_shoulder_angle,
            "Left elbow": left_elbow,
            "Right elbow": right_elbow,
            "Torso lean": lean,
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
# Drawing / UI helpers
# -----------------------------------------------------------------------------


def draw_upper_body(frame: np.ndarray, landmarks, issues: Sequence[str]) -> None:
    """Draw only the upper-body landmarks that this project uses."""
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


def put_text(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float = 0.65,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> None:
    """Draw HUD text exactly once, with no outline or shadow pass."""
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_8,
    )


def draw_panel(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    opacity: float = 1.0,
) -> None:
    """Draw a fully opaque HUD panel so nothing underneath can show through.

    The opacity argument is kept only so older calls still work, but the panel
    is intentionally always opaque.
    """
    cv2.rectangle(frame, (x1, y1), (x2, y2), (28, 28, 28), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (110, 110, 110), 1)


def put_wrapped_text(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    max_width: int,
    scale: float = 0.58,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    line_height: int = 25,
) -> int:
    """Draw wrapped text and return the y position after the final line."""
    words = text.split()
    lines: List[str] = []
    current = ""

    for word in words:
        candidate = word if not current else f"{current} {word}"
        text_width = cv2.getTextSize(
            candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )[0][0]
        if text_width <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word

    if current:
        lines.append(current)

    for line in lines:
        put_text(frame, line, x, y, scale, color, thickness)
        y += line_height

    return y


def draw_dashboard(
    frame: np.ndarray,
    tracker: WorkoutTracker,
    feedback: str,
    pose_detected: bool,
) -> None:
    exercise_name = (
        "Dumbbell Curls" if tracker.exercise == "curl" else "Lateral Raises"
    )

    height, width = frame.shape[:2]

    # Left panel: workout status and feedback. Keeping this separate from the
    # measurements prevents the two groups of text from overlapping.
    left_x1, left_y1 = 10, 10
    left_x2 = min(520, width - 10)
    left_y2 = 210
    draw_panel(frame, left_x1, left_y1, left_x2, left_y2)

    text_x = left_x1 + 15
    put_text(frame, exercise_name, text_x, 38, 0.75, (255, 255, 255), 2)
    put_text(
        frame,
        f"Set: {tracker.current_set}/{tracker.total_sets}",
        text_x,
        70,
        0.60,
        (255, 255, 255),
        2,
    )
    put_text(
        frame,
        f"Valid reps: {tracker.valid_reps}/{tracker.target_reps}",
        text_x,
        98,
        0.60,
        (255, 255, 255),
        2,
    )
    put_text(
        frame,
        f"Invalid attempts: {tracker.invalid_attempts}",
        text_x,
        126,
        0.56,
        (220, 220, 220),
        1,
    )

    feedback_y = 160
    if tracker.rest_until is not None:
        status_text = f"REST: {tracker.rest_remaining()} s"
        status_color = (0, 255, 255)
    elif tracker.finished:
        status_text = "WORKOUT COMPLETE"
        status_color = (0, 255, 0)
    elif not pose_detected:
        status_text = "No complete upper body detected - step into view"
        status_color = (0, 165, 255)
    else:
        status_text = feedback
        status_color = (0, 255, 0)

    put_wrapped_text(
        frame,
        status_text,
        text_x,
        feedback_y,
        max_width=max(100, left_x2 - text_x - 15),
        scale=0.55,
        color=status_color,
        thickness=2,
        line_height=24,
    )

    # Right panel: live joint measurements used for debugging and calibration.
    # A dedicated dark panel makes the values readable even against white walls.
    metric_panel_width = min(350, max(260, width // 3))
    metric_x1 = max(10, width - metric_panel_width - 10)
    metric_y1 = 10
    metric_x2 = width - 10
    metric_y2 = 190
    draw_panel(frame, metric_x1, metric_y1, metric_x2, metric_y2)

    metric_text_x = metric_x1 + 15
    put_text(
        frame,
        "Live joint measurements",
        metric_text_x,
        38,
        0.58,
        (255, 255, 255),
        2,
    )

    y = 68
    if tracker.metrics:
        for name, value in list(tracker.metrics.items())[:5]:
            if "lean" in name.lower():
                text = f"{name}: {value:.2f}"
            else:
                text = f"{name}: {value:.0f} deg"
            put_text(
                frame,
                text,
                metric_text_x,
                y,
                0.52,
                (245, 245, 245),
                1,
            )
            y += 25
    else:
        put_text(
            frame,
            "Waiting for pose data...",
            metric_text_x,
            y,
            0.50,
            (200, 200, 200),
            1,
        )

    # Small quit hint gets its own background instead of sitting directly on video.
    quit_y1 = max(0, height - 45)
    draw_panel(frame, 10, quit_y1, 115, height - 10, opacity=0.68)
    put_text(frame, "Q = quit", 22, height - 20, 0.48, (230, 230, 230), 1)


# -----------------------------------------------------------------------------
# Input and model helpers
# -----------------------------------------------------------------------------


def ensure_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("\nMediaPipe pose model not found.")
    print("Downloading Pose Landmarker Full model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Could not download the MediaPipe model automatically.\n"
            f"Download it manually from:\n{MODEL_URL}\n"
            f"and save it as:\n{MODEL_PATH}\n"
        ) from exc

    print(f"Model saved to: {MODEL_PATH}\n")
    return MODEL_PATH


def read_positive_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("Please enter a whole number greater than 0.")


def read_nonnegative_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        print("Please enter a whole number 0 or greater.")


def choose_exercise() -> str:
    print("\nChoose an exercise:")
    print("1. Dumbbell curls")
    print("2. Lateral raises")

    while True:
        choice = input("Enter 1 or 2: ").strip()
        if choice == "1":
            return "curl"
        if choice == "2":
            return "lateral_raise"
        print("Please enter 1 or 2.")


# -----------------------------------------------------------------------------
# Main program
# -----------------------------------------------------------------------------


def main() -> None:
    print("=" * 58)
    print("Upper-Body Dumbbell Exercise Tracker")
    print("=" * 58)

    exercise = choose_exercise()
    reps = read_positive_int("Repetitions per set: ")
    sets = read_positive_int("Number of sets: ")
    rest_seconds = read_nonnegative_int("Rest interval in seconds: ")

    model_path = ensure_model()

    tracker = WorkoutTracker(
        exercise=exercise,
        target_reps=reps,
        total_sets=sets,
        rest_seconds=rest_seconds,
    )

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

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Try changing VideoCapture(0) to 1.")

    # Optional webcam settings. Cameras that do not support these simply ignore them.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nCamera started.")
    print("Stand far enough back that shoulders, elbows, wrists, and hips are visible.")
    print("Face the camera as directly as possible.")
    print("Press Q in the camera window to quit.\n")

    start_time = time.monotonic()
    last_timestamp_ms = -1

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Warning: webcam frame could not be read.")
                    time.sleep(0.05)
                    continue

                # Detection uses the original (non-mirrored) frame.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int((time.monotonic() - start_time) * 1000)
                # MediaPipe VIDEO mode requires monotonically increasing timestamps.
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                feedback = ""
                pose_detected = False
                current_issues: List[str] = []

                # During rest we do not need to evaluate exercise form.
                resting = tracker.rest_until is not None and time.monotonic() < tracker.rest_until

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]

                    if upper_body_visible(landmarks):
                        pose_detected = True

                        if not resting and not tracker.finished:
                            feedback, current_issues, _ = tracker.analyze(landmarks)
                        else:
                            # Still update the rest timer / set transition.
                            if tracker.update_rest():
                                feedback = f"Rest: {tracker.rest_remaining()} seconds"
                            else:
                                feedback = tracker.status_message

                        draw_upper_body(frame, landmarks, current_issues)
                    else:
                        # No crash: simply pause counting until landmarks return.
                        if tracker.update_rest():
                            feedback = f"Rest: {tracker.rest_remaining()} seconds"
                        else:
                            feedback = "Upper body not fully visible"
                else:
                    # No person detected. Keep the application alive and do not index landmarks.
                    if tracker.update_rest():
                        feedback = f"Rest: {tracker.rest_remaining()} seconds"
                    else:
                        feedback = "No person detected"

                # Mirror only the final display so it behaves naturally like a webcam mirror.
                display = cv2.flip(frame, 1)
                draw_dashboard(display, tracker, feedback, pose_detected)

                cv2.imshow("Upper-Body Exercise Tracker", display)

                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
