import cv2
import numpy as np
from pupil_apriltags import Detector

from .weights import TAG_WEIGHTS


# Create AprilTag detector
detector = Detector(
    families="tag36h11",
    nthreads=2,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25,
    debug=0
)


def detect_weight(frame):
    """
    Looks for a valid AprilTag in one camera frame.

    Returns:
        None if no valid weight tag is found.

        Otherwise:
        {
            "tag_id": int,
            "weight": int
        }
    """

    # Convert webcam image to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect AprilTags
    tags = detector.detect(
        gray,
        estimate_tag_pose=False
    )

    for tag in tags:

        tag_id = tag.tag_id

        # Check if this tag represents one of our weights
        if tag_id in TAG_WEIGHTS:

            return {
                "tag_id": tag_id,
                "weight": TAG_WEIGHTS[tag_id]
            }

    return None


def draw_tags(frame):
    """
    Draws detected AprilTags onto a frame.
    Useful during the weight-selection screen.
    """

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    tags = detector.detect(
        gray,
        estimate_tag_pose=False
    )

    for tag in tags:

        tag_id = tag.tag_id

        # Convert corner positions into integer coordinates
        corners = np.array(
            tag.corners,
            dtype=np.int32
        )

        # Draw green box around tag
        cv2.polylines(
            frame,
            [corners],
            True,
            (0, 255, 0),
            2
        )

        # Center of tag
        center = (
            int(tag.center[0]),
            int(tag.center[1])
        )

        # Check whether tag corresponds to a weight
        weight = TAG_WEIGHTS.get(tag_id)

        if weight is not None:
            text = f"{weight} lb"
        else:
            text = f"Unknown Tag {tag_id}"

        # Display detected weight
        cv2.putText(
            frame,
            text,
            (center[0] - 40, center[1] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    return frame