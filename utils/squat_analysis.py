
import numpy as np


def calculate_angle(a, b, c):
    """
    Calculate the angle between three body landmarks.
    b is the joint (knee).
    """

    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


def get_knee_angle(landmarks):

    import mediapipe as mp

    pose = mp.solutions.pose.PoseLandmark

    # Try left-side landmarks first
    left_ids = [
        pose.LEFT_HIP,
        pose.LEFT_KNEE,
        pose.LEFT_ANKLE
    ]

    right_ids = [
        pose.RIGHT_HIP,
        pose.RIGHT_KNEE,
        pose.RIGHT_ANKLE
    ]

    left = [landmarks.landmark[i.value] for i in left_ids]
    right = [landmarks.landmark[i.value] for i in right_ids]

    left_visibility = min(p.visibility for p in left)
    right_visibility = min(p.visibility for p in right)

    selected = left if left_visibility >= right_visibility else right
    visibility = max(left_visibility, right_visibility)

    if visibility < 0.5:
        return None

    return calculate_angle(
        selected[0],
        selected[1],
        selected[2]
    )


def update_squat_count(angle, state):

    if angle is None:
        return state["count"], state["position"]

    if angle < 100:
        state["position"] = "Down"

    elif angle > 160:
        if state["position"] == "Down":
            state["count"] += 1

        state["position"] = "Standing"

    return state["count"], state["position"]
