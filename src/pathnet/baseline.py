"""What the model has to beat: paths computed from simple physics, with no learning.

The model only sees video. Every baseline that uses speed takes it from the recorded
GPS/motion-sensor poses, averaged over the last 0.2 s, so it knows something the model has
to work out from pixels. Both kinds are reported so the comparison is fair:

    straight_known_speed   goes straight at the measured speed (the headline baseline)
    straight_typical_speed goes straight at the average training speed: no speed input, like the model
    turn_known_speed       keeps the measured speed and turn rate (hardest to beat)

"Straight" means along the car's direction of travel, not the camera's axis: the camera is
turned by about half a degree, which is almost a metre sideways after 90 m.
"""

import numpy as np

from pathnet.labels import HORIZON_S, N_POINTS

TIMES = np.arange(1, N_POINTS + 1) * HORIZON_S / N_POINTS


def mounting_angles(near: np.ndarray, speed: np.ndarray, end_sideways: np.ndarray) -> tuple[float, float]:
    """(yaw, pitch) of the direction of travel in degrees, from moving, nearly straight frames."""
    straight = near[(speed > 5.0) & (np.abs(end_sideways) < 0.5)]
    if len(straight) == 0:
        raise ValueError("no straight driving to measure the camera angles from")
    yaw = np.median(np.arctan2(straight[:, 1], straight[:, 0]))
    pitch = np.median(np.arctan2(-straight[:, 2], straight[:, 0]))
    return float(np.degrees(yaw)), float(np.degrees(pitch))


def constant_motion(speed, yaw_rate, yaw_deg, pitch_deg) -> np.ndarray:
    """Paths (N x 30 x 2: forward, right) at a constant speed and turn rate."""
    speed, yaw_rate, yaw, pitch = np.broadcast_arrays(
        *(np.asarray(a, dtype=np.float64) for a in (speed, yaw_rate, np.radians(yaw_deg), np.radians(pitch_deg))))
    # Average heading up to time t is yaw + half the turn so far; the chord is the arc times sinc.
    half_turn = yaw_rate[..., None] * TIMES / 2
    chord = speed[..., None] * TIMES * np.sinc(half_turn / np.pi) * np.cos(pitch)[..., None]
    heading = yaw[..., None] + half_turn
    return np.stack([chord * np.cos(heading), chord * np.sin(heading)], axis=-1)


def baselines(speed, yaw_rate, yaw_deg, pitch_deg, typical_speed: float) -> dict[str, np.ndarray]:
    speed = np.asarray(speed, dtype=np.float64)
    still = np.zeros_like(speed)
    return {
        "straight_known_speed": constant_motion(speed, still, yaw_deg, pitch_deg),
        "straight_typical_speed": constant_motion(still + typical_speed, still, yaw_deg, pitch_deg),
        "turn_known_speed": constant_motion(speed, yaw_rate, yaw_deg, pitch_deg),
    }
