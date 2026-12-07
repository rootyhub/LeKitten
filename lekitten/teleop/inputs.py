"""Input sources: where driving commands come from.

The recorder only talks to an InputSource, so a new way of driving (a web page, a phone, a
remote visitor) is a new InputSource; safety, the arm, the recording and the review page stay
the same.

A Command can carry arm joints (leader arm, fake leader) or a floor target for the dot
(target_xy, in room meters; for a future "tap where the dot should go" web controller, turned
into joints by the aiming code). `trigger` is the laser trigger, 0 (closed) .. 100 (open), or
None if this input has no trigger.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

ARM_JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos")


@dataclass
class Command:
    joints: dict[str, float] | None = None       # the 5 arm joints, degrees
    target_xy: tuple[float, float] | None = None  # or: put the dot here (room meters)
    trigger: float | None = None                  # 0 closed .. 100 open


class InputSource(ABC):
    kind: str = "unknown"   # recorded with every episode, e.g. "leader_arm", "fake_leader", "web"

    def connect(self) -> None: ...

    @abstractmethod
    def read(self, now: float) -> Command: ...

    def go_to(self, pose: dict[str, float]) -> None:
        """Asked to move to a pose (the reset pose). A human-held leader ignores this."""

    def release(self, now: float) -> None:
        """Recording started; free to drive again."""

    def disconnect(self) -> None: ...


class LeaderArm(InputSource):
    """The SO-101 leader arm. Its gripper is the laser trigger."""
    kind = "leader_arm"

    def __init__(self, port: str, arm_id: str, trigger_open_is_high: bool = True):
        self.port, self.arm_id, self.open_high = port, arm_id, trigger_open_is_high
        self.dev = None

    def connect(self) -> None:
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        self.dev = SO101Leader(SO101LeaderConfig(port=self.port, id=self.arm_id, use_degrees=True))
        self.dev.connect(calibrate=False)

    def read(self, now: float) -> Command:
        a = self.dev.get_action()
        g = float(a["gripper.pos"])
        return Command(joints={j: float(a[j]) for j in ARM_JOINTS}, trigger=g if self.open_high else 100.0 - g)

    def disconnect(self) -> None:
        if self.dev is not None:
            self.dev.disconnect()
            self.dev = None


class FakeLeader(InputSource):
    """A scripted leader for sim tests: glides between known-good aiming poses and squeezes its
    trigger now and then. Goes to the reset pose when asked, like a person putting the leader back."""
    kind = "fake_leader"

    def __init__(self, poses: list[dict[str, float]], seed: int = 0, speed_deg_s: float = 40.0):
        self.poses, self.rng, self.speed = poses, np.random.default_rng(seed), speed_deg_s
        self.q = dict(poses[0])
        self.goal = dict(poses[0])
        self.trigger = 100.0
        self.next_squeeze = 3.0
        self.last = None
        self.parked = False

    def go_to(self, pose: dict[str, float]) -> None:
        self.goal, self.parked = dict(pose), True

    def read(self, now: float) -> Command:
        dt = 0.0 if self.last is None else min(0.2, now - self.last)
        self.last = now
        step = self.speed * dt
        done = True
        for j in ARM_JOINTS:
            d = self.goal[j] - self.q[j]
            self.q[j] += max(-step, min(step, d))
            done &= abs(d) < 0.5
        if done and not self.parked:
            self.goal = dict(self.poses[self.rng.integers(len(self.poses))])
        if self.parked:
            self.trigger = 100.0
            return Command(joints=dict(self.q), trigger=self.trigger)
        if now >= self.next_squeeze:   # close the trigger for ~1.5 s every few seconds
            self.trigger = 0.0 if self.trigger > 50 else 100.0
            self.next_squeeze = now + (1.5 if self.trigger < 50 else self.rng.uniform(4, 8))
        return Command(joints=dict(self.q), trigger=self.trigger)

    def release(self, now: float) -> None:
        """Recording started: start wandering again."""
        self.parked = False
        self.next_squeeze = now + self.rng.uniform(3, 6)


def max_gap(a: dict[str, float], b: dict[str, float]) -> tuple[float, str]:
    worst, name = 0.0, ""
    for j in ARM_JOINTS:
        g = abs(a[j] - b[j])
        if g > worst:
            worst, name = g, j
    return worst, name


def trigger_state(value: float | None, was_open: bool, on_above: float = 60.0, off_below: float = 40.0) -> bool:
    """Dead zone so the laser can't flicker: open above 60, closed below 40, unchanged in between."""
    if value is None or math.isnan(value):
        return was_open
    if value >= on_above:
        return True
    if value <= off_below:
        return False
    return was_open
