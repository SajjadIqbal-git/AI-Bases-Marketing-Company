"""Gesture, blink and expression scheduling for the cartoon character (pure functions).

Scenes are turned into *beats* (when the headline lands, when each bullet appears) and every beat gets a
gesture: a hello wave at the start, pointing at the text panel when a new headline appears, counting on
fingers as bullets pop in, a thumbs-up on proof points, open-palm "explain" gestures while talking, and an
open welcoming gesture on the call to action. Each arm carries at most one gesture at a time; poses blend
in and out with smooth easing so the rig never snaps.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from video.animated.character import ArmPose, idle_arm, lerp_arm

RAMP_IN = 0.32
RAMP_OUT = 0.36

KINDS = ("wave", "point", "explain", "present", "count", "thumbs_up", "welcome")


@dataclass(frozen=True)
class SceneBeat:
    start: float
    duration: float
    layout: str
    bullet_times: tuple[float, ...] = ()  # absolute seconds when each bullet appears
    headline_at: float = 0.35  # seconds after scene start when the headline lands


@dataclass(frozen=True)
class GestureEvent:
    start: float
    end: float
    arm: str  # "near" (panel side) | "far" | "both"
    kind: str
    count: int = 0
    steps: tuple[float, ...] = ()  # count gesture: times at which one more finger goes up

    def count_at(self, t: float) -> int:
        if not self.steps:
            return self.count
        return max(1, min(3, sum(1 for s in self.steps if t >= s - 0.04)))

    def arms(self) -> tuple[str, ...]:
        return ("near", "far") if self.arm == "both" else (self.arm,)


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def schedule_gestures(beats: list[SceneBeat], *, speech: list[tuple[float, float]] | None = None, seed: int = 7) -> list[GestureEvent]:
    """Choose gestures per scene beat. Deterministic for a given input + seed."""
    rng = random.Random(seed)
    ev: list[GestureEvent] = []
    speech = speech or []
    flavour = 0
    for i, b in enumerate(beats):
        s, e = b.start, b.start + b.duration
        hl = s + b.headline_at
        if b.layout == "cta":
            ev.append(GestureEvent(s + 0.15, min(e, s + 1.4), "near", "point"))
            ev.append(GestureEvent(s + 1.3 if b.duration > 2.6 else s + 0.2, e - 0.15, "both", "welcome"))
            continue
        if i == 0:
            wave_end = min(e - 0.2, s + 2.3)
            ev.append(GestureEvent(s + 0.25, wave_end, "far", "wave"))
            if e - wave_end > 1.3:
                ev.append(GestureEvent(wave_end + 0.05, min(e - 0.1, wave_end + 1.6), "near", "point"))
            else:
                ev.append(GestureEvent(hl, min(e - 0.15, hl + 1.5), "near", "point"))
            continue
        point_end = min(e - 0.2, hl + 1.35)
        ev.append(GestureEvent(max(s + 0.05, hl - 0.2), point_end, "near", "point"))
        if b.bullet_times:
            times = list(b.bullet_times)
            last = max(times[-1] + 0.6, min(e - 0.2, times[-1] + 1.4))
            ev.append(GestureEvent(times[0] - 0.3, last, "far", "count", count=1, steps=tuple(times[:3])))
            if e - last > 1.0:
                ev.append(GestureEvent(last + 0.05, e - 0.2, "near", "thumbs_up"))
            continue
        if b.layout == "stat":
            ev.append(GestureEvent(point_end + 0.05, e - 0.2, "far", "thumbs_up"))
            continue
        # spotlight / statement / hook: talk with the hands, alternating flavours for variety
        rest = (point_end + 0.1, e - 0.2)
        if rest[1] - rest[0] < 0.8:
            continue
        choice = ("explain", "present", "thumbs_up", "explain")[flavour % 4]
        flavour += 1
        if choice == "explain":
            ev.append(GestureEvent(rest[0], rest[1], "far" if rng.random() < 0.6 else "both", "explain"))
        elif choice == "present":
            ev.append(GestureEvent(rest[0], rest[1], "near", "present"))
            if rest[1] - rest[0] > 2.0:
                ev.append(GestureEvent(rest[0] + 0.6, rest[1] - 0.2, "far", "explain"))
        else:
            mid = rest[0] + (rest[1] - rest[0]) * 0.5
            ev.append(GestureEvent(rest[0], mid, "far", "explain"))
            ev.append(GestureEvent(mid + 0.05, rest[1], "far", "thumbs_up"))
    return _resolve_overlaps(ev)


def _resolve_overlaps(events: list[GestureEvent]) -> list[GestureEvent]:
    """Per arm, a later gesture trims the one before it (keeps at least a short hold)."""
    out: list[GestureEvent] = []
    last_end = {"near": -1.0, "far": -1.0}
    for g in sorted(events, key=lambda x: (x.start, x.arm)):
        start = max([g.start] + [last_end[a] + 0.02 for a in g.arms()])
        if g.end - start < 0.45:
            continue
        g2 = GestureEvent(start, g.end, g.arm, g.kind, g.count, g.steps)
        out.append(g2)
        for a in g.arms():
            last_end[a] = g.end
    return out


def gesture_pose(kind: str, t: float, *, count: int = 0, point: ArmPose | None = None) -> ArmPose:
    """Target pose (viewer-right convention) of a gesture at absolute time ``t``."""
    if kind == "wave":
        w = 2 * math.pi * 2.1
        return ArmPose(40.0, 166.0 + 6.0 * math.sin(w * t + 0.7), 182.0 + 17.0 * math.sin(w * t), "open")
    if kind == "point":
        base = point or ArmPose(100.0, 118.0, 120.0, "point")
        bob = 1.6 * math.sin(2 * math.pi * 1.3 * t)
        return ArmPose(base.upper + bob * 0.5, base.fore + bob, base.hand + bob, "point")
    if kind == "explain":
        b = math.sin(2 * math.pi * 0.95 * t)
        return ArmPose(15.0 + 3.0 * b, 128.0 + 9.0 * b, 152.0 + 7.0 * b, "open")
    if kind == "present":
        b = math.sin(2 * math.pi * 0.7 * t)
        # Open palm raised beside the shoulder (forearm angled up, not out at the desk props).
        return ArmPose(24.0 + 2.0 * b, 134.0 + 5.0 * b, 150.0 + 6.0 * b, "open")
    if kind == "count":
        shape = {1: "point", 2: "count2", 3: "count3"}.get(max(1, min(3, count)), "point")
        b = math.sin(2 * math.pi * 1.2 * t)
        return ArmPose(7.0 + b, 160.0 + 2.5 * b, 178.0 + 2.0 * b, shape)
    if kind == "thumbs_up":
        b = math.sin(2 * math.pi * 1.4 * t)
        return ArmPose(11.0, 156.0 + 2.0 * b, 178.0 + 4.0 * b, "thumb")
    if kind == "welcome":
        b = math.sin(2 * math.pi * 0.6 * t)
        return ArmPose(24.0 + 2.0 * b, 122.0 + 5.0 * b, 138.0 + 5.0 * b, "open")
    return idle_arm()


def idle_pose(t: float, *, side: int, talk: float = 0.0) -> ArmPose:
    """Resting hands on the desk with a slight breathing drift and small talking beats."""
    ph = 0.0 if side > 0 else 1.3
    b = math.sin(2 * math.pi * 0.22 * t + ph)
    return ArmPose(14.0 + 1.2 * b + 2.0 * talk, -62.0 + 2.0 * b + 6.0 * talk, -80.0 + 3.0 * b + 8.0 * talk, "relax")


def arm_pose_at(events: list[GestureEvent], arm: str, t: float, *, side: int, talk: float = 0.0,
                point: ArmPose | None = None) -> tuple[ArmPose, str | None]:
    """Blended pose for one arm at time t, plus the active gesture kind (if any)."""
    base = idle_pose(t, side=side, talk=talk)
    for g in events:
        if arm not in g.arms() or not (g.start <= t <= g.end):
            continue
        w = min(_smooth((t - g.start) / RAMP_IN), _smooth((g.end - t) / RAMP_OUT))
        return lerp_arm(base, gesture_pose(g.kind, t, count=g.count_at(t), point=point), w), g.kind
    return base, None


@dataclass
class FaceSchedule:
    blinks: list[float] = field(default_factory=list)
    emphasis: list[float] = field(default_factory=list)

    def lid(self, t: float) -> str:
        for b in self.blinks:
            dt = t - b
            if 0 <= dt < 0.04 or 0.12 <= dt < 0.18:
                return "half"
            if 0.04 <= dt < 0.12:
                return "closed"
        return "open"

    def brow(self, t: float) -> float:
        v = 0.0
        for e in self.emphasis:
            dt = t - e
            if -0.12 <= dt <= 0.75:
                v = max(v, _smooth((dt + 0.12) / 0.14) if dt < 0.02 else _smooth((0.75 - dt) / 0.35))
        return v

    def nod(self, t: float) -> float:
        v = 0.0
        for e in self.emphasis:
            dt = t - e
            if 0.0 <= dt <= 0.5:
                v = max(v, math.sin(math.pi * dt / 0.5))
        return v


def plan_face(total: float, emphasis: list[float], *, seed: int = 11) -> FaceSchedule:
    """Blinks at natural random intervals (2.2-4.8 s, with the odd quick double blink)."""
    rng = random.Random(seed)
    blinks: list[float] = []
    t = 0.9 + rng.uniform(0.0, 1.2)
    while t < total - 0.2:
        blinks.append(round(t, 3))
        if rng.random() < 0.15:
            blinks.append(round(t + 0.32, 3))
            t += 0.32
        t += rng.uniform(2.2, 4.8)
    return FaceSchedule(blinks=blinks, emphasis=list(emphasis))


__all__ = [
    "FaceSchedule",
    "GestureEvent",
    "KINDS",
    "SceneBeat",
    "arm_pose_at",
    "gesture_pose",
    "idle_pose",
    "plan_face",
    "schedule_gestures",
]
