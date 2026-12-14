"""Choreography: what the on-screen character does in each scene of a 2D / 3D video (both renderers).

Everything is derived from the voice-locked scene timeline (``Studio3DTimeline.beats``):

* the environment of each scene (street / office / shop / airport), picked from the planner's visual
  description and narration;
* the camera shot;
* where the character stands and which way it faces (it steps aside and points at the printed invoice);
* the gestures, as :class:`video.animated.gestures.GestureEvent` (wave on the hook, point at the title or the
  invoice, count along the callouts, open-hand explaining, welcome on the call to action). No lip sync: the
  character "talks" with its body (``talk`` = smoothed voice loudness drives nods and small hand beats).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from video.animated.gestures import GestureEvent

ENVIRONMENTS = ("office", "street", "shop", "airport")

_ENV_WORDS: dict[str, tuple[str, ...]] = {
    "airport": ("airport", "plane", "planes", "flight", "flights", "travel", "terminal", "airline", "boarding",
                "runway", "aviation", "passenger", "passengers"),
    "street": ("street", "streets", "road", "roads", "traffic", "car", "cars", "drive", "driving", "highway",
               "downtown", "commute", "delivery", "vehicle", "vehicles", "taxi", "outdoor", "outdoors", "city"),
    "shop": ("shop", "shops", "store", "stores", "retail", "retailer", "cashier", "customer", "customers", "counter",
             "market", "boutique", "restaurant", "cafe", "checkout", "pos", "sale", "sales", "receipt", "receipts",
             "supermarket", "pharmacy", "showroom"),
    "office": ("office", "desk", "meeting", "laptop", "computer", "accountant", "accountants", "team", "boardroom",
               "workspace", "consultant", "advisor", "advisors", "finance", "report", "reports", "chart", "audit",
               "bookkeeping", "spreadsheet", "dashboard"),
}


def choose_environment(text: str, *, previous: str | None = None) -> str:
    """Best environment for a scene description (ties: keep the previous scene's set, else office)."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    scores = {env: sum(1 for w in words if w in vocab) for env, vocab in _ENV_WORDS.items()}
    best = max(scores.values())
    if best == 0:
        return previous or "office"
    tied = [e for e, s in scores.items() if s == best]
    if previous in tied:
        return previous  # type: ignore[return-value]
    for env in ("airport", "street", "shop", "office"):  # the most specific set wins a tie
        if env in tied:
            return env
    return "office"


CHARACTER_PRESETS = (
    "male_thobe_shemagh",
    "male_thobe_ghutra",
    "male_suit",
    "male_bisht",
    "female_abaya_navy",
    "female_abaya_slate",
)


def choose_character(text: str, *, default_kind: str = "male", previous: str | None = None) -> str:
    """Pick a Saudi-context character preset matching the scene description.

    Preserves ``previous`` when the scene doesn't introduce a different person, so connected
    scenes keep the same character appearance and outfits change only when the story calls for it.
    """
    low = (text or "").lower()
    wants_female = bool(re.search(r"\b(female|woman|women|abaya|hijab|niqab|she|her|consultant woman)\b", low))
    wants_male = bool(re.search(r"\b(male|man|men|thobe|shemagh|ghutra|agal|he|his|bisht)\b", low))

    if wants_female and not wants_male:
        if previous in ("female_abaya_navy", "female_abaya_slate"):
            return previous
        return "female_abaya_navy"

    if wants_male and not wants_female:
        if "suit" in low:
            return "male_suit"
        if "bisht" in low:
            return "male_bisht"
        if "ghutra" in low:
            return "male_thobe_ghutra"
        if "shemagh" in low:
            return "male_thobe_shemagh"
        if previous in ("male_thobe_shemagh", "male_thobe_ghutra", "male_suit", "male_bisht"):
            return previous
        return "male_thobe_shemagh"

    if "suit" in low:
        return "male_suit"
    if "bisht" in low:
        return "male_bisht"

    if previous in CHARACTER_PRESETS:
        return previous
    return "female_abaya_navy" if default_kind == "female" else "male_thobe_shemagh"


@dataclass
class BeatPerformance:
    """One scene's setting, camera shot, character placement and gestures."""

    index: int
    env: str
    shot: str  # "wide" | "medium" | "close" | "low"
    t0: float
    t1: float
    char_x: float = 0.0  # -1 (left edge) .. 1 (right edge), 0 = centre
    facing: str = "center"  # "left" | "right" | "center": where it points / turns to
    prop: str = ""
    prop_t: float = 0.0
    kind: str = "point"
    character: str = "male_thobe_shemagh"
    gestures: list[GestureEvent] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """JSON form (the 3D page and the timeline file read it)."""
        return {"index": self.index, "env": self.env, "shot": self.shot, "start": round(self.t0, 3),
                "end": round(self.t1, 3), "charX": self.char_x, "facing": self.facing, "prop": self.prop,
                "propT": round(self.prop_t, 3), "kind": self.kind, "character": self.character,
                "gestures": [{"start": round(g.start, 3), "end": round(g.end, 3), "arm": g.arm, "kind": g.kind,
                              "count": g.count, "steps": [round(s, 3) for s in g.steps]} for g in self.gestures]}


_SHOTS = ("medium", "wide", "close", "low")


def plan_performance(tl: Any, *, print_seconds: float = 1.5, default_character: str = "male") -> list[BeatPerformance]:
    """Per-scene choreography for a built ``Studio3DTimeline`` (scene mode)."""
    out: list[BeatPerformance] = []
    prev_env: str | None = None
    prev_char: str | None = None
    for i, st in enumerate(tl.beats):
        b = st.beat
        scene_text = f"{b.visual} {b.say}"
        env = choose_environment(scene_text, previous=prev_env)
        if st.prop == "invoice" and env not in ("shop", "office"):
            env = "shop" if choose_environment(b.say) == "shop" else "office"
        prev_env = env
        char_preset = choose_character(scene_text, default_kind=default_character, previous=prev_char)
        prev_char = char_preset
        t0, t1 = st.t0, st.t1
        dur = max(0.6, t1 - t0)
        shot = "wide" if b.kind == "cta" else ("medium" if b.kind == "hook" else _SHOTS[i % len(_SHOTS)])
        perf = BeatPerformance(i, env, shot, t0, t1, prop=st.prop, prop_t=st.prop_t, kind=b.kind, character=char_preset)
        portrait = getattr(tl, "portrait", True)
        if not portrait:
            # Landscape / square: the text column is on one side, the character stands on the other.
            side = 1.0 if st.panel_side == "left" else -1.0
            perf.char_x, perf.facing = 0.5 * side, ("left" if side > 0 else "right")
        ev: list[GestureEvent] = []
        if b.kind == "cta":
            ev.append(GestureEvent(t0 + 0.2, t1 - 0.1, "both", "welcome"))
        elif st.prop == "invoice":
            # Step aside (the receipt prints on the left), explain while it prints, then point at it.
            perf.shot = "wide"
            if portrait:
                perf.char_x, perf.facing = 0.5, "left"
            scan_done = st.prop_t + print_seconds + 1.3
            if scan_done - 0.3 > t0 + 0.4:
                ev.append(GestureEvent(t0 + 0.2, min(t1, scan_done - 0.3), "far", "explain"))
            p_end = min(t1 - 0.1, scan_done + 2.2)
            if p_end - scan_done > 0.5:
                ev.append(GestureEvent(scan_done - 0.2, p_end, "near", "point"))
            if t1 - p_end > 1.0:
                ev.append(GestureEvent(p_end + 0.05, t1 - 0.15, "far", "explain"))
        else:
            if i == 0:
                wave_end = min(t1 - 0.2, t0 + 2.2)
                ev.append(GestureEvent(t0 + 0.2, wave_end, "far", "wave"))
                rest0 = wave_end + 0.05
            else:
                # Point up at the title as it lands.
                p_end = min(t1 - 0.2, t0 + 1.5)
                ev.append(GestureEvent(t0 + 0.1, p_end, "near", "point"))
                if portrait:
                    perf.facing = "up"
                rest0 = p_end + 0.05
            ct = [c for c in st.callout_times if t0 <= c < t1][:3]
            if ct and i > 0:
                last = max(ct[-1] + 0.6, min(t1 - 0.2, ct[-1] + 1.4))
                ev.append(GestureEvent(max(rest0, ct[0] - 0.3), last, "far", "count", count=1, steps=tuple(ct)))
                if t1 - last > 1.0:
                    ev.append(GestureEvent(last + 0.05, t1 - 0.2, "near", "thumbs_up"))
            elif t1 - 0.2 - rest0 > 0.8:
                flavour = ("explain", "present", "explain", "thumbs_up")[i % 4]
                arm = "near" if flavour == "present" else ("both" if flavour == "explain" and dur > 4 else "far")
                ev.append(GestureEvent(rest0, t1 - 0.2, arm, flavour))
        perf.gestures = _trim(ev)
        out.append(perf)
    return out


def _trim(events: list[GestureEvent]) -> list[GestureEvent]:
    """Per arm, a later gesture cuts the earlier one short (keep only gestures of >= 0.45 s)."""
    out: list[GestureEvent] = []
    last_end = {"near": -1.0, "far": -1.0}
    for g in sorted(events, key=lambda x: x.start):
        start = max([g.start] + [last_end[a] + 0.02 for a in g.arms()])
        if g.end - start < 0.45:
            continue
        out.append(GestureEvent(start, g.end, g.arm, g.kind, g.count, g.steps))
        for a in g.arms():
            last_end[a] = g.end
    return out


__all__ = ["BeatPerformance", "ENVIRONMENTS", "choose_environment", "plan_performance"]
