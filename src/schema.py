"""Action definitions, label validation and value normalisation.

Every model output is a flat JSON object:
    {"intent": "<action name>", "<slot>": <value>, ...}
Slots that the user did not mention are omitted (never null).
"""

from __future__ import annotations

import re
import string

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DATE_VALUES = ["today", "tomorrow", "day_after_tomorrow", *WEEKDAYS]
CALL_TYPES = ["voice", "video"]
MESSAGE_APPS = ["whatsapp", "telegram", "sms", "line"]
TRAVEL_MODES = ["driving", "motorcycle", "walking", "transit"]

# Slot kinds decide how a slot is validated and scored.
#   time      "HH:MM", 24-hour clock                -> exact match
#   date      one of DATE_VALUES                    -> exact match
#   int       positive integer (seconds)            -> exact match
#   enum      one of a fixed list                   -> exact match
#   text      free text copied from the utterance   -> fuzzy match (token F1)
ACTIONS: dict[str, dict] = {
    "set_alarm": {
        "description": "Set an alarm that rings at a clock time.",
        "slots": {
            "time": {"kind": "time", "required": True},
            "date": {"kind": "date"},
            "label": {"kind": "text"},
        },
        "example": {"intent": "set_alarm", "time": "06:00", "date": "tomorrow"},
    },
    "set_timer": {
        "description": "Start a countdown timer for a duration.",
        "slots": {
            "duration_seconds": {"kind": "int", "required": True},
            "label": {"kind": "text"},
        },
        "example": {"intent": "set_timer", "duration_seconds": 600, "label": "masak mie"},
    },
    "set_reminder": {
        "description": "Remind the user about a task, optionally at a time/date.",
        "slots": {
            "task": {"kind": "text", "required": True},
            "time": {"kind": "time"},
            "date": {"kind": "date"},
        },
        "example": {"intent": "set_reminder", "task": "bayar listrik", "time": "19:00", "date": "today"},
    },
    "send_message": {
        "description": "Send a text message to a contact.",
        "slots": {
            "recipient": {"kind": "text", "required": True},
            "message": {"kind": "text", "required": True},
            "app": {"kind": "enum", "values": MESSAGE_APPS},
        },
        "example": {"intent": "send_message", "recipient": "Budi", "message": "aku telat 10 menit", "app": "whatsapp"},
    },
    "make_call": {
        "description": "Phone or video call a contact.",
        "slots": {
            "contact": {"kind": "text", "required": True},
            "call_type": {"kind": "enum", "values": CALL_TYPES},
        },
        "example": {"intent": "make_call", "contact": "Ibu", "call_type": "video"},
    },
    "get_weather": {
        "description": "Get the weather forecast.",
        "slots": {
            "location": {"kind": "text"},
            "date": {"kind": "date"},
        },
        "example": {"intent": "get_weather", "location": "Bandung", "date": "tomorrow"},
    },
    "play_music": {
        "description": "Play a song, artist, album, genre or playlist.",
        "slots": {
            "query": {"kind": "text", "required": True},
        },
        "example": {"intent": "play_music", "query": "Tulus"},
    },
    "navigate": {
        "description": "Start turn-by-turn directions to a destination.",
        "slots": {
            "destination": {"kind": "text", "required": True},
            "mode": {"kind": "enum", "values": TRAVEL_MODES},
        },
        "example": {"intent": "navigate", "destination": "Stasiun Gambir", "mode": "motorcycle"},
    },
}

STYLES = ["formal_id", "jakarta_slang", "malay", "code_switch"]

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def slot_kind(intent: str, slot: str) -> str | None:
    spec = ACTIONS.get(intent, {}).get("slots", {}).get(slot)
    return spec["kind"] if spec else None


def validate_label(label: dict) -> list[str]:
    """Return a list of problems with a gold label (empty list = valid)."""
    errors: list[str] = []
    intent = label.get("intent")
    if intent not in ACTIONS:
        return [f"unknown intent {intent!r}"]
    slots = ACTIONS[intent]["slots"]
    for name, spec in slots.items():
        if spec.get("required") and name not in label:
            errors.append(f"{intent}: missing required slot {name!r}")
    for name, value in label.items():
        if name == "intent":
            continue
        if name not in slots:
            errors.append(f"{intent}: unknown slot {name!r}")
            continue
        kind = slots[name]["kind"]
        if value is None or value == "":
            errors.append(f"{intent}.{name}: empty value (omit the slot instead)")
        elif kind == "time" and not (isinstance(value, str) and _TIME_RE.match(value)):
            errors.append(f"{intent}.{name}: bad time {value!r}")
        elif kind == "date" and value not in DATE_VALUES:
            errors.append(f"{intent}.{name}: bad date {value!r}")
        elif kind == "int" and not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
            errors.append(f"{intent}.{name}: bad int {value!r}")
        elif kind == "enum" and value not in slots[name]["values"]:
            errors.append(f"{intent}.{name}: {value!r} not in {slots[name]['values']}")
        elif kind == "text" and not isinstance(value, str):
            errors.append(f"{intent}.{name}: text slot must be a string")
    return errors


# --------------------------------------------------------------------------- #
# Normalisation used when scoring predictions
# --------------------------------------------------------------------------- #
_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def normalize_text(value) -> str:
    return " ".join(str(value).lower().translate(_PUNCT).split())


def normalize_time(value) -> str | None:
    m = re.match(r"^\s*(\d{1,2})\s*[:.]\s*(\d{2})\s*$", str(value))
    if not m:
        return None
    h, mnt = int(m.group(1)), int(m.group(2))
    if h > 23 or mnt > 59:
        return None
    return f"{h:02d}:{mnt:02d}"


def normalize_value(kind: str, value):
    if kind == "time":
        return normalize_time(value)
    if kind == "int":
        try:
            return int(str(value).strip())
        except ValueError:
            return None
    if kind in ("date", "enum"):
        return str(value).strip().lower().replace(" ", "_")
    return normalize_text(value)
