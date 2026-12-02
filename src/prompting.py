"""Prompt construction shared by the baseline, training and evaluation.

The same system prompt is used everywhere so the baseline and the fine-tuned
model see identical instructions; the only difference is that the baseline also
gets few-shot examples (taken from the TRAIN split, never the test split).
"""

from __future__ import annotations

import json

from .schema import ACTIONS, DATE_VALUES

GUIDE = """\
Rules:
- time: 24-hour "HH:MM". pagi = morning, siang = midday, sore/petang = afternoon, malam = evening/night.
  "setengah 8" = 07:30, "jam 7 lewat seperempat" / "7 suku" = 07:15. If no part of day is given, use the hour as written ("jam 6" = 06:00).
- date: one of {dates}. hari ini/today = today, besok/esok/tomorrow = tomorrow, lusa = day_after_tomorrow.
  "this" words (malam ini, sore ini, petang ni, tonight) = today. nanti/ntar on its own does not set a date.
- duration_seconds: total seconds as an integer (5 menit = 300, sejam setengah = 5400).
- Text slots copy the words from the command, without filler (tolong, dong, ya, deh, lah, pls, please).
  recipient/contact/destination: the name only, without possessives (gw, gue, saya, aku, my) or "si".
  message: the content to send, as the user said it. task: what to be reminded of.
  label: the purpose of an alarm/timer, only if stated. query: the title/artist/genre, without a leading lagu/musik/muzik/song.
- call_type only when a video or voice call is explicitly asked for. app only when an app (WA, Telegram, SMS, LINE) is named.
- Omit slots the user did not mention. Never output null.
- Output ONLY the JSON object, nothing else."""


def _action_lines() -> str:
    lines = []
    for name, spec in ACTIONS.items():
        slots = []
        for slot, s in spec["slots"].items():
            kind = s["kind"] if s["kind"] != "enum" else "|".join(s["values"])
            slots.append(f"{slot}{'' if s.get('required') else '?'}: {kind}")
        lines.append(f"- {name}({', '.join(slots)}) — {spec['description']}")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You turn a user's command (Indonesian, Malay, Jakarta slang or mixed with English) "
    "into one assistant action as a flat JSON object: {\"intent\": <action>, <slot>: <value>, ...}.\n\n"
    "Actions (? = optional slot):\n"
    f"{_action_lines()}\n\n"
    f"{GUIDE.format(dates=', '.join(DATE_VALUES))}"
)


def label_to_json(label: dict) -> str:
    """Canonical serialisation of a gold label (the training target)."""
    ordered = {"intent": label["intent"], **{k: v for k, v in label.items() if k != "intent"}}
    return json.dumps(ordered, ensure_ascii=False)


def build_messages(text: str, few_shot: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shot or []:
        messages.append({"role": "user", "content": ex["text"]})
        messages.append({"role": "assistant", "content": label_to_json(ex["label"])})
    messages.append({"role": "user", "content": text})
    return messages


def render_prompt(tokenizer, text: str, few_shot: list[dict] | None = None) -> str:
    """Chat-template the prompt, ending with the assistant generation header.

    `enable_thinking=False` switches off Qwen3/LFM3 reasoning mode, and a fixed
    `current_date` keeps date-stamping templates deterministic; templates that
    don't use these variables ignore them.
    """
    return tokenizer.apply_chat_template(
        build_messages(text, few_shot),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        current_date="2026-01-01",  # templates that stamp today's date (e.g. Aion) stay reproducible
    )


def pick_few_shot(train: list[dict], per_intent: int = 1) -> list[dict]:
    """Deterministic few-shot set: one example per action, rotating through styles."""
    from .schema import STYLES

    picked = []
    for i, intent in enumerate(ACTIONS):
        want_style = STYLES[i % len(STYLES)]
        pool = [e for e in train if e["label"]["intent"] == intent]
        pool.sort(key=lambda e: (e["style"] != want_style, e["id"]))
        picked.extend(pool[:per_intent])
    return picked
