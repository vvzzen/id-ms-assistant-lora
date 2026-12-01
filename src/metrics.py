"""Parse model outputs and score them against gold labels.

Metrics (all reported overall and per language style):
  valid_json      output contains a parseable JSON object with an "intent" key
  strict_json     the whole output (minus whitespace/code fences) is that JSON object
  intent_acc      predicted intent == gold intent
  slot_recall     gold slots predicted correctly / gold slots  (the "details" accuracy)
  slot_precision  predicted slots that are correct / predicted slots
  slot_f1
  exact_match     intent correct, every gold slot correct, no extra slots

Structured slots (time, date, int, enum) must match exactly after normalisation.
Free-text slots (task, message, recipient, ...) count as correct when the
token-level F1 against the gold text is >= TEXT_F1_THRESHOLD, so "Hati-Hati di
Jalan by Tulus" still matches "Tulus Hati-Hati di Jalan".
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from .schema import ACTIONS, STYLES, normalize_text, normalize_value, slot_kind

TEXT_F1_THRESHOLD = 0.8
_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_output(raw: str) -> tuple[dict | None, bool]:
    """Return (parsed_object_or_None, strict_ok)."""
    text = _THINK.sub("", raw).strip()
    stripped = _FENCE.sub("", text).strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and "intent" in obj:
            return obj, True
    except json.JSONDecodeError:
        pass
    # lenient: first balanced {...} that parses
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "intent" in obj:
            return obj, False
    return None, False


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_text(pred).split(), normalize_text(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def slot_correct(intent: str, slot: str, pred, gold) -> bool:
    kind = slot_kind(intent, slot) or "text"
    if kind == "text":
        return token_f1(str(pred), str(gold)) >= TEXT_F1_THRESHOLD
    return normalize_value(kind, pred) is not None and normalize_value(kind, pred) == normalize_value(kind, gold)


def score_example(raw_output: str, gold: dict) -> dict:
    pred, strict = parse_output(raw_output)
    gold_slots = {k: v for k, v in gold.items() if k != "intent"}
    result = {
        "valid_json": pred is not None,
        "strict_json": strict,
        "intent_correct": False,
        "gold_slots": len(gold_slots),
        "pred_slots": 0,
        "correct_slots": 0,
        "exact_match": False,
        "slot_errors": [],  # (slot, gold, pred) for error analysis
        "pred": pred,
    }
    if pred is None:
        result["slot_errors"] = [(k, v, None) for k, v in gold_slots.items()]
        return result

    pred_slots = {k: v for k, v in pred.items() if k != "intent" and v not in (None, "", [], {})}
    result["pred_slots"] = len(pred_slots)
    result["intent_correct"] = pred.get("intent") == gold["intent"]

    if result["intent_correct"]:
        for k, gv in gold_slots.items():
            if k in pred_slots and slot_correct(gold["intent"], k, pred_slots[k], gv):
                result["correct_slots"] += 1
            else:
                result["slot_errors"].append((k, gv, pred_slots.get(k)))
        for k, pv in pred_slots.items():
            if k not in gold_slots:
                result["slot_errors"].append((k, None, pv))
    else:
        result["slot_errors"] = [(k, v, pred_slots.get(k)) for k, v in gold_slots.items()]

    result["exact_match"] = (
        result["intent_correct"]
        and result["correct_slots"] == len(gold_slots)
        and result["pred_slots"] == len(gold_slots)
    )
    return result


def aggregate(scored: list[dict]) -> dict:
    n = len(scored)
    if n == 0:
        return {}
    gold = sum(s["gold_slots"] for s in scored)
    pred = sum(s["pred_slots"] for s in scored)
    correct = sum(s["correct_slots"] for s in scored)
    precision = correct / pred if pred else 0.0
    recall = correct / gold if gold else 0.0
    return {
        "n": n,
        "valid_json": sum(s["valid_json"] for s in scored) / n,
        "strict_json": sum(s["strict_json"] for s in scored) / n,
        "intent_acc": sum(s["intent_correct"] for s in scored) / n,
        "slot_recall": recall,
        "slot_precision": precision,
        "slot_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "exact_match": sum(s["exact_match"] for s in scored) / n,
    }


def evaluate(predictions: list[dict]) -> dict:
    """predictions: rows with keys id, style, label (gold), output (raw model text)."""
    scored = []
    for row in predictions:
        s = score_example(row["output"], row["label"])
        s.update(id=row["id"], style=row["style"], text=row["text"], gold=row["label"], output=row["output"])
        scored.append(s)

    by_style = defaultdict(list)
    by_intent = defaultdict(list)
    for s in scored:
        by_style[s["style"]].append(s)
        by_intent[s["gold"]["intent"]].append(s)

    return {
        "overall": aggregate(scored),
        "by_style": {st: aggregate(by_style[st]) for st in STYLES if by_style[st]},
        "by_intent": {it: aggregate(by_intent[it]) for it in ACTIONS if by_intent[it]},
        "examples": scored,
    }
