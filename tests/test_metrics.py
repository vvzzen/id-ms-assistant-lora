import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import evaluate, parse_output, score_example, token_f1  # noqa: E402
from src.prompting import SYSTEM_PROMPT, build_messages, label_to_json  # noqa: E402
from src.schema import normalize_time, validate_label  # noqa: E402

GOLD = {"intent": "set_alarm", "time": "06:00", "date": "tomorrow"}


def test_parse_strict_and_lenient():
    assert parse_output('{"intent":"set_alarm"}') == ({"intent": "set_alarm"}, True)
    assert parse_output('```json\n{"intent":"set_alarm"}\n```')[1] is True
    obj, strict = parse_output('Sure! Here you go: {"intent":"set_alarm","time":"06:00"} hope it helps')
    assert obj["time"] == "06:00" and strict is False
    assert parse_output("<think>\n\n</think>\n\n{\"intent\":\"play_music\"}")[1] is True
    assert parse_output("set_alarm 06:00") == (None, False)
    assert parse_output('{"time": "06:00"}') == (None, False)  # no intent key


def test_exact_match_and_normalisation():
    s = score_example('{"intent":"set_alarm","time":"6.00","date":"Tomorrow"}', GOLD)
    assert s["exact_match"] and s["correct_slots"] == 2


def test_wrong_and_extra_slots():
    s = score_example('{"intent":"set_alarm","time":"18:00","date":"tomorrow","label":"x"}', GOLD)
    assert s["intent_correct"] and s["correct_slots"] == 1 and s["pred_slots"] == 3
    assert not s["exact_match"]


def test_wrong_intent_scores_no_slots():
    s = score_example('{"intent":"set_reminder","time":"06:00","date":"tomorrow"}', GOLD)
    assert not s["intent_correct"] and s["correct_slots"] == 0


def test_null_slots_are_ignored():
    s = score_example('{"intent":"set_alarm","time":"06:00","date":"tomorrow","label":null}', GOLD)
    assert s["exact_match"]


def test_text_slot_fuzzy_match():
    gold = {"intent": "play_music", "query": "Tulus Hati-Hati di Jalan"}
    assert score_example('{"intent":"play_music","query":"Hati-Hati di Jalan by Tulus"}', gold)["exact_match"]
    assert not score_example('{"intent":"play_music","query":"Tulus"}', gold)["exact_match"]
    assert token_f1("a b", "a b") == 1.0


def test_helpers():
    assert normalize_time("7.5") is None and normalize_time("7:05") == "07:05"
    assert validate_label(GOLD) == []
    assert validate_label({"intent": "set_alarm"})  # missing time
    assert json.loads(label_to_json(GOLD)) == GOLD
    assert build_messages("x")[0]["content"] == SYSTEM_PROMPT


def test_evaluate_aggregates():
    rows = [
        {"id": "a", "style": "malay", "text": "t", "label": GOLD, "output": json.dumps(GOLD)},
        {"id": "b", "style": "malay", "text": "t", "label": GOLD, "output": "nope"},
    ]
    r = evaluate(rows)
    assert r["overall"]["valid_json"] == 0.5 and r["by_style"]["malay"]["exact_match"] == 0.5
