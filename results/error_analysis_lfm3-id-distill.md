# Error analysis: `lfm3-id-distill_finetuned.jsonl`

## Failure types by style (count of examples)

| Style | invalid JSON | wrong action | wrong slot value | missing slot | extra slot | all failures |
|---|---|---|---|---|---|---|
| formal_id | 0 | 0 | 1 | 0 | 0 | 1/25 |
| jakarta_slang | 0 | 1 | 3 | 2 | 1 | 7/25 |
| malay | 0 | 0 | 2 | 0 | 0 | 2/25 |
| code_switch | 0 | 0 | 0 | 0 | 1 | 1/25 |

## Action confusions (gold → predicted)

- send_message → set_reminder: 1

## Slot errors (when the action was right)

- duration_seconds (wrong): 2
- time (extra): 2
- label (wrong): 1
- time (wrong): 1
- date (missing): 1
- app (missing): 1
- date (extra): 1
- query (wrong): 1
- date (wrong): 1

## Versus `lfm3-id-distill_baseline_8shot.jsonl`

- fixed by fine-tuning: 29
- regressed: 0
- still failing in both: 11

## All failing examples

### formal_id (1)

- `test-fid-005` **Mohon pasang timer 2 jam untuk memanggang kue.**
  - gold: `{"intent": "set_timer", "duration_seconds": 7200, "label": "memanggang kue"}`
  - output: `{"intent": "set_timer", "duration_seconds": 7200, "label": "mengganggang kue"}`
  - wrong slot value — label: gold='memanggang kue' pred='mengganggang kue'

### jakarta_slang (7)

- `test-jkt-002` **alarm jam setengah 5 pagi dong, mau sahur**
  - gold: `{"intent": "set_alarm", "time": "04:30", "label": "sahur"}`
  - output: `{"intent": "set_alarm", "time": "05:30", "label": "sahur"}`
  - wrong slot value — time: gold='04:30' pred='05:30'
- `test-jkt-006` **bentar, setel timer sejam setengah**
  - gold: `{"intent": "set_timer", "duration_seconds": 5400}`
  - output: `{"intent": "set_timer", "duration_seconds": 3600}`
  - wrong slot value — duration_seconds: gold=5400 pred=3600
- `test-jkt-009` **besok ingetin gw bayar kosan ya**
  - gold: `{"intent": "set_reminder", "task": "bayar kosan", "date": "tomorrow"}`
  - output: `{"intent": "set_reminder", "task": "bayar kosan", "time": "tomorrow"}`
  - missing slot — date: gold='tomorrow' pred=None; time: gold=None pred='tomorrow'
- `test-jkt-011` **wa nyokap gw dong, bilang gw pulang telat**
  - gold: `{"intent": "send_message", "recipient": "nyokap", "message": "gw pulang telat", "app": "whatsapp"}`
  - output: `{"intent": "send_message", "recipient": "nyokap", "message": "gw pulang telat"}`
  - missing slot — app: gold='whatsapp' pred=None
- `test-jkt-012` **kirimin pesen ke Bang Jali, bang besok jadi futsal kagak?**
  - gold: `{"intent": "send_message", "recipient": "Bang Jali", "message": "bang besok jadi futsal kagak?"}`
  - output: `{"intent": "set_reminder", "task": "futsal kagak", "time": "tomorrow"}`
  - wrong action — recipient: gold='Bang Jali' pred=None; message: gold='bang besok jadi futsal kagak?' pred=None
- `test-jkt-016` **ujan gak ya ntar sore?**
  - gold: `{"intent": "get_weather"}`
  - output: `{"intent": "get_weather", "date": "today"}`
  - extra slot — date: gold=None pred='today'
- `test-jkt-020` **setelin lagu-lagu Sheila on 7 dong**
  - gold: `{"intent": "play_music", "query": "Sheila on 7"}`
  - output: `{"intent": "play_music", "query": "Sheila"}`
  - wrong slot value — query: gold='Sheila on 7' pred='Sheila'

### malay (2)

- `test-msa-006` **Pasang pemasa satu jam setengah.**
  - gold: `{"intent": "set_timer", "duration_seconds": 5400}`
  - output: `{"intent": "set_timer", "duration_seconds": 1800}`
  - wrong slot value — duration_seconds: gold=5400 pred=1800
- `test-msa-009` **Tolong ingatkan saya bayar bil air hari Jumaat pukul 3 petang.**
  - gold: `{"intent": "set_reminder", "task": "bayar bil air", "time": "15:00", "date": "friday"}`
  - output: `{"intent": "set_reminder", "task": "bayar bil air", "time": "15:00", "date": "thursday"}`
  - wrong slot value — date: gold='friday' pred='thursday'

### code_switch (1)

- `test-cs-025` **remind me to angkat jemuran in the afternoon**
  - gold: `{"intent": "set_reminder", "task": "angkat jemuran"}`
  - output: `{"intent": "set_reminder", "task": "angkat jemuran", "time": "17:00"}`
  - extra slot — time: gold=None pred='17:00'

