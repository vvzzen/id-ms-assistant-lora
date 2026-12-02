# Error analysis: `finetuned.jsonl`

## Failure types by style (count of examples)

| Style | invalid JSON | wrong action | wrong slot value | missing slot | extra slot | all failures |
|---|---|---|---|---|---|---|
| formal_id | 0 | 0 | 2 | 0 | 0 | 2/25 |
| jakarta_slang | 0 | 0 | 2 | 0 | 1 | 3/25 |
| malay | 0 | 0 | 1 | 1 | 0 | 2/25 |
| code_switch | 0 | 0 | 1 | 0 | 1 | 2/25 |

## Action confusions (gold → predicted)

- none

## Slot errors (when the action was right)

- time (wrong): 3
- duration_seconds (wrong): 2
- date (extra): 1
- label (missing): 1
- query (wrong): 1
- time (extra): 1

## Versus `baseline_8shot.jsonl`

- fixed by fine-tuning: 32
- regressed: 3
- still failing in both: 6

### Regressions

- `test-jkt-006` 'bentar, setel timer sejam setengah': `{"intent": "set_timer", "duration_seconds": 1800}`
- `test-msa-003` 'Tolong pasang jam loceng pukul 10 malam untuk tidur.': `{"intent": "set_alarm", "time": "22:00"}`
- `test-cs-020` 'play some lo-fi buat kerja': `{"intent": "play_music", "query": "lo-fi buat kerja"}`

## All failing examples

### formal_id (2)

- `test-fid-002` **Setel alarm jam 7 malam untuk minum obat.**
  - gold: `{"intent": "set_alarm", "time": "19:00", "label": "minum obat"}`
  - output: `{"intent": "set_alarm", "time": "07:00", "label": "minum obat"}`
  - wrong slot value — time: gold='19:00' pred='07:00'
- `test-fid-003` **Bangunkan saya pukul setengah enam pada hari Senin.**
  - gold: `{"intent": "set_alarm", "time": "05:30", "date": "monday"}`
  - output: `{"intent": "set_alarm", "time": "06:30", "date": "monday"}`
  - wrong slot value — time: gold='05:30' pred='06:30'

### jakarta_slang (3)

- `test-jkt-002` **alarm jam setengah 5 pagi dong, mau sahur**
  - gold: `{"intent": "set_alarm", "time": "04:30", "label": "sahur"}`
  - output: `{"intent": "set_alarm", "time": "05:30", "label": "sahur"}`
  - wrong slot value — time: gold='04:30' pred='05:30'
- `test-jkt-006` **bentar, setel timer sejam setengah**
  - gold: `{"intent": "set_timer", "duration_seconds": 5400}`
  - output: `{"intent": "set_timer", "duration_seconds": 1800}`
  - wrong slot value — duration_seconds: gold=5400 pred=1800
- `test-jkt-016` **ujan gak ya ntar sore?**
  - gold: `{"intent": "get_weather"}`
  - output: `{"intent": "get_weather", "date": "sore"}`
  - extra slot — date: gold=None pred='sore'

### malay (2)

- `test-msa-003` **Tolong pasang jam loceng pukul 10 malam untuk tidur.**
  - gold: `{"intent": "set_alarm", "time": "22:00", "label": "tidur"}`
  - output: `{"intent": "set_alarm", "time": "22:00"}`
  - missing slot — label: gold='tidur' pred=None
- `test-msa-006` **Pasang pemasa satu jam setengah.**
  - gold: `{"intent": "set_timer", "duration_seconds": 5400}`
  - output: `{"intent": "set_timer", "duration_seconds": 1800}`
  - wrong slot value — duration_seconds: gold=5400 pred=1800

### code_switch (2)

- `test-cs-020` **play some lo-fi buat kerja**
  - gold: `{"intent": "play_music", "query": "lo-fi"}`
  - output: `{"intent": "play_music", "query": "lo-fi buat kerja"}`
  - wrong slot value — query: gold='lo-fi' pred='lo-fi buat kerja'
- `test-cs-025` **remind me to angkat jemuran in the afternoon**
  - gold: `{"intent": "set_reminder", "task": "angkat jemuran"}`
  - output: `{"intent": "set_reminder", "task": "angkat jemuran", "time": "15:00"}`
  - extra slot — time: gold=None pred='15:00'

