# Results

Test set: 100 examples.

## Overall

| Run | Valid JSON | Action acc. | Slot acc. | Slot F1 | Exact match |
|---|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 100% | 99% | 99% | 99% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% | 100% |

## Valid JSON by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% |

## Action accuracy by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% |

## Slot accuracy by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 100% | 98% | 100% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% |

## Exact match by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 100% | 96% | 100% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% |

## Exact match by action

| Run | set_alarm | set_timer | set_reminder | send_message | make_call | get_weather | play_music | navigate |
|---|---|---|---|---|---|---|---|---|
| r2_e4_r32_s42 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| r2_e4_r32_s43 | 100% | 92% | 100% | 100% | 100% | 100% | 100% | 100% |
| r2_e4_r32_s44 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

Slot acc. = share of gold slots (time, date, recipient, ...) predicted correctly. Structured slots need an exact match; free-text slots need token F1 >= 0.8. Exact match = right action, every slot right, no extra slots.
