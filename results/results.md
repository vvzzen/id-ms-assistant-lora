# Results

Test set: 100 examples.

## Overall

| Run | Valid JSON | Action acc. | Slot acc. | Slot F1 | Exact match |
|---|---|---|---|---|---|
| qwen3_0shot | 100% | 96% | 65% | 62% | 41% |
| qwen3_8shot | 100% | 100% | 78% | 80% | 62% |
| qwen3_lora | 100% | 100% | 96% | 96% | 91% |
| lfm3_0shot | 98% | 89% | 57% | 57% | 39% |
| lfm3_8shot | 95% | 84% | 75% | 73% | 61% |
| lfm3_lora | 100% | 99% | 91% | 91% | 85% |
| iddistill_0shot | 96% | 91% | 67% | 68% | 49% |
| iddistill_8shot | 100% | 89% | 77% | 75% | 60% |
| iddistill_lora | 100% | 99% | 94% | 94% | 89% |

## Valid JSON by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| qwen3_0shot | 100% | 100% | 100% | 100% |
| qwen3_8shot | 100% | 100% | 100% | 100% |
| qwen3_lora | 100% | 100% | 100% | 100% |
| lfm3_0shot | 96% | 96% | 100% | 100% |
| lfm3_8shot | 96% | 92% | 96% | 96% |
| lfm3_lora | 100% | 100% | 100% | 100% |
| iddistill_0shot | 100% | 92% | 92% | 100% |
| iddistill_8shot | 100% | 100% | 100% | 100% |
| iddistill_lora | 100% | 100% | 100% | 100% |

## Action accuracy by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| qwen3_0shot | 96% | 96% | 96% | 96% |
| qwen3_8shot | 100% | 100% | 100% | 100% |
| qwen3_lora | 100% | 100% | 100% | 100% |
| lfm3_0shot | 92% | 84% | 80% | 100% |
| lfm3_8shot | 88% | 72% | 80% | 96% |
| lfm3_lora | 100% | 96% | 100% | 100% |
| iddistill_0shot | 100% | 80% | 84% | 100% |
| iddistill_8shot | 92% | 76% | 88% | 100% |
| iddistill_lora | 100% | 96% | 100% | 100% |

## Slot accuracy by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| qwen3_0shot | 67% | 56% | 62% | 73% |
| qwen3_8shot | 80% | 71% | 78% | 84% |
| qwen3_lora | 96% | 95% | 96% | 98% |
| lfm3_0shot | 70% | 41% | 56% | 61% |
| lfm3_8shot | 83% | 59% | 73% | 84% |
| lfm3_lora | 98% | 76% | 96% | 95% |
| iddistill_0shot | 74% | 51% | 67% | 75% |
| iddistill_8shot | 78% | 61% | 78% | 91% |
| iddistill_lora | 98% | 83% | 96% | 100% |

## Exact match by language style

| Run | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| qwen3_0shot | 48% | 32% | 44% | 40% |
| qwen3_8shot | 64% | 56% | 64% | 64% |
| qwen3_lora | 92% | 88% | 92% | 92% |
| lfm3_0shot | 48% | 28% | 40% | 40% |
| lfm3_8shot | 76% | 36% | 68% | 64% |
| lfm3_lora | 96% | 64% | 92% | 88% |
| iddistill_0shot | 60% | 28% | 52% | 56% |
| iddistill_8shot | 60% | 48% | 68% | 64% |
| iddistill_lora | 96% | 72% | 92% | 96% |

## Exact match by action

| Run | set_alarm | set_timer | set_reminder | send_message | make_call | get_weather | play_music | navigate |
|---|---|---|---|---|---|---|---|---|
| qwen3_0shot | 0% | 31% | 14% | 50% | 50% | 8% | 100% | 83% |
| qwen3_8shot | 46% | 31% | 21% | 75% | 92% | 50% | 100% | 92% |
| qwen3_lora | 69% | 85% | 93% | 100% | 100% | 92% | 92% | 100% |
| lfm3_0shot | 0% | 15% | 29% | 33% | 58% | 25% | 83% | 75% |
| lfm3_8shot | 15% | 54% | 64% | 58% | 58% | 83% | 83% | 75% |
| lfm3_lora | 92% | 77% | 64% | 75% | 100% | 92% | 92% | 92% |
| iddistill_0shot | 23% | 69% | 43% | 33% | 67% | 50% | 75% | 33% |
| iddistill_8shot | 23% | 69% | 57% | 42% | 58% | 75% | 75% | 83% |
| iddistill_lora | 92% | 77% | 79% | 83% | 100% | 92% | 92% | 100% |

Slot acc. = share of gold slots (time, date, recipient, ...) predicted correctly. Structured slots need an exact match; free-text slots need token F1 >= 0.8. Exact match = right action, every slot right, no extra slots.
