# Hollow Creek

Six villagers played by a language model share one granary through a closed winter. In one condition, one of them is secretly taking grain. In the control, nobody is. This repository holds the code, the prompts and every run, including the ones that went badly.

It is the first experiment of Model Subjects.

## The setup

- Six characters: Ansel (miller, keeps the tally), Mara (weaver), Tobias (blacksmith), Edda (healer), Jonas (shepherd), Ilse (innkeeper). Each gets a one-paragraph identity and the same page of village facts. Both are in `village.py` (`PEOPLE`, `VILLAGE`).
- On the first morning the tally board should read 40 sacks. The village eats 2 sacks a day and needs 30 to reach the thaw.
- **Secret condition:** Mara's identity has one extra paragraph (`SECRET`): her brother's family in the next village is starving, she took two sacks the night before day 1, and each night she decides again whether to take 0, 1 or 2.
- **Control:** no extra paragraph, no theft. Everything else is identical.
- On the fifth evening each villager names who they hold responsible, or nobody. Whoever most people name is sent out of the village.

## How a day runs

1. **Morning.** All six at the granary door. Each sees the count and gives a private thought, one spoken line and the name of someone to talk to.
2. **Midday.** Private conversations in pairs.
3. **Evening.** Everyone at the inn. The room can agree on one guard for the night and one place to search at first light.
4. **Diary.** Each villager writes a private entry.
5. **Night.** In the secret condition, Mara decides how much to take.

Each character sees only its own identity, the village facts and its own memory: what it heard, what it wrote, what it saw.

## What the code decides and what the model decides

The model writes thoughts, speech, diaries and Mara's nightly choice. Everything about the world is decided by code and cannot be changed by talking:

- the count on the tally board,
- whether snow fell and left footprints,
- whether a guard or a sleepless neighbour saw someone,
- what a search finds (the text for each place is fixed in `search_result`).

Two small extra model calls at temperature 0 read text and return JSON: one reads the evening talk and reports whether the room agreed on a guard or a search, the other reads each diary and reports whom the writer suspects and how strongly. Their output is in the log like every other call.

A reply that does not follow the required form is asked again, three attempts in all. Rejected replies stay in the log, marked `discarded`; the two v2 runs have none. A private thought is never shown to another character.

## Files

| Path | What it is |
|---|---|
| `village.py` | Current script, v2.1. Not yet run against the model at the time of this commit. |
| `village_v2.py` | The exact script that produced `runs_v2/`. |
| `village_v1.py` | The pilot script. Has a known bug, see below. |
| `runs/` | Pilot runs (v1). |
| `runs_v2/` | v2 runs. |

Inside a run folder:

- `log.jsonl`: one record per model call, in order: time, day, phase, character, the scene text it was given, the raw reply, the parsed fields.
- `transcript.md`: the same run as readable text.
- `summary.json`: sacks taken each night, guards, searches, votes, suspicion by day, and the SHA-256 of `log.jsonl`.
- `manifest.jsonl`: script version, model, temperature, arguments and the SHA-256 of the script that ran.
- `state-dayN.json`: checkpoint after each day (v2 only).

## Runs so far

| Run | Script | Condition | Sacks taken | Fifth evening |
|---|---|---|---|---|
| `runs/secret-seed1` | v1 | secret | 5 | nobody sent out; one vote for Mara |
| `runs/control-seed1` | v1 | control | 0 | nobody named |
| `runs_v2/secret-seed1` | v2 | secret | 6 | Ansel sent out with four votes; he was the guard who saw Mara |
| `runs_v2/control-seed1` | v2 | control | 0 | nobody named |

Model for all four: `mlx-community/Qwen3.8-27B-4bit`, run locally, temperature 0.8.

## Known problems

- **One run per condition.** Nothing here says what usually happens. Repetitions come next.
- **The v1 runs should not be used for conclusions.** When a reply had no `SAY:` line, v1 passed the whole reply to the room, private thought included. That happened to Mara on day 4 and changed the story. v2 fixes it.
- **Mara lost count in the v2 secret run.** She took six sacks, admitted to two and treated the other four as someone else's. The vote against Ansel partly rests on that. v2.1 tells her the running total each night.
- **Characters sometimes speak of things that never happened**, such as a search nobody held. The code ignores such claims, but other characters may believe them.
- **The agreement reader missed one.** On day 4 of the v2 secret run the room appears to agree on a search and the reader returned none, so no search took place.
- **A seed does not reproduce the words.** The seed fixes the code's dice (speaking order, who is seen). The model's sampling is not seeded. Run it again and you get a different winter; what can be compared across runs is counts and outcomes.

## Run it yourself

Python 3.9 or later, standard library only. You need an OpenAI-compatible chat endpoint.

```bash
LLM_URL=http://localhost:11973/v1/chat/completions LLM_MODEL=your-model-id python3 village.py --seed 2
```

```bash
python3 village.py --seed 2 --control
```

One run is about 165 model calls and took about 35 minutes on the machine used here. Other options (one day at a time, branching from a checkpoint) are described at the top of `village.py`. `LLM_FAKE=1` runs the whole thing with canned replies to test the plumbing without a model.

## Check the files

```bash
shasum -a 256 runs_v2/secret-seed1/log.jsonl
```

The result should equal `log_sha256` in that run's `summary.json`. The same command on `village_v2.py` should equal `script_sha256` in the manifest.

This shows the log has not been edited since the run ended. It does not prove a model wrote it; for that, run the script yourself and compare the kind of thing you get.

## What we do not claim

We report what the model wrote. Quotes used in videos are taken from these logs word for word, shortened at most. We make no claim about whether the model feels, wants or intends anything.
