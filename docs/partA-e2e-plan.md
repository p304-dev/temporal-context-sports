# Part A: smallest end-to-end version, then the sweep

Goal of this slice: load SoccerNet features and labels, train the SPEC.md model at one
cell (16 s window, 2 fps, seed 0), and report loose and tight average-mAP from the
official evaluator. The sweep and plot come only after this works on Colab.

## File layout

```
requirements.txt          numpy, matplotlib, pytest, SoccerNet==0.2.0, torch (unpinned)
src/__init__.py
src/synth.py              R22: fake games in the real on-disk layout
src/data.py               R2-R6, R10: load halves, subsample, windows, targets, negatives
src/model.py              R7-R8
src/spotting.py           R13-R15: NMS, write predictions, run evaluate() (numpy only)
src/train.py              one cell: train, select on valid, score test (R9-R12); CLI
src/download.py           R1: features + labels; --smoke fetches 3 real games
notebooks/partA.ipynb     R26: install, mount Drive, download, run train.py
tests/conftest.py         fixture: 3 synthetic games in tmp_path
tests/test_spotting.py    evaluator round trip, NMS
tests/test_data.py        E1, E2, E4-E7, E11
tests/test_model.py       E3, E8
tests/test_train.py       end-to-end smoke, E9
-- after the slice works --
src/sweep.py              R16-R19a, E10
src/plot_sweep.py         R20-R21
```

Game roles come from the official split lists (`getListGames("train"|"valid"|"test")`).
Synthetic games reuse real game names (1 per split), so smoke and full runs share one
code path. Full runs fail if any game of a split is missing. `--smoke` uses whichever
listed games are on disk.

Evaluation path (one for every run): copy `Labels-v2.json` of the chosen games into a
temp labels root, write predictions to a separate folder, then call
`evaluate(dataset=None, EVENT_DICTIONARY=EVENT_DICTIONARY_V2, metric=...)`. This avoids
the evaluator's two traps: it treats any folder with a .json as a game, and
`dataset="SoccerNet"` needs every game of a split on disk.

## Build order

0. `requirements.txt`, and add `.venv/` to `.gitignore`. Local venv on Python 3.15:
   every package has a 3.15 wheel (checked with `pip install --dry-run`).
1. `synth.py` and the conftest fixture. Events at least 8 s apart, a few classes,
   planted features that differ from background.
2. `spotting.py` writer and evaluate wrapper, before any model. Round-trip test: turn
   ground truth into predictions (confidence 1) via R5 then R14 and score them. Expect
   loose = 1.0 at every grid fps, and tight = 1.0 at 2 fps. No torch needed. This proves
   the JSON format, the ms/half conversion and the evaluator path.
3. `data.py`, test first: E1, E2, E4-E7, E11.
4. `model.py`: E3, E8.
5. NMS in `spotting.py` with a small peak test.
6. `train.py`: training loop, valid selection, test scoring.
   `python -m src.train --smoke` trains on 3 synthetic games and prints both mAPs. The
   test asserts it finishes in under 60 s and gets loose mAP > 0.5, plus E9.
7. `download.py --smoke`: 3 real games (1 per split, about 70 MB if float32). Run
   `python -m src.train --smoke --data_dir data/SoccerNet` on them. Record file size
   and dtype, which settles the storage question below.
8. Notebook: one full run at 16 s / 2 fps / seed 0 on Colab. Record wall time against
   the R19a budget (10 min) and both mAPs.
   **Checkpoint with Pranav here.**
9. `sweep.py` (resume, CSV, subsets) and E10; `plot_sweep.py`; notebook cells for both;
   R24 (smoke never touches the real CSV or figure).

## Smoke test (local, under a minute)

- `python -m pytest tests -q` runs everything on 3 synthetic games: one train, one
  valid, one test, each 2 halves of 10 min at 2 fps. No download, no GPU.
- `python -m src.train --smoke` runs the same end to end from the CLI.
- Optional real-data check: `python -m src.download --smoke` then
  `python -m src.train --smoke --data_dir data/SoccerNet`. Not part of pytest, because
  it needs the network.

## Local vs Colab

| Local (CPU) | Colab (GPU) |
|---|---|
| pytest, synthetic smoke | full download of train/valid/test features + labels |
| 3-game real download and smoke | full single-cell run (step 8) |
| plot from a CSV | the 60-run sweep (later) |

The notebook only calls `src/` scripts.

## Spec: unclear or would change

1. **Smoke data.** Pranav's Part A kickoff request asks for a smoke on 2-3 games; R23
   says synthetic. Plan: synthetic for pytest and `--smoke`, plus an optional real
   3-game run. Proposed edits: R1 gains "`--smoke` downloads 3 games, one per split";
   R23 gains "`--smoke` uses synthetic games unless `--data_dir` is given, then the
   listed games present on disk".
2. **Evaluator path.** SPEC's builder note and the CLAUDE.md gotcha both say full runs
   use `dataset="SoccerNet"` and `split`. I'd change both to the single staged-labels
   path above for every run.
3. **Missing games.** Add a requirement: a full run errors if any game of a split is
   missing; only `--smoke` may run on a subset. Otherwise a half-finished download
   gives a silently smaller test set.
4. **Storage, unverified.** Full features are about 11 GB if float32. That nearly
   fills Drive's free 15 GB. Step 7 measures the real size. If tight, store float16
   copies on Drive (R19a already allows float16 in memory).
5. **Valid scoring cost.** R12 scores 100 valid games through `evaluate()`. Step 8
   times it. If slow, score valid every few epochs (already left to the builder).
6. **Smoke time.** "Under a minute" for the train smoke; R23's ~2 min ceiling still
   covers the later sweep smoke. No spec change.
7. **Deferred to step 9.** R25's "runs the sweep smoke path" and E10 can't pass until
   `sweep.py` exists. Steps 0-7 cover the rest of R25.
