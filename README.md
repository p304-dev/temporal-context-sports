# Temporal Context in Sports Video

How much of a match does a model need to see around a moment to tell what happened in it?
This project measures that on soccer video, by changing only two things: how many seconds the
model sees (the context window) and how many frames per second.

![Two line charts of test average-mAP against context window from 4 to 64 seconds, one line per frame rate. Loose scores peak at 32 s for every frame rate. Tight scores peak at 8 to 16 s for 2 and 1 fps.](figures/partA_sweep.png)

*Average-mAP on the 100 SoccerNet-v2 test matches. Lines are the mean of 3 seeds and bands show
the lowest and highest seed. Loose scoring allows an event to be 5-60 s off, tight scoring 1-5 s.*

## Findings

- **More context helps, up to a point.** At 1 fps, loose average-mAP rises from 0.405 with a
  4 s window to 0.571 with 32 s, then falls to 0.536 with 64 s.
- **Exact timing prefers shorter windows.** The best tight score is 0.330, at 16 s and 1 fps.
- **1 fps is about as good as 2 fps from 16 s up**, with half the frames (loose at 32 s: 0.571
  against 0.563). At 4 s and 8 s, 2 fps is better.

Average-mAP rewards finding events and ranking confident guesses first. It is not the share of
guesses that were right.

## How it works

1. **Data:** [SoccerNet-v2](https://www.soccer-net.org/), 500 full matches labelled with 17 event types
   such as goals, corners and cards. The model reads SoccerNet's published image features (one
   512-number summary per frame, 2 fps), not raw video.
2. **Model:** a small PyTorch network with two temporal convolutions. It pools what came before and
   after the moment separately, then scores the 17 events. It has 250,385 parameters at every
   window length.
3. **Experiment:** 5 windows x 4 frame rates x 3 seeds = 60 runs, all with the same settings.
4. **Scoring:** SoccerNet's official evaluator. The checkpoint is chosen on the validation matches,
   then scored on the test matches.

**Limits:** one sport, one small model and at most 2 fps. With 3 seeds, small gaps may be
chance. The best setting was read off the test scores, so 0.571 is slightly optimistic and is
not a claim to beat published models.

## Run it

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # .venv/bin/python on macOS and Linux
.venv/Scripts/python -m src.train --smoke                 # made-up games, CPU, about 30 s
.venv/Scripts/python -m src.plot_sweep                    # results/sweep.csv -> the figure above
.venv/Scripts/python -m pytest tests -q
```

The full sweep runs on Google Colab with [notebooks/partA.ipynb](notebooks/partA.ipynb). All 60
scores are in [results/sweep.csv](results/sweep.csv), and the full design is in [SPEC.md](SPEC.md).

## Part B (in progress)

Part B runs an existing pose model (YOLO26s-pose) on about 30 short sports clips. It will measure how
often the skeletons fail under occlusion, motion blur and fast camera pans, and whether smoothing
over time helps. Clips are being chosen now, before the model sees them. There are no results yet.

## Credits and license

Pranav Patil directed the project: the question, the design decisions and the Colab runs. The
code was written with Claude Code, an AI coding agent.

Data and evaluator: SoccerNet-v2 (Deliege et al., 2021). Code license: [AGPL-3.0](LICENSE).
