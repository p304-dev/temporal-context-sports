# Goal
Study what temporal context buys in sports video. One repo, two parts:
- Part A (Dec 18-24): train a small temporal action-spotting model on
  SoccerNet's pre-extracted features and labels. Sweep context window size
  x frame rate. Output: one plot of accuracy across the sweep.
- Part B (no deadline): run an existing pose/motion model on ~30 short
  sports clips. Label failures (occlusion, motion blur, fast camera pans),
  report failure rates, and build a browser viewer showing each clip next
  to its recovered skeleton.
Ships: two figures, the viewer demo, a one-page write-up, a 2-min video.

Part A spec: SPEC.md (requirements R1-R26 plus R19a, edge cases E1-E12, plus R1a).
Part B spec: same file, requirements P1-P20.
SPEC.md is the source of truth for both; change it first if a decision changes.

# Rules
- Part B uses existing models only. No training.
- Heavy runs go on Colab (GPU). Keep notebooks to a few cells that call
  scripts in src/; all logic lives in src/ so it can be read and tested here.
- Every figure in figures/ comes from a script, never edited by hand.
- Every script has a small CPU mode (e.g. --smoke) that runs in ~2 minutes.

# Workflow
- Before starting a new task: update this file to reflect what changed, then
  commit by path (no `git add -A`).
- At each commit, update docs/interview-notes.md in the same commit: design decisions and
  why, challenges, failures and how they were fixed (S/T/A/R), results, and new grilling
  questions. Plain words. Record only what happened, and say who did it (Pranav or Claude):
  Pranav does not write the code and must be able to defend every line in an interview.
- A subagent drafts the prompt for the next task. Pranav approves it before it runs.
- After a feature, run the `reviewer` agent (.claude/agents/reviewer.md). It
  cannot run git, so list the changed files in its prompt.

# Commands
- Install: python -m venv .venv, then .venv/Scripts/python -m pip install -r requirements.txt
  (run everything below with .venv/Scripts/python on Windows)
- Tests: python -m pytest tests -q   (about 240 s; the sweep smoke fixture is ~130 s)
- Part A smoke, synthetic: python -m src.train --smoke   (~30 s CPU)
- Download 3 real games: python -m src.download --data_dir data/SoccerNet --smoke
- Part A smoke, real: python -m src.train --smoke --data_dir data/SoccerNet   (~45 s)
- Full download (Colab, each session): python -m src.download --data_dir /content/SoccerNet
- One full cell: python -m src.train --data_dir <path> --window_s 16 --fps 2 --seed 0
- Sweep smoke: python -m src.sweep --smoke   (4 cells on synthetic games + plot, ~2 min)
- Plot smoke: python -m src.plot_sweep --smoke   (made-up numbers, temp dir)
- Sweep one fps subset: python -m src.sweep --data_dir <path> --fps 2 --csv <csv>
  (each cell runs src.train in a fresh process; rerun to resume)
- Figure: python -m src.plot_sweep   (results/sweep.csv -> figures/partA_sweep.png)
- Colab: open notebooks/partA.ipynb from GitHub (main branch), T4 runtime, set FPS in
  cell 4, run all; one fps per session. CSV, logs and a preview figure land in Drive
  at MyDrive/temporal-context-sports/. Colab clones origin, so push before a run
  (ask Pranav first). Repo is public: no token needed.
- Part B clips: python -m src.clips --cut 60 (cuts candidates, fills the page), then open
  viewer/index.html, then python -m src.clips --merge <exported csv>. Smoke: --smoke (~5 s).
  results/partB_clips.csv holds the frozen candidate order: never refetch once screening starts.

# Gotchas
- SoccerNet features and any raw video stay out of git (data/ is gitignored).
- SoccerNet raw videos need a Hugging Face access request that Pranav does
  himself; Part B can use self-filmed clips instead.
- Local Python is 3.15.2. torch 2.16 and SoccerNet 0.2.0 (with all its deps)
  have 3.15 wheels. Do not pin torch in requirements.txt: Colab ships its own.
- PCA512 features and Labels-v2.json download from Hugging Face with no password
  or access request. Real features are float32 (N, 512), about 23 MB per game.
- On Windows `getListGames` joins paths with backslashes; Hugging Face download
  patterns need "/" (src/download.py converts).
- One `evaluate()` call costs about 6 s (loose) or 3 s (tight) on 1-2 games,
  and a full valid pass (100 games, inference + NMS + scoring) ~90 s on Colab. Valid scoring frequency (`eval_every` in
  src/train.py) is the main smoke-time knob.
- RAM: loading every feature file eagerly at 2 fps would peak ~18 GB (train
  ~6.9 GB, a concatenate copy, valid+test ~4.6 GB) vs ~12.7 GB on standard Colab.
  So feature files are memory-mapped (data.load_game) and only stacked train
  features sit in RAM. Keep it that way.
- Colab data lives on local /content, re-downloaded each session (Pranav, Dec 18).
  Drive is only for logs and results.
- `TQDM_DISABLE=1` silences the SoccerNet evaluator's progress bars in logs.
- Never use Colab's "Save a copy in GitHub": it commits straight to main (f315736
  overwrote the sweep notebook with the old step 8 one; reverted in d92e2f7).
- Sweep at 2 fps on a T4, per cell: 4 s ~7.4 min, 8 s ~8.3, 16 s ~10, 32 s ~14,
  64 s ~23 (valid eval ~190-240 s per call); whole 2 fps subset ~3.1 h. Peak RAM
  up to 11.35 GB.
- Step 8 measured on a Colab T4, 16 s / 2 fps / seed 0, 20 epochs:
  download 2 min 15 s (11 GB, anonymous HF works); load 32 s; train ~6.7 s/epoch;
  valid evaluate ~90 s per call (100 games); test eval 112 s; peak RAM 11.32 GB
  (ru_maxrss, includes memory-mapped file pages); total 1186 s.
  Result: loose 0.5424, tight 0.3244, best_epoch 4 (valid fell after epoch 4).
  NetVLAD++ (sn-spotting README): loose 53.40, tight 11.51 on test.
- Same cell rerun at CONFIG epochs 8 (Colab T4, commit 3306c29): 540 s total, peak
  RAM 10.63 GB, loose 0.5409, tight 0.3215, best_epoch 4. Download took 3 min 35 s.
  GPU runs are not bit-reproducible: same seed gave valid loose 0.5483 vs 0.5425 at
  epoch 4. R11 only requires seeding; CPU runs are exact (E9).
- Valid scoring dominates run time, so CONFIG is epochs 8, eval_every 2
  (Pranav, Dec 18). Estimated sweep ~7.5 h; 2 fps long-window runs ~13-21 min.
  Inference window copies scale with window_s * fps^2; if Colab time runs out,
  build windows on the GPU in train.predict_half.
- State of Part A (Dec 30): sweep finished, 60 of 60 cells. results/sweep.csv is a copy of
  the Drive CSV; figures/partA_sweep.png comes from `python -m src.plot_sweep`.
  Test average-mAP, mean of 3 seeds: loose peaks at 32 s / 1 fps (0.571; 2 fps 0.563),
  tight at 16 s / 1 fps (0.330; 8 s / 2 fps 0.325). 1 fps matches or beats 2 fps from
  16 s up. Loose drops from 32 s to 64 s at every fps.
- src.train falls back to CPU without a warning when Colab gives no GPU. The last 21 cells
  (6 at 0.5 fps, all of 0.25 fps) probably ran that way: 64 s / 0.5 fps took 39 min, not 7.
  Scores match the other seeds, but do not compare train_seconds across cells.
- State of Part B (Dec 30): plan approved by Pranav (YOLO26s-pose under AGPL-3.0, Wikimedia
  Commons clips, raw versus temporal). Order: model speed check, src/clips.py and the
  screening page, then Pranav screens, labels pass 1, poses run, Pranav labels pass 2.
  Done: speed check, clip step, 116 clips cut. Next: Pranav screens in viewer/index.html.
- README.md is the public front page: update its findings and Part B status when they change.
- Pranav is new to these tools: explain at the design level and walk through each labelling step.
- Wikimedia returns HTTP 429 to parallel or fast requests: go one at a time, honour Retry-After.
- SoccerNet `evaluate(dataset=None)` treats every folder under `SoccerNet_path`
  that holds any .json file as a game. So the labels root must hold only
  Labels-v2.json files, predictions go in a separate folder, and
  `EVENT_DICTIONARY=EVENT_DICTIONARY_V2` must be passed explicitly.
- `evaluate(dataset="SoccerNet", split=...)` expects every game of that split on
  disk. Do not use it. Every run, smoke or full, copies the chosen games'
  Labels-v2.json into a temp labels root and calls `evaluate(dataset=None)`
  (SPEC.md, notes for the builder).
- `SoccerNet.utils.getListGames` accepts "train", "valid", "test", "challenge"
  (checked in SoccerNet 0.2.0 source).
