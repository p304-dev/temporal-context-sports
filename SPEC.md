# SPEC: Part A, context window x frame rate sweep

## Purpose
Measure how temporal context and frame rate affect action-spotting accuracy on
SoccerNet-v2. Train one small model, unchanged except for its input, on a grid of
context-window lengths and frame rates. Produce one figure of accuracy across the grid.
Due Dec 24, 2026.

## Fixed inputs
- Data: SoccerNet-v2 pre-extracted features `1_ResNET_TF2_PCA512.npy`,
  `2_ResNET_TF2_PCA512.npy` (512-d, 2 fps) and `Labels-v2.json`, official
  train/valid/test splits. The challenge split is not used.
- Classes: the 17 SoccerNet-v2 action classes, taken from the SoccerNet package's v2
  class dictionary, not hard-coded.
- Metric: SoccerNet's official `SoccerNet.Evaluation.ActionSpotting.evaluate`
  (version 2), average-mAP with `metric="loose"` (5-60 s) and `metric="tight"` (1-5 s).

## Requirements

### Data
- R1. A download script fetches the feature files and `Labels-v2.json` for train, valid
  and test into a directory given by argument. On Colab that is local disk
  (`/content/SoccerNet`), downloaded again each session; Drive holds only results and
  logs. No video is
  downloaded. Nothing under `data/` is committed. `--smoke` downloads 3 games, one per
  split.
- R1a. Game roles come from the official split lists. A full run raises an error if any
  game of the train, valid or test list lacks its feature files or `Labels-v2.json`.
  Only `--smoke` may run on the subset of listed games present on disk.
- R2. Frame-rate subsampling: for target fps `f`, stride `s = 2 / f` must be an integer;
  otherwise raise `ValueError`. Keep native frames `0, s, 2s, ...`. Subsampled frame `i`
  is at time `i / f` seconds.
- R3. The window is symmetric around the center frame. Frames per side
  `k = floor(window_s * f / 2)`, window length `W = 2k + 1`, offsets `-k..+k`. The window
  then spans exactly `window_s` seconds between its first and last frame for every grid
  cell except 4 s x 0.25 fps, where `k = 0` and the window is the center frame alone.
  `window_s <= 0` raises `ValueError` (my call, replaces an asymmetric even-W draft).
- R4. Offsets before the start or after the end of a half are filled by repeating the
  first or last frame of that half (my call).
- R5. Label to frame, binned the way the evaluator bins ground truth: event at
  `position` ms in half `h` first maps to native 2 fps frame `n = int(position * 2 / 1000)`,
  then to subsampled frame `floor(n / s + 0.5)` of half `h`, clipped to
  `[0, n_frames - 1]`. At 2 fps this equals the evaluator's bin exactly. Do not use
  Python `round()` (it rounds ties to even).
- R6. Targets are multi-label: one 0/1 per class per frame. Several events on the same
  subsampled frame set several classes. A frame with no event is all zeros (my call).
  Events with `visibility: "not shown"` are positives too, because the headline
  average-mAP counts them as ground truth.

### Model
- R7. One architecture for every cell: two 1D temporal conv layers over the window's
  features, then max-pool over offsets `<= 0` and, separately, over offsets `>= 0`
  (the center frame is in both), concatenate, and a linear layer to 17 logits.
- R8. The parameter count does not depend on window length or fps.
- R9. Hyperparameters (layer widths, kernel, optimizer, learning rate, batch size, max
  epochs, NMS window) are one shared config. Only `window_s`, `fps` and `seed` change
  between cells. No per-cell tuning.

### Training and selection
- R10. Each epoch samples every frame that has at least one event, plus an equal number of
  random negative frames, drawn with the run's seeded RNG. Frame `j` is excluded from
  negatives if `|j - i_event| / f <= 2` seconds for any event frame `i_event` (from R5) in
  that half. This excludes +-4 frames at 2 fps and only the event frame itself at
  0.25 fps, so the negative pool follows one rule in seconds at every fps (my call).
- R11. The seed sets Python, NumPy and PyTorch RNGs. Seeds are {0, 1, 2} for every cell.
- R12. The checkpoint is chosen by loose average-mAP on valid, then scored once on test.

### Inference and evaluation
- R13. Inference scores every subsampled frame of every half. Per class, peaks are kept
  with non-maximum suppression over a window fixed in seconds, the same for every cell
  (default 30 s, the NetVLAD++ value; my call).
- R14. A prediction at subsampled frame `i` is written with `position = round(i / f * 1000)`
  ms and the matching half and `gameTime`, in the per-game file format that `evaluate()`
  reads. Evaluation always goes through `evaluate()`; no custom mAP.
- R15. Each run records both loose and tight average-mAP on test.

### Sweep
- R16. Grid: `window_s` in {4, 8, 16, 32, 64} x `fps` in {2, 1, 0.5, 0.25} x `seed` in
  {0, 1, 2} = 60 runs.
- R17. Each finished run appends one row to the results CSV with columns `window_s,
  fps, seed, k, loose_amap, tight_amap, best_epoch, train_seconds`. A row is written only
  after its test score exists. The CSV path is an argument (default
  `results/sweep.csv`); on Colab it points to Google Drive so resume survives a reset.
- R18. Re-running the sweep skips every `(window_s, fps, seed)` already in the CSV. A run
  that crashes leaves no row, and its cell runs again. Only one process writes the CSV
  at a time. When the sweep is done, the final CSV is copied to `results/sweep.csv` and
  committed (my call).
- R19. The sweep can run one subset of the grid per call (e.g. by fps), so it fits Colab
  sessions. Subsets run one after another, not in parallel.
- R19a. Budget: the full 60-run sweep should finish in about 10 h on a Colab T4, about
  10 minutes per run on average. Single long-window runs at 2 fps may take longer. Features may be held in memory as float16 (my call).
  Step 8 decision: features stay float32. Feature files are memory-mapped; only the
  stacked train features are copied into RAM, so peak RAM fits standard Colab (~12.7 GB).

### Figure
- R20. A plot script reads `results/sweep.csv` and writes `figures/partA_sweep.png`. The
  figure is never edited by hand.
- R21. Two panels: loose average-mAP (left, headline) and tight average-mAP (right).
  x = window seconds on a log2 axis with ticks 4-64. One line per fps showing the seed
  mean, with a shaded min-max band over seeds. Axis labels and a legend name fps.

### Smoke mode and tests
- R22. A synthetic-data writer creates a few short fake games in the real on-disk layout:
  `*_ResNET_TF2_PCA512.npy` (512-d, 2 fps) and `Labels-v2.json` with planted events whose
  features differ from background.
- R23. Every script has `--smoke`, which runs on CPU in about 2 minutes. `--smoke` uses
  synthetic games unless `--data_dir` is given; then it uses the listed games present
  on disk (R1a). Sweep smoke runs a reduced grid (at least 2 windows x 2 fps x 1 seed)
  end to end through `evaluate()`, then makes the plot.
- R24. Smoke mode never writes to `results/sweep.csv` or `figures/partA_sweep.png`.
- R25. `python -m pytest tests -q` covers edge cases E1-E12 and runs the sweep smoke
  path.
- R26. A Colab notebook has only a few cells (install, mount Drive, download, run sweep,
  plot), each calling scripts in `src/`. The download cell writes to `/content`; Drive is
  mounted only for logs and the results CSV.

## Edge cases (each needs a test)
- E1. fps that does not divide 2 (e.g. 0.3) raises `ValueError` (R2).
- E2. `k` and `W` match R3 for all 20 grid cells (e.g. 4 s @ 2 fps gives k = 4, W = 9;
  4 s @ 0.25 fps gives k = 0, W = 1); `window_s <= 0` raises `ValueError`.
- E3. `W = 1`: window is the center frame only; both pooled halves equal that frame (R3, R7).
- E4. Center frame 0 and last frame: window has length W, padded by repetition (R4).
- E5. Event position past the end of the features maps to the last frame (R5 clip).
- E6. Two events on the same subsampled frame give a two-hot target (R6).
- E7. Round trip: for each grid fps, a label's subsampled frame (R5) written back as ms
  (R14) lands in the evaluator's 2 fps bin within its tolerance; at 2 fps it lands in
  exactly the same bin. Includes a tie case (n / s ending in .5).
- E8. Parameter count is equal for W = 1 and W = 129 (R8).
- E9. Same seed and cell on CPU gives identical metrics twice (R11).
- E10. Resume: with a CSV holding some rows, the sweep runs only the missing cells; a
  simulated crash mid-run writes no row (R18).
- E11. Negative exclusion (R10): one isolated event excludes exactly 9 frames (event +-4)
  at 2 fps and exactly 1 frame at 0.25 fps; no sampled negative violates the rule.
- E12. A full (non-smoke) run with one listed game missing raises an error naming that
  game (R1a).

## Non-goals
- Frame rates above 2 fps or new feature extraction from video.
- Other feature sets, the challenge split, ball-action spotting.
- Matching published NetVLAD++ numbers or state of the art.
- Per-cell hyperparameter tuning.

## Anti-goals (would make the result wrong even if the code runs)
- Window defined in frames, which mixes the two axes.
- Different hyperparameters or model size across cells.
- A mAP computed outside the official evaluator.
- A figure that cannot be regenerated from `results/sweep.csv`.

## Known results this design produces on purpose
- Tight mAP will be low at 0.5 and 0.25 fps, because predictions can only land on a
  2-4 s grid. That contrast with the loose panel is part of the finding.
- The 4 s x 0.25 fps cell sees no context beyond its own frame (R3).

## Notes for the builder
- Every run, smoke or full, evaluates the same way: copy `Labels-v2.json` of the chosen
  games into a temp labels root (keeping each game's relative path), write predictions
  to a separate folder, then call `evaluate(dataset=None,
  EVENT_DICTIONARY=EVENT_DICTIONARY_V2, ...)`. Reason: `evaluate()` treats every folder
  holding a .json file as a game, and `dataset="SoccerNet"` needs every game of a split
  on disk.
- `SoccerNet.utils.getListGames` accepts `"valid"` (checked in SoccerNet 0.2.0 source).

## Left to the builder
File and module names under `src/`, layer widths, optimizer and learning rate, max epochs,
batch size, how often valid is scored, synthetic-data details beyond R22.

# SPEC: Part B, pose failures on short sports clips

## Purpose
How often does an existing pose model fail on a prominent athlete under occlusion, motion
blur or a fast camera pan, and does a little temporal context applied after the model
reduce those failures? No training, and no tuning on the labels: every threshold below is
fixed before labelling. There is no deadline; do not cut scope for time.

## Requirements

### Clips (src/clips.py)
- P1. Candidates are video files in the Wikimedia Commons categories "Videos of X" for
  association football, basketball, volleyball, ice hockey, tennis, athletics, handball,
  and in their direct subcategories. Requests are sequential, honour Retry-After, and send
  a generic User-Agent with no personal or project details.
- P2. Automatic filter: height >= 720, duration >= 8 s, size <= 300 MB, licence CC0, public
  domain, CC BY or CC BY-SA, and recording year, if given, >= 1980. ffprobe duration
  overrides Commons metadata.
- P3. Order: sort by page ID, shuffle within each sport with seed 0, then take sports in
  turn. Each file offers up to 2 non-overlapping 5 s windows, seeded by clip ID. At most 8
  candidates per uploader are offered. At most 4 accepted clips per uploader and 3 per event.
  An event is one uploader on one recording day, or without a date one title minus its
  numbering; it is checked by hand before labelling.
- P4. Pranav accepts or rejects candidates in that order until 30 are accepted. Reject
  reasons: `no_play` (interview, crowd, stadium, animation), `archive` (historical film),
  `minor` (school or youth, or athletes look under 18), `cut` (an edit inside the window),
  `small` (no athlete at least 1/6 of the frame height). Training and warm-ups count as play
  if athletes are moving; a huddle or people only standing is `no_play`. Titles that name a
  youth team in any language (U18, "kadetinje", "mladi") are `minor`. "Too hard" and "too easy" are not
  reasons. The script itself rejects files that turn out to break P2 or P6 (`filter`), and the
  page skips clips over a P3 cap (`skip`). A failed download is retried, never rejected.
  Screening is committed before any pose model runs on a candidate.
- P5. If fewer than 30 pass, relax in this order and record it: 3 windows per file; 6 clips
  per uploader; height >= 480. Under 20, ask Pranav for self-filmed clips of consenting adults.
- P6. Each window is cut to H.264 MP4, constant 25 fps, exactly 125 frames, no audio, height
  at most 720. Each source file is downloaded once, one at a time, waiting as long as the server
  asks, and checked against its listed SHA-1; cutting reads the local copy. Media stays under data/partB/ (gitignored).
- P7. results/partB_clips.csv is committed with every candidate: clip_id, order, sport,
  event, title, page_url, file_url, sha1, author, licence, licence_url, start_s, decision,
  reason. `python -m src.clips --cut` rebuilds the clips from it.

### Poses (src/pose.py, src/smooth.py)
- P8. YOLO26s-pose runs on every frame independently, with no tracker. All people and all 17
  COCO keypoints with scores are saved to data/partB/poses/raw/<clip_id>.json. Reruns skip
  finished clips; files are written under a temp name, then renamed.
- P9. The temporal version uses only the P8 file. People are linked between frames by greedy
  box IoU >= 0.3. A track survives up to 10 frames without a detection and is re-linked by
  the same IoU test against its last box. Each joint is the median over a centred 5-frame
  window, using joints with score >= 0.3. Gaps of at most 10 frames, in one joint or in the
  whole person, are filled by linear interpolation; a filled joint gets the lower score of
  its two neighbours, so P10 draws it. Nothing is extrapolated past the ends of a track.
- P10. Both versions draw a joint only if its score is >= 0.3.

### Labels (all human, by Pranav, in the browser page)
- P11. The unit is one target athlete at one judged frame. Judged frames are 20, 62 and 104,
  so 30 clips give 90 units. The target is the athlete in play who is tallest on screen at
  frame 20 (tie: leftmost), followed at 62 and 104. Pranav clicks the target on the raw
  frame, so athletes the model misses still count.
- P12. Pass 1 shows raw video only, never a skeleton, and loops the 1 s around the judged
  frame. Conditions, any number per unit:
  `occlusion`: another person or object hides at least one of the target's 12 body joints
  (shoulders, elbows, wrists, hips, knees, ankles); self-occlusion does not count.
  `blur`: smearing makes at least one of those joints impossible to place within the width
  of the limb. `pan`: a fixed background point moves at least a quarter of the frame width
  within that 1 s. `unusable`: no part of the target is visible.
  Export: results/partB_conditions.csv, committed before pass 2, which refuses to run
  without a complete, valid file.
- P12a. After pass 1 and before any pose result is seen, if a condition covers fewer than 5
  events, more clips are added in the P3 order, up to 40 in total. Never after pass 2 starts.
- P13. Pass 2 shows the judged frame with the target marked and every skeleton drawn, plus a
  key to hide them. One version per screen, seeded random order, version name hidden.
  Failure if `missing` (no skeleton on the target), `wrong_person` (the skeleton mixes the
  target with someone else) or `joints` (at least 2 of the 12 joints Pranav can see are
  absent or more than half a head-height off). Hidden joints are not judged. 20 random
  screens repeat at the end to measure self-agreement. Export: results/partB_failures.csv.
- P13a. Three practice clips, excluded from the study, go through both passes first.
  Definitions may be clarified there, then are frozen.
- P14. Model confidence is never used as a label. Nothing automatic is reported as a
  condition or a failure.

### Rates and figure (src/plot_partb.py)
- P15. Rate = failed units / usable units with that condition, for raw and temporal. Rows:
  all, no condition, occlusion, blur, pan. Overlapping conditions count in each row.
  `unusable` units leave every denominator and are counted. Repeats measure agreement only.
- P16. 95% percentile bootstrap, 10,000 resamples, seed 0, resampling events, because clips
  of one match are correlated. Under 5 events, or a rate of exactly 0% or 100%: hollow
  marker, no interval. Each row shows failed/usable and its number of events. The paired
  temporal minus raw difference for "all" uses the same resamples.
- P17. Outputs: results/partB_rates.csv and figures/partB_failures.png (dot plot in the Part A
  style). Text says "associated with", not "caused by". Smoother motion is not reported as
  better accuracy.

### Viewer (viewer/index.html, src/build_viewer.py)
- P18. One static page, plain HTML and JavaScript, no server, opened by double-click. Data
  comes from generated .js files under data/partB/viewer/. Modes: screening, pass 1, pass 2,
  and viewer (video beside its synced skeleton, raw/temporal toggle, labels, credits).
  Progress is kept in localStorage and exported as CSV. Commons text is shown with
  textContent. Missing clips show the command that rebuilds them.

### Smoke and tests
- P19. Every script has --smoke: CPU, about 2 minutes at most, writing only to a temp dir.
- P20. Tests need no network and no weights. They cover ordering and caps, bad metadata
  durations, 125-frame cuts, frames with nobody in them, P9 (spike removed, 10-frame joint and
  whole-person gaps filled, 11-frame gaps not, no extrapolation, two people not merged), P15
  and P16 denominators and event resampling, and errors on incomplete or duplicate labels.

## Limitations to report
One labeller; about 90 units, so wide intervals; the tallest athlete is the easy case; Commons
clips are not a random sample of sports video; 0.2 s smoothing is a different kind of temporal
context from Part A's 4-64 s windows.
