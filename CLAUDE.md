# Goal
Study what temporal context buys in sports video. One repo, two parts:
- Part A (Dec 18-24): train a small temporal action-spotting model on
  SoccerNet's pre-extracted features and labels. Sweep context window size
  x frame rate. Output: one plot of accuracy across the sweep.
- Part B (Dec 26-Jan 1): run an existing pose/motion model on ~30 short
  sports clips. Label failures (occlusion, motion blur, fast camera pans),
  report failure rates, and build a browser viewer showing each clip next
  to its recovered skeleton.
Ships: two figures, the viewer demo, a one-page write-up, a 2-min video.

Part A spec: SPEC.md (requirements R1-R26 plus R19a, edge cases E1-E12, plus R1a).
It is the source of truth for Part A; change SPEC.md first if a decision changes.

# Rules
- Part B uses existing models only. No training.
- Heavy runs go on Colab (GPU). Keep notebooks to a few cells that call
  scripts in src/; all logic lives in src/ so it can be read and tested here.
- Every figure in figures/ comes from a script, never edited by hand.
- Every script has a small CPU mode (e.g. --smoke) that runs in ~2 minutes.

# Workflow
- Before starting a new task: update this file to reflect what changed, then
  commit by path (no `git add -A`).
- A subagent drafts the prompt for the next task. Pranav approves it before it runs.
- After a feature, run the `reviewer` agent (.claude/agents/reviewer.md). It
  cannot run git, so list the changed files in its prompt.

# Commands
- Install: pip install -r requirements.txt
- Tests: python -m pytest tests -q
(Fill in the sweep and viewer commands once they exist.)

# Gotchas
- SoccerNet features and any raw video stay out of git (data/ is gitignored).
- SoccerNet raw videos need a Hugging Face access request that Pranav does
  himself; Part B can use self-filmed clips instead.
- Local Python is 3.15.2. torch 2.16 and SoccerNet 0.2.0 (with all its deps)
  have 3.15 wheels. Do not pin torch in requirements.txt: Colab ships its own.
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
