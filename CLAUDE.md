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

# Rules
- Part B uses existing models only. No training.
- Heavy runs go on Colab (GPU). Keep notebooks to a few cells that call
  scripts in src/; all logic lives in src/ so it can be read and tested here.
- Every figure in figures/ comes from a script, never edited by hand.
- Every script has a small CPU mode (e.g. --smoke) that runs in ~2 minutes.

# Commands
- Install: pip install -r requirements.txt
- Tests: python -m pytest tests -q
(Fill in the sweep and viewer commands once they exist.)

# Gotchas
- SoccerNet features and any raw video stay out of git (data/ is gitignored).
- SoccerNet raw videos need a Hugging Face access request that Pranav does
  himself; Part B can use self-filmed clips instead.
