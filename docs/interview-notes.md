# Interview notes

Updated at every commit (CLAUDE.md, Workflow).

**Project in one line:** A study of how much temporal context (window length) and frame rate
matter for spotting actions in soccer video. It uses SoccerNet-v2 pre-extracted features, one
small model, a 5×4 grid with 3 seeds, scored by the official SoccerNet metric.

## Design decisions and trade-offs
- Frame rate axis is 2 / 1 / 0.5 / 0.25 fps. The public features exist only at 2 fps.
  Extracting higher-fps features from raw video would need gated video access and hours of
  GPU, which didn't fit a one-week deadline. The trade-off: the study can't say whether going
  above 2 fps helps.
- Window measured in seconds, not frames. In frames, a 30-frame window is 15 s at 2 fps but
  120 s at 0.25 fps. The two axes would get mixed up and the plot would be uninterpretable.
- One model, one config for every cell. Only the window length, frame rate and seed change
  between cells. Otherwise you'd be measuring tuning effort, not context.
- Official evaluator only, no custom mAP. Numbers stay comparable and nothing is graded by my
  own code.
- Spec written as numbered, testable requirements (R1–R26, edge cases E1–E12). A reviewer
  agent can then check the code against it line by line.

## Challenges
1. A spec bug that would have biased results.
   - S: The first spec draft made the window an even number of frames.
   - T: Catch design flaws before writing code.
   - A: A cold read-through of the spec found that even windows had one fewer future frame
     than past frames. Some small cells saw no future context at all. I switched to a
     symmetric window, W = 2k+1.
   - R: Every cell now spans exactly its stated seconds, except one cell that is documented as
     center-frame only.
2. Label-to-frame mismatch with the scorer.
   - S: The spec rounded label times to frames, but the official scorer floors them.
   - A: I read the scorer's source and changed the binning to match it exactly. I also
     avoided Python's round(), which rounds ties to even.
   - R: At 2 fps, training targets land exactly where the scorer puts ground truth.
3. Undocumented scorer traps.
   - S: Reading the SoccerNet 0.2.0 source showed that evaluate(dataset=None) treats any
     folder containing a .json file as a game. The default mode expects every game of a split
     to be on disk.
   - A: I copy only the chosen games' labels into a temp folder before scoring.
   - R: One scoring path works for both smoke and full runs.
4. Proving the scoring path before building a model.
   - A: I wrote a round-trip test: feed ground truth back in as predictions.
   - R: Loose = 1.0 at every fps and tight = 1.0 at 2 fps. This validated the file format,
     time conversion and folder layout before any ML code existed.
5. Hidden confounds.
   - Negative sampling: At 2 fps, a frame 0.5 s from a goal could be drawn as a "no event"
     example, but not at 0.25 fps. The fix was to exclude frames within 2 s of an event at
     every fps.
   - Stacked halves: Training windows could bleed across the boundary between halves. The fix
     was to clamp each window to its own half, with a test.
6. Silent data shrinkage. A half-finished download would have quietly shrunk the test set.
   Full runs now fail loudly and name the missing game.
7. Scorer cost. Profiling showed about 6 s per call, dominated by nan_to_num inside its
   precision/recall loop. That shaped how often validation is scored.

## Behavioral questions mapped to the stories
- A time you dealt with ambiguous requirements: the interview that produced the numbered spec.
- A trade-off under a deadline: subsampling the 2 fps features instead of extracting new ones.
- A bug you caught before it shipped: the asymmetric window and the label binning.
- Learning an unfamiliar codebase quickly: reading the SoccerNet evaluator source.
- A mistake you made: the even-window draft, caught by review.
- How you ensure quality: test-first development, commits per step, the round-trip test and
  the reviewer agent.

## Results
To be added after the Colab run and the sweep.

## Notes
- In interviews, present the choices you made in the spec interview as your own decisions.
  The AI-assisted workflow can be a talking point in its own right, so don't hide it.
- Two numbers haven't been checked: the 6 s scorer timing comes from one local profile, and
  the ~11 GB storage estimate (docs/partA-e2e-plan.md) is unverified.
