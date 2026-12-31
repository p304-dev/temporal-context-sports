# Interview notes

Updated at every commit (CLAUDE.md, Workflow).

## Who did what (say this plainly if asked)
- Pranav chose the project, answered the design questions behind the spec, approved each plan,
  made the trade-off calls marked "Pranav" below, and ran the Colab sweep. Pranav will label
  the Part B clips.
- Claude (an AI coding agent) wrote the code, tests and most of the spec text, and found most
  of the bugs. A second AI agent reviews each feature against the spec.
- "We" below means that pair. Do not say "I wrote" or "I read the source" about code.
  "I directed an AI agent, and here is how I checked its work" is true and holds up.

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
- Official evaluator only, no custom mAP. Numbers stay comparable and nothing is graded by our
  own code.
- Each of the 60 runs starts in a fresh process. One run's memory use or crash cannot affect
  the next, and any single run can be repeated alone.
- Pranav chose to download the 11 GB of features again in each Colab session. Google Drive
  holds only logs and results. The cost is 2-4 minutes per session.
- Events marked "not shown" on camera still count as real events in training, because the
  official score counts them too. The model is trained on what it is graded on.
- Spec written as numbered, testable requirements (R1–R26, edge cases E1–E12). A reviewer
  agent can then check the code against it line by line.

## Challenges
1. A spec bug that would have biased results.
   - S: The first spec draft made the window an even number of frames.
   - T: Catch design flaws before writing code.
   - A: A cold read-through of the spec found that even windows had one fewer future frame
     than past frames. Some small cells saw no future context at all. We switched to a
     symmetric window, W = 2k+1.
   - R: Every cell now spans exactly its stated seconds, except one cell that is documented as
     center-frame only.
2. Label-to-frame mismatch with the scorer.
   - S: The spec rounded label times to frames, but the official scorer floors them.
   - A: Claude read the scorer's source and changed the binning to match it exactly, and
     avoided Python's round(), which rounds ties to even.
   - R: At 2 fps, training targets land exactly where the scorer puts ground truth.
3. Undocumented scorer traps.
   - S: Reading the SoccerNet 0.2.0 source showed that evaluate(dataset=None) treats any
     folder containing a .json file as a game. The default mode expects every game of a split
     to be on disk.
   - A: The code copies only the chosen games' labels into a temp folder before scoring.
   - R: One scoring path works for both smoke and full runs.
4. Proving the scoring path before building a model.
   - A: Before any model, a round-trip test: feed ground truth back in as predictions.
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

8. The data did not fit in memory.
   - S: Loading every feature file at 2 fps would have peaked near 18 GB. Free Colab has 12.7.
   - A: Pranav chose to stay on standard Colab. The code now leaves the files on disk and reads
     pieces when needed (memory mapping); only the training features sit in RAM.
   - R: Measured peak was 11.35 GB at most. All 60 runs fit.
9. The first full run was too slow to repeat 60 times.
   - S: One run took 1,186 s. Checking accuracy on the validation matches used most of it, and
     the best version came at pass 4 of 20.
   - A: Pranav approved 8 passes instead of 20, checked every 2.
   - R: 540 s, with nearly the same score (loose 0.541 against 0.542).
10. A tool overwrote our work.
   - S: Colab's "Save a copy in GitHub" put an old notebook over the sweep notebook on main.
   - A: Found it in the git history, restored the file, and wrote the trap into CLAUDE.md.
   - R: No code was lost, and it did not happen again.
11. Sessions died in the middle of the sweep.
   - S: Paid credits ran out, and free Colab disconnected with 39 of 60 runs done.
   - A: The design expected this. Each run is saved to Google Drive as one row when it
     finishes, a rerun skips finished rows, and a half-written row is cut off.
   - R: Each disconnect cost only the run in progress. All 60 finished.
12. A silent slowdown and a wrong estimate.
   - S: The last session was estimated at 2 hours and was heading for about 6.
   - A: Comparing the same setting across sessions showed 39 minutes against 7. The code
     falls back to the CPU without a warning, so the session probably had no GPU. We compared
     scores with the other repeats, found them in line, and let it finish.
   - R: Results were kept, but run times are not compared across runs. Lesson: a fallback
     should announce itself. This one still does not.
13. Part B: the clip source looked fine on paper.
   - S: The plan relied on 108 Wikimedia videos that passed an automatic filter. Pranav asked
     for a careful second check before building.
   - A: We looked at preview images instead of trusting titles. Only about 15-20 of 77 looked
     usable; the rest were interviews, crowds and film from 1900. We added subcategories.
   - R: 204 candidate clips from 54 uploaders, before Pranav's own screening.
14. Part B: two design flaws caught before any code.
   - Clips from one match are alike, so counting them as independent would make the results
     look more certain than they are. We now group by event.
   - The first smoothing rule could never fix a person who vanished for a few frames, which is
     one of the failures it was meant to fix. It now bridges gaps of up to 10 frames.
15. Part B: the website blocked us.
   - S: Fetching many previews at once got HTTP 429, "too many requests".
   - A: Searches now go one at a time and wait as long as the server asks. That fixed the
     search, but cutting clips straight from the web was blocked too, because each cut sends
     many small requests. Now each video is downloaded once, spaced out, and cut locally.
   - R: The full search finished. When the clip downloads were blocked, the script stopped after
     three failures and rejected nothing, which is the behaviour added after the review (19).
     After the change, a second run got all 60 videos in 67 minutes: 57 clips, 3 too short.
     The next batch also had no failed downloads: 116 clips were then ready to screen.
16. Part A: the same run gave slightly different scores.
   - S: Repeating one setting with the same seed on Colab's GPU gave a validation score of
     0.5483 once and 0.5425 the other time.
   - A: We checked that CPU runs repeat exactly, so the difference comes from the GPU, not from
     a bug in how randomness is set. We wrote the limit down instead of claiming exact repeats.
   - R: Every setting is run 3 times, and the plot shows the spread.
17. Part A: the crash protection had its own crash risk.
   - S: After a crash, the sweep cleaned up a half-written last row by rewriting the whole
     results file. The review step pointed out that a second crash during that rewrite could
     lose every finished run.
   - A: It now cuts off only the broken last row and never rewrites the rest.
   - R: Results survived several real disconnects (11).
18. Part A: a memory estimate that was too low.
   - S: After the memory fix (8) we expected a peak of about 7-8 GB.
   - A: We logged the real peak in every run instead of trusting the estimate.
   - R: It measured up to 11.35 GB. That fits in 12.7, with less room than planned. The figure
     includes file pages the system can release, so it overstates the real need.
19. Part B: passing tests did not mean the page was safe.
   - S: The page for choosing clips and its script passed all 8 tests. The reviewer agent then
     listed 14 problems. The worst: opening the page while its data file was missing erased
     every choice, and a dropped internet connection rejected good clips for good.
   - A: Claude fixed the ones that could lose choices or bias which clips are used, raised the
     tests to 18, and clicked through the page in a real browser with made-up clips.
   - R: Saved choices survived the missing file, double-clicks and a second open tab. A few
     smaller points were left, such as relaxing the clip rules by script if too few clips pass.
20. Part B: the rules for choosing clips had gaps.
   - S: Claude looked at one still from each of the 57 real clips before Pranav started. Some showed
     warm-ups or team huddles, which the rules did not cover. Some youth matches were
     marked as youth only in Slovenian ("kadetinje", "mladi").
   - A: Claude wrote both cases into the spec and onto the page before any clip was chosen, so
     the rule could not be bent to fit a clip.
   - R: Every clip is judged by the same written rule.

## The public README
- Pranav asked for it once Part A was finished. It leads with the figure because the plot is the result.
- It states the limits next to the findings: the best setting was read off the test scores, and
  there are only 3 seeds. It also says that an AI agent wrote the code, to match these notes.

## Behavioral questions mapped to the stories
- Ambiguous requirements: the interview that produced the numbered spec.
- A trade-off under limits: subsampling 2 fps features (decisions), 8 passes (9).
- A bug caught before it shipped: asymmetric window (1), label binning (2), event grouping (14).
- A failure or mistake: even-window draft (1), wrong time estimate and silent CPU (12), low memory
  estimate (18).
- Something went wrong outside your control: disconnects (11), overwritten notebook (10).
- You pushed back or asked for a second look: the clip source (13).
- Limited resources: memory (8), free GPU time (9, 11).
- A time review caught what tests missed: crash cleanup (17), the clip page (19).
- How you ensure quality: tests first, the round-trip test (4), the reviewer agent, human labels.

## Resume grilling: likely questions and honest answers
- "Did you write this code?" No. I directed an AI agent: I set the question, approved the
  designs and made the trade-offs. I can explain every design choice and how it was checked.
- "Then how do you know it is right?" Perfect answers fed through the official scorer score
  1.0 (loose). Tests cover the edge cases, and a separate reviewer checks against the spec.
- "What did you find?" More context helps up to about 32 s, then hurts. Exact timing prefers
  8-16 s. 1 fps does about as well as 2 fps from 16 s up.
- "Why does 64 s get worse?" Not tested. A likely reason is that nearby unrelated events
  blur the signal, because the model keeps only the strongest response on each side.
- "Why such a simple model?" The question is about context, not the best score. A small model
  with fixed settings makes the window and frame rate the only things that change.
- "Why 3 seeds?" Training is partly random. Three repeats show how much of a gap is luck. It
  is few, so small gaps such as 0.571 against 0.563 should not be called real.
- "Did you beat published results?" Do not claim it. The best cell (loose 0.571) is above the
  NetVLAD++ figure in the SoccerNet README (53.4), but it was the best of 20 cells on the test
  set, and the two setups were not matched.
- "Weakest part?" One sport, one small model, at most 2 fps, and the 4 s / 0.25 fps cell sees
  a single frame, so it has no context.
- "Your resume says 40.5% to 57.1%. Percent of what?" Loose average-mAP on the 100 test matches at
  1 fps, mean of 3 seeds, going from a 4 s to a 32 s window. It is a score for finding and ranking
  events, not the share of guesses that were right. It is a gain of 16.6 points.
- "You say 1 fps matched 2 fps. Is it better?" No. 57.1 against 56.3 is too close to call with 3
  seeds. The point is that half the frames did about as well. At 4 s and 8 s, 2 fps was better.
- "How did you know 8 epochs were enough?" One 20-epoch test run (16 s, 2 fps) peaked at epoch 4.
  In the sweep, only 1 of 60 runs was still best at the last epoch, so longer training might gain a
  little at most. We did not test that.
- "Are your results reproducible?" On a CPU, exactly. On a GPU, closely but not exactly (16),
  which is one reason for 3 repeats.
- "Why label by hand in Part B?" A model cannot grade itself. Its confidence says how sure it
  is, not whether it is right. Conditions are labelled before the skeletons are shown, so
  the model's mistakes cannot influence them.

## Results
Part A, 60 of 60 runs, 100 test matches, mean of 3 seeds (results/sweep.csv):
- Loose average-mAP is best at 32 s / 1 fps: 0.571 (2 fps: 0.563). At 1 fps it rises from
  0.405 at 4 s and falls to 0.536 at 64 s.
- Tight average-mAP is best at 16 s / 1 fps: 0.330 (8 s / 2 fps: 0.325).
- Average-mAP is not "percent of guesses that were right". It combines finding events,
  avoiding false alarms and ranking confident guesses first.

Part B: no results yet.

## Notes
- In interviews, present the choices you made in the spec interview as your own decisions.
  The AI-assisted workflow can be a talking point in its own right, so don't hide it.
- The 6 s scorer timing (7) comes from one local profile.
