# Which rows to scan in the next frame (challenge 1.3)

The challenge asks to "predict which lines can be skipped in the next frame, using the previous frames
and its uncertainty". We simulate a live scan of whole time-lapse sessions, without any training.

Script: [`inpainting/next_frame.py`](inpainting/next_frame.py) (CPU, a few minutes per session).

## Setup

- **Sessions** (frames in time order, about 8.3 min apart, sometimes 2–6 intervals when a frame is
  missing): val `timelapse_2020-06-04_to_05` (64 frames) to choose the settings, test
  `timelapse_2020-06-16_to_17` (57 frames), plus the long `timelapse_2020-06-09_to_11` (270 frames) as an
  extra check (no learning involved, so using it is fair).
- **Budget:** 1 row in 8 (25 of 200 rows) or 1 in 16 per frame. The first frame is scanned in full.
- **No cheating:** each frame is rebuilt from its own scanned rows and the previous *reconstruction*,
  never the true previous frame, so errors can build up as on the instrument.
- **Score:** official `evaluate.py` metrics on the rows not scanned, every frame but the first.

**Row selection** (same number of rows for all):

| Selection | Rows scanned |
|---|---|
| `fixed` | every k-th row, always the same rows |
| `shifted` | every k-th row, shifted by one row each frame: every row is refreshed every k frames |
| `guided` | 75 % of the budget on an evenly spread backbone (shifted each frame), scanned first; it shows where the sample changed since the previous reconstruction. The other 25 % go to the rows with the largest estimated change plus a bonus for rows not scanned for a long time |

**Reconstruction:**

| Reconstruction | How |
|---|---|
| `single` | this frame's rows only, linear interpolation down each column |
| `temporal_full` | previous reconstruction (re-aligned by an integer shift search) with the difference measured on the scanned rows added: the naive way to reuse the past |
| `temporal` | interpolation of this frame's rows **plus the detail of the previous reconstruction, weighted by a local trust map**. The trust is fitted on the frame itself: half of the scanned rows are hidden, rebuilt from the others, and we measure how much the previous frame's detail helps predict them (least squares, smoothed over space). High where nothing moved, low where cells changed. Falls back to `single` if the scanned rows no longer match the previous frame (scene change, e.g. the 145 px jumps seen in the data) |

`guided` settings (backbone share 0.75, age weight 1) were chosen on the val session only.

**Max unscanned gap** (`--max-gap`, inference only, default 0.125 = H/8 = 25 rows): after any selection,
no run of unscanned rows may be longer than this fraction of the frame height, so no large block is left
to be predicted blind. The rows are moved, with the budget unchanged, keeping as many of the chosen rows
as possible (then the highest scored ones). If the budget is too small to meet the gap (e.g. 1 in 16 = 12
rows with H/16 = 12 rows needs ~15), the fewest extra rows needed are scanned and `rows_scanned` shows it.
`--max-gap 0` turns it off. The same option is in `eval_sequence.py` (closed-loop diffusion rollout,
`MAX_GAP` in `run_sequence.sh`) and in the viewer's Scan Planner ("Max skipped run"). The results below
were computed before this option existed.

![PSNR per frame on the test session](next_frame.png)

## Results (mean PSNR on the rows not scanned, dB)

| Session | Rows | fixed / single | shifted / single | shifted / temporal_full | **shifted / temporal** | guided / temporal |
|---|---|---|---|---|---|---|
| val (64 frames) | 1 in 8 | – | 34.63 | 33.47 | 35.35 | **35.63** |
| val | 1 in 16 | – | – | – | 31.75 | **31.92** |
| **test** (57 frames) | 1 in 8 | 41.34 | **42.62** | 36.85 | 42.55 | 42.52 |
| **test** | 1 in 16 | 37.71 | 39.41 | 34.50 | **40.19** | 39.55 |
| train (270 frames) | 1 in 8 | 34.00 | **34.90** | 29.80 | 34.67 | 34.66 |
| train | 1 in 16 | 30.21 | **31.67** | 27.51 | 31.55 | 31.16 |

Worst frame of the test session at 1 in 8: 36.68 dB for `shifted`, **39.32 dB for `guided / temporal`**.

## What it tells us

- **Shift the scanned rows at every frame.** It is the clearest and cheapest gain: +1.3 dB (1 in 8) and
  +1.7 dB (1 in 16) over always scanning the same rows on the test session, and on every session. Every
  row is then measured at least every k frames, so nothing goes stale.
- **Copying the previous frame is harmful** (`temporal_full`, −2 to −6 dB, getting worse over time): the
  cells move, and their old detail in the wrong place adds error that builds up frame after frame.
- **Reusing it only where it is confirmed works**: the trust map removes that drift entirely and helps
  when rows are scarce: +0.8 dB at 1 in 16 on test, +0.7 dB at 1 in 8 on val. Where the sample changes
  a lot (train session, test at 1 in 8) it is neutral, within 0.2 dB: it is safe to leave on.
- **Targeting the rows does not beat evenly spread rows on average** (+0.3 dB on val, −0.1 to −0.6 dB on
  test and train). Moving rows towards the changes leaves larger gaps elsewhere, and with ~8 minutes
  between frames the changes are spread over the whole image. It does **protect the worst frames**
  (39.3 against 36.7 dB on test at 1 in 8), useful when a cell moves fast in one place.
- **Answer to the challenge question:** with our data, the best policy for the next frame is to scan
  evenly spaced rows shifted by one row each frame, and to fill the rest with the trusted part of the
  previous frame. This keeps 42.6 dB at 1 row in 8 and 40.2 dB at 1 row in 16 on the test session, i.e.
  a scan 8 to 16 times faster.

## Limits and next steps

- The reconstruction here is a simple interpolation. Putting the diffusion model (or the hybrid) in the
  loop should add the ~1 dB it gains over interpolation in the [line sweep](SWEEP-LINES.md), and gives a
  real calibrated uncertainty instead of the change estimate used to guide the rows.
- The first frames after the full scan are much better (see the plot): a full refresh every N frames
  could be part of the policy.
- One session per split: the conclusions about `guided` are not significant beyond the trend.
