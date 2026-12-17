# 2-minute video: script

About 270 words of narration (~2 min at a calm pace). One figure per scene, full screen.
Record the screen with the figure open and read the text; no editing needed.

| Time | On screen | Say |
|---|---|---|
| 0:00–0:15 | `figures/examples.png`, column 2 only (damaged images) | Scanning-probe microscopes lose pixels: torn regions, aborted scans, skipped lines, dust. Our goal: fill the gaps, say how sure we are of every pixel, and find how few lines a microscope really needs to scan. |
| 0:15–0:40 | `figures/large_holes.png` | We trained a conditional diffusion model that draws 16 plausible reconstructions per image: the median is the answer, the spread is the uncertainty. Deep inside large holes a network has little to go on, so we blend it with a smooth biharmonic fill that takes over away from the measured pixels. |
| 0:40–1:00 | `figures/psnr_by_damage.png` | On the 736 test images, from sessions never seen in training, this hybrid reaches 41.0 dB PSNR and SSIM 0.96, against 36.9 dB for plain interpolation. It is best on almost every damage type; only on the very largest holes does the smooth fill stay slightly ahead. |
| 1:00–1:20 | `figures/examples.png`, columns 4 and 5 | The uncertainty is honest: it lights up exactly where the true error is. And it is calibrated: when we promise 90 %, 90.8 % of the true values fall inside. |
| 1:20–1:40 | `sweep_lines.png` | How few lines are enough? Keeping only one row in eight, a scan eight times faster, we still reconstruct at 39.6 dB, and evenly spaced rows always beat random ones. |
| 1:40–2:00 | `next_frame.png` | For live time-lapses we simulated the microscope frame by frame. The best policy: shift the scanned rows by one line every frame, and reuse the previous frame only where the new rows confirm it. Copying it blindly loses up to 6 dB because cells move. Code and full results are on GitHub. |

Check before upload: text in the figures is readable at the video resolution (zoom in if needed).
