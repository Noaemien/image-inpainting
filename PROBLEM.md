**1.3. Fill the Gaps: Probabilistic Inpainting and Scan Prediction (Zahra and Aditya)**

**Challenge**
Scanning microscopes are slow, and scans often have missing lines or damaged regions. One way to speed them up is to measure only part of the image and fill in the rest by inpainting, without losing the real information in the sample. On live biological samples the cells move and change between frames, so the parts to skip must be predicted again for every frame. Build a method that fills the missing parts of SPM, SICM and STEM images, stays faithful to the measured data, says how confident it is, and predicts which lines can be skipped in the next frame.

**Input**
Clean SPM/SICM and STEM images from several datasets, plus a masking tool with 12 damage types (missing lines, pixel runs, holes, dust, aborted scans…) at any damage level. From these master images, teams build their own training and test sets with the masking tool, keeping the test images separate from training.

**Expected output**
A method that:
• reconstructs the masked regions (core task);
• gives a map of how confident it is in each pixel (or several possible reconstructions) and proves its quality on the missing pixels with MSE, PSNR, SSIM and correlation;
• gives the best reconstruction from the fewest scanned lines;
• predicts which lines can be skipped in the next frame, using the previous frames and its uncertainty;
• shows how the skipping pattern (random lines, regular lines, pixel runs…) and the amount skipped affect the reconstruction.
• For STEM, structural and periodic constraints should support accurate reconstruction. For SPM, predictions should be physically plausible and consistent with the data distribution rather than reproduce one exact solution.


**Scoring:** accuracy on the masked pixels, uncertainty calibration, generalisation to unseen data, and physical plausibility (realistic texture for SPM, preserved lattice for STEM). Starter kit on GitHub: the masking tool, a notebook to load, mask and save images, and an evaluation script that computes the metrics the same way for all teams.

**GitHub:**

**Dataset:**

**Contacts:**
Zahra Ayar Dulabi (zahra.ayar@epfl.ch)
Aditya R (araghav4@vols.utk.edu)
