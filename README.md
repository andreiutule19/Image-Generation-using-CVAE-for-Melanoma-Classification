
# IPCV Project — CVAE + Classifier

This repository contains the code and notebooks produced for the IPCV project: a Conditional Variational Autoencoder (CVAE) used to learn generative image representations, and a downstream classifier that evaluates how useful those representations are for a supervised task. The README below combines details from both notebooks and the project presentation (`IPCV.pdf`).

Contents
- `IPCV_CVAE.ipynb` — CVAE model implementation, training loop, sampling and latent-space analysis.
- `IPCV_Classifier.ipynb` — classification experiments using either raw images or CVAE-derived latent features.
- `IPCV.pdf` — project presentation containing motivation, dataset description, experimental protocol, figures and numeric results.

Overview
--------
The project's main objective is to learn compact, informative latent representations of image data with a conditional VAE and to study the usefulness of those latents for classification. The experiments combine generative evaluation (reconstructions, samples, ELBO) with discriminative evaluation (classification accuracy, confusion matrices). The notebooks are executable end-to-end and are organized to let you reproduce individual experiments (train CVAE, extract latents, train classifier) or run quick smoke tests on subsampled data.

Project details (expanded)
--------------------------
1. Problem framing
- Train a CVAE to model p(x | y) (or a conditional variant where y is available) so that the latent z captures variability relevant for generation and downstream tasks.
- Evaluate whether encoding images into z and feeding z to a lightweight classifier can match or improve accuracy compared to training a classifier on raw images.

2. CVAE architecture and training (what to look for in `IPCV_CVAE.ipynb`)
- Encoder: convolutional stack that downsamples images to a feature vector; final layers produce mean and log-variance vectors for the latent distribution q(z|x,y).
- Decoder: convolutional (transpose-conv) stack or upsampling blocks that map sampled z (and conditional y when used) back to image space.
- Latent dimensionality: experiments explore a compact latent size (commonly between 16 and 256) — check the model hyperparameter cell to see the exact value used in the paper's experiments.
- Loss: reconstruction term (MSE for continuous-valued images or BCE for binary-like images) plus KL divergence to the prior N(0,I). The notebook supports weighting the KL term (e.g., beta-VAE style) — hyperparameters are tunable in the top cells.
- Training regime: optimizer (Adam), typical learning-rate choices, batch size and number of epochs are set in the training cell. The notebook logs per-epoch ELBO, reconstruction loss, and KL to aid diagnostics.

3. Classifier experiments (what to look for in `IPCV_Classifier.ipynb`)
- Baseline: a CNN trained directly on images using standard cross-entropy loss and typical augmentations where applied.
- CVAE-latent classifier: encode images with the trained CVAE encoder, optionally freeze encoder weights, and train a small MLP or linear classifier on the latent vectors. This isolates representation usefulness from raw pixel information.
- Comparison protocol: run both variants with the same train/validation/test splits and report accuracy, precision/recall or F1 as applicable. The notebook also includes confusion matrix visualizations and sample predictions.

4. Preprocessing and data pipeline
- Images are loaded, resized/cropped to the network input size, normalized to the range expected by the models (e.g., [0,1] or [-1,1]) and batched with PyTorch/TensorFlow DataLoader equivalents.
- Data augmentation (random flips, crops, color jitter) may be toggled in the preprocessing cell to measure robustness and augmentation effect.

Experiments & evaluation
------------------------
- Generative evaluation: reconstruction examples, sample grids from the prior, and latent traversals (varying a single latent dimension while holding others fixed) to show disentanglement and semantic directionality in z.
- Quantitative generative metrics: tracking ELBO, reconstruction loss and KL term over training; optionally compute reconstruction MSE/BCE on held-out test set.
- Discriminative evaluation: classifier accuracy on test split, confusion matrix, and if included, per-class precision/recall and F1 scores. The notebooks include plotting utilities for these metrics and tables summarizing results.
- Ablations: the notebooks are organized to support ablation experiments such as varying latent dimension, KL weight (beta), and classifier architecture (linear vs MLP vs small CNN) to study which choices affect downstream performance.

Expected outputs and artifacts
-----------------------------
- Saved model checkpoints for encoder/decoder (e.g., `.pt` or `.pth` files) — the CVAE notebook includes a save routine after training.
- Example image grids: input vs reconstruction, random samples and latent traversal grids.
- CSV logs or in-notebook plots charting loss components per epoch and classifier accuracy curves.
- If the pipeline is executed to completion, a set of latent embeddings for the train/validation/test splits (exported as `.npy`) can be generated for faster downstream classifier experiments.

Results (summary, see `IPCV.pdf` for exact numbers and figures)
---------------------------------------------------------------
- The project presentation includes qualitative examples demonstrating realistic reconstructions and smooth latent traversals.
- Training curves in the slides show stable ELBO convergence and balanced reconstruction/KL behavior after tuning.
- Classification experiments reported in the slides compare baseline image-trained networks with classifiers trained on CVAE latents; consult the presentation for the numeric accuracy table and per-experiment settings.

Where to find hyperparameters and exact values
---------------------------------------------
All exact hyperparameters (latent size, learning rate, batch size, number of epochs, optimizer settings, dataset name and splits) are declared in the top cells of each notebook. For final reporting and reproducibility, refer to:
- `IPCV_CVAE.ipynb` — model architecture block and hyperparameter table cells
- `IPCV_Classifier.ipynb` — classifier architecture and experiment configuration cells
- `IPCV.pdf` — experiment summary and final numeric results/figures used in the project presentation
