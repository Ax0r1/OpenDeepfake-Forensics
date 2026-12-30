# Bundled face sample — attribution and licences

Held-out evaluation sample for `scripts/face_quick.py`. The FRLL
identities in this sample (002, 011, 034, 064, 066, 081, 097, 099,
100, 112, 118, 122) and the Syn-Vis images below were excluded from
all training and model selection for
`checkpoints/face_open_ensemble.json`. Images are resized to
256x256 JPEG for size; `manifest.csv` records the original path and
SHA-256 of each source file. The same 57 JPEGs are also stored
base64-encoded in `sample_images.json` (with per-image SHA-256) so
the sample travels with text-only repository pushes;
`scripts/face_quick.py` decodes and checksum-verifies them at
runtime when the image files are absent. The licences below apply
to the images in both forms.

- Real faces (`frll_real`, 24 images): Face Research Lab London Set,
  DeBruine & Jones (2017), DOI 10.6084/m9.figshare.5047666,
  **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
  Participants consented to use in original or altered forms.
- Morph faces (`morph_*`, 18 images): DiM-FRLL-Morphs
  (https://huggingface.co/datasets/zblasingame/DiM-FRLL-Morphs),
  diffusion morphs of the FRLL identities above, **CC BY-SA 4.0**
  (https://creativecommons.org/licenses/by-sa/4.0/). These sample
  images are shared under CC BY-SA 4.0; that share-alike term
  applies to these images, not to the project code.
- Synthetic faces (`synvis_fake`, 15 images): Syn-Vis-v0 headshots
  (https://huggingface.co/datasets/retowyss/Syn-Vis-v0), individual
  images dedicated to the public domain under **CC0 1.0**.

This is a still-face morph/synthetic sample. It is not a
FaceForensics++/Celeb-DF face-swap video benchmark, and scores on
it must not be presented as one.
