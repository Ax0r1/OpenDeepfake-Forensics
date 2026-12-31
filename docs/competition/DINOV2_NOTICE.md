# DINOv2-Large optional member — licence notice

The optional video member uses DINOv2-Large
(facebook/dinov2-large; Oquab et al., "DINOv2: Learning Robust
Visual Features without Supervision"), released under the
Apache License 2.0. The ONNX int8 export used for measurement is
onnx-community/dinov2-large `onnx/model_int8.onnx`
(311,580,425 bytes, sha256
148c5b2d1b4c4313641561be3e32697a501b4ff760784076ca78344488b534eb),
a quantized conversion of the same Apache-2.0 weights.

The weights are not bundled in this repository. The operator
downloads them into `checkpoints/dinov2/model_int8.onnx` and
installs onnxruntime; without them the member is absent and the
core video score is unchanged.

The ridge linear head in `checkpoints/dinov2_fusion.json` was
trained by this project on a bounded FaceForensics++ c23 subset
(official train pairs only); no dataset material is redistributed.

Apache License 2.0 summary: use, reproduction and distribution
are permitted provided the licence and attribution notices are
retained and changes are stated. Full text:
https://www.apache.org/licenses/LICENSE-2.0

Measured 2026-12-31 (FaceForensics++ c23, 2 face crops/video):
member alone AUC 0.713 and fused with the core video head
AUC 0.773 on the untouched 200-video benchmark (core alone
0.655). This is not Celeb-DF proof.
