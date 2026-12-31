# CommunityForensics optional member — licence notice

The optional video member uses CommunityForensics (Park & Owens,
"Community Forensics: Using Thousands of Generators to Train Fake
Image Detectors", CVPR 2025, arXiv:2411.04125).

- Official code: https://github.com/JeongsooP/Community-Forensics (MIT)
- Official weights: https://huggingface.co/OwensLab/commfor-model-384
  (model card licence: MIT)
- ONNX export downloaded by `scripts/download_checkpoints.py`:
  https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT
  (MIT; corrected export — copies downloaded before 22 July 2026 had
  incorrect weights/config and must not be used)

The 87 MB weights are not committed to this repository. The operator
downloads them into `checkpoints/communityforensics/model.onnx`;
the download script prints the SHA-256 for verification. Without
the weights or onnxruntime the member is absent and the core video
score is unchanged.

## MIT License (CommunityForensics)

Copyright (c) 2025 Jeongsoo Park
Copyright (c) 2025-2026 Han Yoon (Hugging Face integration / ONNX exports)

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject
to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note: the CommunityForensics *dataset* is released under CC BY 4.0
for research purposes and its source generators carry their own
licences; those govern the data, not the MIT-licensed weights used
here. This notice is not legal advice.
