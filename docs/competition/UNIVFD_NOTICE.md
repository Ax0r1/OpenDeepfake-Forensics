# UnivFD attribution

Optional ensemble member: linear head from UniversalFakeDetect
(WisconsinAIVision/UniversalFakeDetect, CVPR 2023), MIT License,
applied to OpenAI CLIP ViT-L/14 embeddings (MIT License).
Head file fc_weights.pth sha256
477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847;
its 768 coefficients and bias ship in
checkpoints/video_ensemble.json. Blend alpha 0.15 was selected on
FaceForensics++ val pairs only. Without the optional CLIP model,
core scoring is unchanged.
