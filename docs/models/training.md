# Training & Fine-Tuning
Learned fusion / feature classifiers: training.train_fusion and
train_logistic (config, seed, early stopping, checkpoint JSON, model
card). Deep fine-tuning (Xception/EfficientNet/ViT/AASIST/RawNet2/
wav2vec/SyncNet) requires the [ml] extra, a licensed dataset manifest and
GPU/CPU PyTorch; export TorchScript checkpoints for the adapters.
Never train or select thresholds on the test split.
