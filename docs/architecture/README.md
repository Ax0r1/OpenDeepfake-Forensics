# Architecture
Layers: ingestion/validation (security.py) -> preprocessing -> detectors
(image/video/audio/audio_visual) + provenance -> fusion (weighted +
learned, missing-modality safe, contradiction -> INCONCLUSIVE) ->
explainability (heatmaps, timelines, waveform/spectrogram) -> reporting
(JSON schema 1.0 + PDF). One service layer for CLI/API/dashboard.
Trust boundaries: uploaded media is untrusted; ffmpeg runs with fixed
arguments and timeouts; API key optional for hosted mode; local-first.
Standards alignment (documented, not certified): NIST AI RMF functions,
ISO/IEC 42001 lifecycle, NIST SSDF, C2PA provenance, OWASP ASVS basics,
WCAG-minded dashboard. No certification is claimed.
