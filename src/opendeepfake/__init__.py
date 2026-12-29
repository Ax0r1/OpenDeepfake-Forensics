"""OpenDeepfake Forensics: multimodal deepfake evidence platform."""
from .common import VERSION as __version__
from .service import analyze
__all__ = ["analyze", "__version__"]
