"""Foundation core public API for vAGI."""

from .config import FoundationConfig
from .interfaces import (
    FoundationEvalBatch,
    FoundationPostTrainBatch,
    FoundationPretrainBatch,
    FoundationState,
)
from .model import FoundationModel
from .multimodal import FoundationMultimodalAdapter, MultimodalConfig
from .checkpoint import (
    FoundationCheckpointMeta,
    load_foundation_checkpoint,
    save_foundation_checkpoint,
)

__all__ = [
    "FoundationConfig",
    "FoundationState",
    "FoundationPretrainBatch",
    "FoundationPostTrainBatch",
    "FoundationEvalBatch",
    "FoundationModel",
    "MultimodalConfig",
    "FoundationMultimodalAdapter",
    "FoundationCheckpointMeta",
    "save_foundation_checkpoint",
    "load_foundation_checkpoint",
]
