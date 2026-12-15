"""MIRAS OCR Phase P05: From-scratch profile-aware CRNN + BiLSTM + CTC recognition architecture."""

from src.model.backbone import (
    HORIZONTAL_DOWNSAMPLE_FACTOR,
    MIN_SUPPORTED_WIDTH,
    CRNNBackboneCNN,
    CRNNResidualBackboneCNN,
    compute_cnn_output_lengths,
)
from src.model.charset import (
    CHARSET_SCHEMA_VERSION,
    CTC_BLANK_INDEX,
    CTC_BLANK_SYMBOL,
    DEFAULT_CHARSETS_DIR,
    CharacterSet,
    UnknownCharPolicy,
)
from src.model.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    LoadedCheckpoint,
    load_model_checkpoint,
    save_model_checkpoint,
)
from src.model.collate import CollatedLineBatch, LineBatchItem, collate_line_batch
from src.model.config import (
    ARCHITECTURE_NAME,
    DEFAULT_MODELS_DIR,
    MODEL_CONFIG_SCHEMA_VERSION,
    SUPPORTED_ARCHITECTURE_NAMES,
    SUPPORTED_CONTRAST_MODES,
    SUPPORTED_DECODER_MODES,
    CRNNModelConfig,
)
from src.model.crnn import CRNNForwardOutput, CRNNRecognizer
from src.model.ctc import (
    CTCLossWrapper,
    count_adjacent_repeats,
    required_ctc_time_steps,
    validate_ctc_lengths,
)
from src.model.decoding import (
    DecodedLine,
    GreedyCTCDecoder,
    PrefixBeamSearchCTCDecoder,
    collapse_ctc_sequence,
)
from src.model.exceptions import (
    CharsetValidationError,
    CheckpointCompatibilityError,
    CTCLengthError,
    LinePreprocessingError,
    ModelConfigError,
    ModelError,
    ProfileMismatchError,
    ProfileNotTrainableError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)
from src.model.preprocessing import (
    NormalizedLineSample,
    normalize_line_contrast_and_polarity,
    normalize_line_image,
)
from src.model.sequence import BiLSTMEncoder, CTCLinearHead, apply_reading_direction
from src.model.train_step import (
    StepExecutionConfig,
    StepExecutionResult,
    execute_recognition_train_step,
)

__all__ = [
    "ARCHITECTURE_NAME",
    "BiLSTMEncoder",
    "CHARSET_SCHEMA_VERSION",
    "CHECKPOINT_FORMAT_VERSION",
    "CRNNBackboneCNN",
    "CRNNResidualBackboneCNN",
    "CRNNForwardOutput",
    "CRNNModelConfig",
    "CRNNRecognizer",
    "CTCLinearHead",
    "CTCLengthError",
    "CTCLossWrapper",
    "CTC_BLANK_INDEX",
    "CTC_BLANK_SYMBOL",
    "CharacterSet",
    "CharsetValidationError",
    "CheckpointCompatibilityError",
    "CollatedLineBatch",
    "DEFAULT_CHARSETS_DIR",
    "DEFAULT_MODELS_DIR",
    "DecodedLine",
    "GreedyCTCDecoder",
    "PrefixBeamSearchCTCDecoder",
    "HORIZONTAL_DOWNSAMPLE_FACTOR",
    "LineBatchItem",
    "LinePreprocessingError",
    "LoadedCheckpoint",
    "MIN_SUPPORTED_WIDTH",
    "MODEL_CONFIG_SCHEMA_VERSION",
    "ModelConfigError",
    "ModelError",
    "NormalizedLineSample",
    "ProfileMismatchError",
    "ProfileNotTrainableError",
    "SpecialTokenInTargetError",
    "SUPPORTED_ARCHITECTURE_NAMES",
    "SUPPORTED_CONTRAST_MODES",
    "SUPPORTED_DECODER_MODES",
    "StepExecutionConfig",
    "StepExecutionResult",
    "UnknownCharPolicy",
    "UnknownCharacterError",
    "apply_reading_direction",
    "collapse_ctc_sequence",
    "collate_line_batch",
    "compute_cnn_output_lengths",
    "count_adjacent_repeats",
    "execute_recognition_train_step",
    "load_model_checkpoint",
    "normalize_line_contrast_and_polarity",
    "normalize_line_image",
    "required_ctc_time_steps",
    "save_model_checkpoint",
    "validate_ctc_lengths",
]
