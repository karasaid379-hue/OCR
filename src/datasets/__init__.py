"""Public API for MIRAS OCR Phase P04 data governance, registry, splitting, and augmentation."""

from __future__ import annotations

from src.datasets.augmentation import (
    DEFAULT_AUGMENTATION_DIR,
    AugmentationConfig,
    AugmentationResult,
    TrainingAugmentor,
    apply_contrast_brightness,
    apply_mild_gaussian_blur,
    apply_scan_noise,
    apply_small_rotation,
    apply_subtle_perspective,
)
from src.datasets.exceptions import (
    AugmentationPolicyError,
    DatasetGovernanceError,
    DatasetLeakageError,
    DatasetSchemaValidationError,
    InsufficientSplitClustersError,
    LicenseGovernanceError,
    ProfileValidationError,
    SourceRegistryValidationError,
)
from src.datasets.hashing import (
    compute_page_dhash,
    find_near_duplicate_pairs,
    hamming_distance_64,
)
from src.datasets.line_dataset import (
    DEFAULT_PREPROCESSING_DIR,
    ManifestLineDataset,
    build_manifest_dataloader,
    load_preprocessing_recipe,
)
from src.datasets.profiles import (
    DEFAULT_PROFILES_PATH,
    ProfileRegistry,
    ProfileSpec,
)
from src.datasets.schemas import (
    load_dataset_schema,
    validate_dataset_split_manifest,
    validate_document_record,
    validate_source_record,
)
from src.datasets.source_registry import (
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    AccessControlPolicy,
    EligibilityDecision,
    LicenseStatus,
    PermittedUse,
    SourceRecord,
    SourceRegistry,
)
from src.datasets.splitter import (
    SPLIT_NAMES,
    SplitConfig,
    build_leakage_safe_split_manifest,
    save_split_manifest,
    verify_no_split_leakage,
)
from src.datasets.ar_historical_synthetic_corpus import (
    prepare_ar_historical_synthetic_experiment,
)
from src.datasets.ar_synthetic_corpus import prepare_ar_synthetic_experiment
from src.datasets.historical_audit import (
    HISTORICAL_DOC_META_SCHEMA_VERSION,
    HistoricalDocumentMetadataRecord,
    audit_arabic_script_language_indicators,
    load_and_validate_historical_document_metadata,
    summarize_historical_metadata,
    validate_historical_document_metadata,
)
from src.datasets.ottoman_audit import (
    OTTOMAN_DOC_META_SCHEMA_VERSION,
    OttomanPrintDocumentMetadataRecord,
    audit_ottoman_orthography_and_encoding,
    load_and_validate_ottoman_document_metadata,
    summarize_ottoman_metadata,
    validate_ottoman_document_metadata,
)
from src.datasets.ottoman_synthetic_corpus import (
    prepare_ottoman_synthetic_experiment,
    verify_ottoman_font_coverage,
)
from src.datasets.tr_synthetic_corpus import (
    SyntheticExperimentArtifacts,
    prepare_tr_synthetic_experiment,
)
from src.datasets.validation import (
    DatasetValidationReport,
    ResolvedLineRecord,
    render_dataset_validation_markdown,
    validate_split_manifest_for_training,
)

__all__ = [
    "AccessControlPolicy",
    "AugmentationConfig",
    "AugmentationPolicyError",
    "AugmentationResult",
    "DEFAULT_AUGMENTATION_DIR",
    "DEFAULT_PREPROCESSING_DIR",
    "DEFAULT_PROFILES_PATH",
    "DEFAULT_SOURCE_REGISTRY_PATH",
    "DatasetGovernanceError",
    "DatasetLeakageError",
    "DatasetSchemaValidationError",
    "DatasetValidationReport",
    "EXPECTED_CSV_COLUMNS",
    "EligibilityDecision",
    "HISTORICAL_DOC_META_SCHEMA_VERSION",
    "HistoricalDocumentMetadataRecord",
    "InsufficientSplitClustersError",
    "LicenseGovernanceError",
    "LicenseStatus",
    "ManifestLineDataset",
    "OTTOMAN_DOC_META_SCHEMA_VERSION",
    "OttomanPrintDocumentMetadataRecord",
    "PermittedUse",
    "ProfileRegistry",
    "ProfileSpec",
    "ProfileValidationError",
    "ResolvedLineRecord",
    "SPLIT_NAMES",
    "SourceRecord",
    "SourceRegistry",
    "SourceRegistryValidationError",
    "SplitConfig",
    "SyntheticExperimentArtifacts",
    "TrainingAugmentor",
    "apply_contrast_brightness",
    "apply_mild_gaussian_blur",
    "apply_scan_noise",
    "apply_small_rotation",
    "apply_subtle_perspective",
    "audit_arabic_script_language_indicators",
    "audit_ottoman_orthography_and_encoding",
    "build_leakage_safe_split_manifest",
    "build_manifest_dataloader",
    "compute_page_dhash",
    "find_near_duplicate_pairs",
    "hamming_distance_64",
    "load_and_validate_historical_document_metadata",
    "load_and_validate_ottoman_document_metadata",
    "load_dataset_schema",
    "load_preprocessing_recipe",
    "prepare_ar_historical_synthetic_experiment",
    "prepare_ar_synthetic_experiment",
    "prepare_ottoman_synthetic_experiment",
    "prepare_tr_synthetic_experiment",
    "render_dataset_validation_markdown",
    "save_split_manifest",
    "summarize_historical_metadata",
    "summarize_ottoman_metadata",
    "validate_dataset_split_manifest",
    "validate_document_record",
    "validate_historical_document_metadata",
    "validate_ottoman_document_metadata",
    "validate_source_record",
    "validate_split_manifest_for_training",
    "verify_no_split_leakage",
    "verify_ottoman_font_coverage",
]
