"""Local deterministic SQLite + FTS5 index storage for MIRAS OCR Phase P12."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import SourceRegistry
from src.search.exceptions import SearchQueryError, SearchSchemaError
from src.search.governance import enforce_indexing_eligibility, redact_document_bundle
from src.search.models import (
    BundleDocumentInfo,
    BundleLineRecord,
    BundlePageRecord,
    DocumentOCRBundle,
    RecognitionProvenanceMetadata,
    SourceProvenanceSnapshot,
    utc_now_iso,
)
from src.search.normalization import (
    SEARCH_NORMALIZATION_ENGINE_VERSION,
    build_multitier_text_forms,
)

INDEX_SCHEMA_VERSION: str = "p12_sqlite_fts5_index_v1"

_SCHEMA_SQL: str = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = DELETE;

CREATE TABLE IF NOT EXISTS index_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_sources (
    source_id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    title_or_work TEXT NOT NULL,
    author TEXT NOT NULL,
    publisher_or_archive TEXT NOT NULL,
    date_or_period TEXT NOT NULL,
    license_status TEXT NOT NULL,
    license_name_or_terms TEXT NOT NULL,
    access_control_policy TEXT NOT NULL,
    contains_personal_or_private_data INTEGER NOT NULL,
    attribution_requirements TEXT NOT NULL,
    indexed_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_documents (
    document_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES indexed_sources(source_id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL,
    language_code TEXT NOT NULL,
    script_code TEXT NOT NULL,
    reading_direction TEXT NOT NULL,
    recognition_task TEXT NOT NULL,
    text_modality TEXT NOT NULL,
    writing_style TEXT,
    style_verified INTEGER NOT NULL,
    writer_id TEXT,
    title TEXT,
    author TEXT,
    date_or_period TEXT,
    archive_or_publisher TEXT,
    catalog_id TEXT,
    work_type TEXT,
    volume_or_issue TEXT,
    edition TEXT,
    model_version TEXT,
    charset_version TEXT,
    transcription_policy_id TEXT NOT NULL,
    normalization_policy_id TEXT NOT NULL,
    search_policy_id TEXT NOT NULL,
    preprocessing_recipe TEXT,
    layout_config_name TEXT,
    banners_json TEXT NOT NULL,
    indexed_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_pages (
    page_uid TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES indexed_documents(document_id) ON DELETE CASCADE,
    page_id TEXT NOT NULL,
    page_index INTEGER NOT NULL,
    source_mode TEXT NOT NULL,
    page_image_path TEXT,
    page_image_sha256 TEXT,
    width INTEGER,
    height INTEGER,
    warnings_json TEXT NOT NULL,
    UNIQUE(document_id, page_id)
);

CREATE TABLE IF NOT EXISTS indexed_lines (
    line_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    line_uid TEXT UNIQUE NOT NULL,
    document_id TEXT NOT NULL REFERENCES indexed_documents(document_id) ON DELETE CASCADE,
    page_uid TEXT NOT NULL REFERENCES indexed_pages(page_uid) ON DELETE CASCADE,
    source_id TEXT NOT NULL,
    page_id TEXT NOT NULL,
    page_index INTEGER NOT NULL,
    line_id TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    language_code TEXT NOT NULL,
    script_code TEXT NOT NULL,
    reading_direction TEXT NOT NULL,
    text_modality TEXT NOT NULL,
    writing_style TEXT,
    stream TEXT NOT NULL,
    region_id TEXT,
    region_class TEXT,
    anchor_line_id TEXT,
    reading_order INTEGER NOT NULL,
    bbox_x_min INTEGER,
    bbox_y_min INTEGER,
    bbox_x_max INTEGER,
    bbox_y_max INTEGER,
    bbox_frame TEXT,
    polygon_json TEXT,
    crop_rel_path TEXT,
    confidence REAL,
    review_status TEXT NOT NULL,
    has_uncertainty INTEGER NOT NULL,
    special_tokens_json TEXT NOT NULL,
    access_control_policy TEXT NOT NULL,
    license_status TEXT NOT NULL,
    contains_personal_or_private_data INTEGER NOT NULL,
    initial_ocr_text_raw TEXT,
    text_raw TEXT NOT NULL,
    text_normalized TEXT NOT NULL,
    text_search_strict TEXT NOT NULL,
    text_search_broad TEXT NOT NULL,
    UNIQUE(document_id, page_id, line_id)
);

CREATE TABLE IF NOT EXISTS line_correction_history (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    line_uid TEXT NOT NULL,
    previous_text_raw TEXT NOT NULL,
    new_text_raw TEXT NOT NULL,
    previous_review_status TEXT NOT NULL,
    new_review_status TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    note TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lines_profile ON indexed_lines(profile_id);
CREATE INDEX IF NOT EXISTS idx_lines_lang_script ON indexed_lines(language_code, script_code, text_modality);
CREATE INDEX IF NOT EXISTS idx_lines_doc_page ON indexed_lines(document_id, page_id, stream, reading_order);
CREATE INDEX IF NOT EXISTS idx_lines_source ON indexed_lines(source_id);
CREATE INDEX IF NOT EXISTS idx_lines_confidence ON indexed_lines(confidence);
CREATE INDEX IF NOT EXISTS idx_corrections_uid ON line_correction_history(line_uid, revision_id);

CREATE VIRTUAL TABLE IF NOT EXISTS lines_fts_trigram USING fts5(
    text_raw,
    text_normalized,
    text_search_strict,
    text_search_broad,
    content='indexed_lines',
    content_rowid='line_pk',
    tokenize='trigram case_sensitive 1'
);

CREATE VIRTUAL TABLE IF NOT EXISTS lines_fts_tokens USING fts5(
    text_search_strict,
    text_search_broad,
    content='indexed_lines',
    content_rowid='line_pk',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS trg_indexed_lines_ai AFTER INSERT ON indexed_lines BEGIN
    INSERT INTO lines_fts_trigram(rowid, text_raw, text_normalized, text_search_strict, text_search_broad)
    VALUES (new.line_pk, new.text_raw, new.text_normalized, new.text_search_strict, new.text_search_broad);

    INSERT INTO lines_fts_tokens(rowid, text_search_strict, text_search_broad)
    VALUES (new.line_pk, new.text_search_strict, new.text_search_broad);
END;

CREATE TRIGGER IF NOT EXISTS trg_indexed_lines_ad AFTER DELETE ON indexed_lines BEGIN
    INSERT INTO lines_fts_trigram(lines_fts_trigram, rowid, text_raw, text_normalized, text_search_strict, text_search_broad)
    VALUES ('delete', old.line_pk, old.text_raw, old.text_normalized, old.text_search_strict, old.text_search_broad);

    INSERT INTO lines_fts_tokens(lines_fts_tokens, rowid, text_search_strict, text_search_broad)
    VALUES ('delete', old.line_pk, old.text_search_strict, old.text_search_broad);
END;

CREATE TRIGGER IF NOT EXISTS trg_indexed_lines_au
AFTER UPDATE OF text_raw, text_normalized, text_search_strict, text_search_broad ON indexed_lines BEGIN
    INSERT INTO lines_fts_trigram(lines_fts_trigram, rowid, text_raw, text_normalized, text_search_strict, text_search_broad)
    VALUES ('delete', old.line_pk, old.text_raw, old.text_normalized, old.text_search_strict, old.text_search_broad);
    INSERT INTO lines_fts_trigram(rowid, text_raw, text_normalized, text_search_strict, text_search_broad)
    VALUES (new.line_pk, new.text_raw, new.text_normalized, new.text_search_strict, new.text_search_broad);

    INSERT INTO lines_fts_tokens(lines_fts_tokens, rowid, text_search_strict, text_search_broad)
    VALUES ('delete', old.line_pk, old.text_search_strict, old.text_search_broad);
    INSERT INTO lines_fts_tokens(rowid, text_search_strict, text_search_broad)
    VALUES (new.line_pk, new.text_search_strict, new.text_search_broad);
END;
"""


def make_page_uid(document_id: str, page_id: str) -> str:
    """Build deterministic unique page key."""
    return f"{document_id}::{page_id}"


def make_line_uid(document_id: str, page_id: str, line_id: str) -> str:
    """Build deterministic unique line key."""
    return f"{document_id}::{page_id}::{line_id}"


class SearchIndexDB:
    """Deterministic local SQLite + FTS5 index for MIRAS OCR/HTR outputs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO index_metadata(key, value) VALUES (?, ?)",
                ("index_schema_version", INDEX_SCHEMA_VERSION),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO index_metadata(key, value) VALUES (?, ?)",
                ("normalization_engine_version", SEARCH_NORMALIZATION_ENGINE_VERSION),
            )

    @property
    def connection(self) -> sqlite3.Connection:
        """Expose underlying SQLite connection for read/query modules."""
        return self._conn

    def close(self) -> None:
        """Close the SQLite connection deterministically (critical on Windows)."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()

    def __enter__(self) -> SearchIndexDB:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def index_document_bundle(
        self,
        bundle: DocumentOCRBundle,
        *,
        source_registry: SourceRegistry,
        profile_registry: ProfileRegistry | None = None,
        local_inspection_mode: bool = False,
    ) -> dict[str, Any]:
        """Validate governance and deterministically upsert a ``DocumentOCRBundle``."""
        if bundle.redacted_for_privacy:
            raise SearchSchemaError(
                "Cannot index an already-redacted DocumentOCRBundle. Index from unredacted local records."
            )

        prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
        doc = bundle.document
        prov = bundle.provenance
        rec_meta = bundle.recognition_metadata

        gov_warnings = enforce_indexing_eligibility(
            prov.source_id,
            doc.profile_id,
            source_registry=source_registry,
            profile_registry=prof_reg,
            local_inspection_mode=local_inspection_mode,
        )
        all_banners = tuple(dict.fromkeys([*bundle.banners, *gov_warnings]))
        now_iso = utc_now_iso()

        lines_indexed = 0
        pages_indexed = 0

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO indexed_sources (
                    source_id, profile_id, title_or_work, author, publisher_or_archive,
                    date_or_period, license_status, license_name_or_terms,
                    access_control_policy, contains_personal_or_private_data,
                    attribution_requirements, indexed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    profile_id = excluded.profile_id,
                    title_or_work = excluded.title_or_work,
                    author = excluded.author,
                    publisher_or_archive = excluded.publisher_or_archive,
                    date_or_period = excluded.date_or_period,
                    license_status = excluded.license_status,
                    license_name_or_terms = excluded.license_name_or_terms,
                    access_control_policy = excluded.access_control_policy,
                    contains_personal_or_private_data = excluded.contains_personal_or_private_data,
                    attribution_requirements = excluded.attribution_requirements,
                    indexed_at_utc = excluded.indexed_at_utc
                """,
                (
                    prov.source_id,
                    doc.profile_id,
                    prov.title_or_work,
                    prov.author,
                    prov.publisher_or_archive,
                    prov.date_or_period,
                    prov.license_status,
                    prov.license_name_or_terms,
                    prov.access_control_policy,
                    1 if prov.contains_personal_or_private_data else 0,
                    prov.attribution_requirements,
                    now_iso,
                ),
            )

            self._conn.execute(
                """
                INSERT INTO indexed_documents (
                    document_id, source_id, profile_id, language_code, script_code,
                    reading_direction, recognition_task, text_modality, writing_style,
                    style_verified, writer_id, title, author, date_or_period,
                    archive_or_publisher, catalog_id, work_type, volume_or_issue, edition,
                    model_version, charset_version, transcription_policy_id,
                    normalization_policy_id, search_policy_id, preprocessing_recipe,
                    layout_config_name, banners_json, indexed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source_id = excluded.source_id,
                    profile_id = excluded.profile_id,
                    language_code = excluded.language_code,
                    script_code = excluded.script_code,
                    reading_direction = excluded.reading_direction,
                    recognition_task = excluded.recognition_task,
                    text_modality = excluded.text_modality,
                    writing_style = excluded.writing_style,
                    style_verified = excluded.style_verified,
                    writer_id = excluded.writer_id,
                    title = excluded.title,
                    author = excluded.author,
                    date_or_period = excluded.date_or_period,
                    archive_or_publisher = excluded.archive_or_publisher,
                    catalog_id = excluded.catalog_id,
                    work_type = excluded.work_type,
                    volume_or_issue = excluded.volume_or_issue,
                    edition = excluded.edition,
                    model_version = excluded.model_version,
                    charset_version = excluded.charset_version,
                    transcription_policy_id = excluded.transcription_policy_id,
                    normalization_policy_id = excluded.normalization_policy_id,
                    search_policy_id = excluded.search_policy_id,
                    preprocessing_recipe = excluded.preprocessing_recipe,
                    layout_config_name = excluded.layout_config_name,
                    banners_json = excluded.banners_json,
                    indexed_at_utc = excluded.indexed_at_utc
                """,
                (
                    doc.document_id,
                    prov.source_id,
                    doc.profile_id,
                    doc.language_code,
                    doc.script_code,
                    doc.reading_direction,
                    doc.recognition_task,
                    doc.text_modality,
                    doc.writing_style,
                    1 if doc.style_verified else 0,
                    doc.writer_id,
                    doc.title,
                    doc.author,
                    doc.date_or_period,
                    doc.archive_or_publisher,
                    doc.catalog_id,
                    doc.work_type,
                    doc.volume_or_issue,
                    doc.edition,
                    rec_meta.model_version,
                    rec_meta.charset_version,
                    rec_meta.transcription_policy_id,
                    rec_meta.normalization_policy_id,
                    rec_meta.search_policy_id,
                    rec_meta.preprocessing_recipe,
                    rec_meta.layout_config_name,
                    json.dumps(list(all_banners), ensure_ascii=False),
                    now_iso,
                ),
            )

            for page in bundle.pages:
                p_uid = make_page_uid(doc.document_id, page.page_id)
                self._conn.execute(
                    """
                    INSERT INTO indexed_pages (
                        page_uid, document_id, page_id, page_index, source_mode,
                        page_image_path, page_image_sha256, width, height, warnings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(page_uid) DO UPDATE SET
                        page_index = excluded.page_index,
                        source_mode = excluded.source_mode,
                        page_image_path = excluded.page_image_path,
                        page_image_sha256 = excluded.page_image_sha256,
                        width = excluded.width,
                        height = excluded.height,
                        warnings_json = excluded.warnings_json
                    """,
                    (
                        p_uid,
                        doc.document_id,
                        page.page_id,
                        page.page_index,
                        page.source_mode,
                        page.page_image_path,
                        page.page_image_sha256,
                        page.width,
                        page.height,
                        json.dumps(list(page.warnings), ensure_ascii=False),
                    ),
                )
                pages_indexed += 1

                # Replace lines for this page deterministically (triggers clean FTS5 sync).
                self._conn.execute(
                    "DELETE FROM indexed_lines WHERE page_uid = ?",
                    (p_uid,),
                )
                for ln in page.lines:
                    l_uid = make_line_uid(doc.document_id, page.page_id, ln.line_id)
                    forms = build_multitier_text_forms(
                        ln.text_raw,
                        doc.profile_id,
                        normalization_policy_id=rec_meta.normalization_policy_id,
                        registry=prof_reg,
                    )
                    initial_raw = (
                        ln.initial_ocr_text_raw
                        if ln.initial_ocr_text_raw is not None
                        else ln.text_raw
                    )
                    bbox = ln.bbox
                    self._conn.execute(
                        """
                        INSERT INTO indexed_lines (
                            line_uid, document_id, page_uid, source_id, page_id, page_index,
                            line_id, profile_id, language_code, script_code, reading_direction,
                            text_modality, writing_style, stream, region_id, region_class,
                            anchor_line_id, reading_order, bbox_x_min, bbox_y_min, bbox_x_max,
                            bbox_y_max, bbox_frame, polygon_json, crop_rel_path, confidence,
                            review_status, has_uncertainty, special_tokens_json,
                            access_control_policy, license_status, contains_personal_or_private_data,
                            initial_ocr_text_raw, text_raw, text_normalized,
                            text_search_strict, text_search_broad
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            l_uid,
                            doc.document_id,
                            p_uid,
                            prov.source_id,
                            page.page_id,
                            page.page_index,
                            ln.line_id,
                            doc.profile_id,
                            doc.language_code,
                            doc.script_code,
                            doc.reading_direction,
                            doc.text_modality,
                            doc.writing_style,
                            ln.stream,
                            ln.region_id,
                            ln.region_class,
                            ln.anchor_line_id,
                            ln.reading_order,
                            bbox["x_min"] if bbox else None,
                            bbox["y_min"] if bbox else None,
                            bbox["x_max"] if bbox else None,
                            bbox["y_max"] if bbox else None,
                            bbox.get("coordinate_frame", "original_page") if bbox else None,
                            json.dumps(ln.polygon, ensure_ascii=False) if ln.polygon else None,
                            ln.crop_rel_path,
                            ln.confidence,
                            ln.review_status,
                            1 if ln.has_uncertainty else 0,
                            json.dumps(list(ln.special_tokens_used), ensure_ascii=False),
                            prov.access_control_policy,
                            prov.license_status,
                            1 if prov.contains_personal_or_private_data else 0,
                            initial_raw,
                            forms.text_raw,
                            forms.text_normalized,
                            forms.text_search_strict,
                            forms.text_search_broad,
                        ),
                    )
                    lines_indexed += 1

        return {
            "document_id": doc.document_id,
            "source_id": prov.source_id,
            "profile_id": doc.profile_id,
            "pages_indexed": pages_indexed,
            "lines_indexed": lines_indexed,
            "warnings": list(all_banners),
        }

    def update_line_transcription(
        self,
        line_uid: str,
        new_text_raw: str,
        *,
        review_status: str = "corrected",
        actor_id: str = "reviewer",
        note: str = "",
        profile_registry: ProfileRegistry | None = None,
    ) -> dict[str, Any]:
        """Update ``text_raw`` and derived tiers while preserving ``initial_ocr_text_raw`` and source scans."""
        if not isinstance(new_text_raw, str):
            raise SearchQueryError("new_text_raw must be a string.")
        if not review_status or not review_status.strip():
            raise SearchQueryError("review_status must be a non-empty string.")

        row = self._conn.execute(
            """
            SELECT l.*, d.normalization_policy_id
            FROM indexed_lines l
            JOIN indexed_documents d ON d.document_id = l.document_id
            WHERE l.line_uid = ?
            """,
            (line_uid,),
        ).fetchone()
        if row is None:
            raise SearchQueryError(f"Line not found in index: {line_uid!r}.")

        forms = build_multitier_text_forms(
            new_text_raw,
            str(row["profile_id"]),
            normalization_policy_id=str(row["normalization_policy_id"]),
            registry=profile_registry,
        )
        has_unc = "[[" in new_text_raw
        now_iso = utc_now_iso()

        with self._conn:
            # Never overwrite initial_ocr_text_raw; keep original machine output traceable.
            self._conn.execute(
                """
                UPDATE indexed_lines
                SET text_raw = ?,
                    text_normalized = ?,
                    text_search_strict = ?,
                    text_search_broad = ?,
                    review_status = ?,
                    has_uncertainty = ?
                WHERE line_uid = ?
                """,
                (
                    forms.text_raw,
                    forms.text_normalized,
                    forms.text_search_strict,
                    forms.text_search_broad,
                    review_status.strip(),
                    1 if has_unc else 0,
                    line_uid,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO line_correction_history (
                    line_uid, previous_text_raw, new_text_raw,
                    previous_review_status, new_review_status,
                    actor_id, note, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    line_uid,
                    str(row["text_raw"]),
                    forms.text_raw,
                    str(row["review_status"]),
                    review_status.strip(),
                    actor_id,
                    note,
                    now_iso,
                ),
            )

        return {
            "line_uid": line_uid,
            "initial_ocr_text_raw": row["initial_ocr_text_raw"],
            "previous_text_raw": str(row["text_raw"]),
            "new_text_raw": forms.text_raw,
            "text_normalized": forms.text_normalized,
            "text_search_strict": forms.text_search_strict,
            "text_search_broad": forms.text_search_broad,
            "review_status": review_status.strip(),
            "updated_at_utc": now_iso,
        }

    def get_line_correction_history(self, line_uid: str) -> list[dict[str, Any]]:
        """Return immutable chronological correction audit events for ``line_uid``."""
        rows = self._conn.execute(
            """
            SELECT revision_id, line_uid, previous_text_raw, new_text_raw,
                   previous_review_status, new_review_status, actor_id, note, updated_at_utc
            FROM line_correction_history
            WHERE line_uid = ?
            ORDER BY revision_id ASC
            """,
            (line_uid,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_line(self, line_uid: str) -> bool:
        """Remove a single line from ``indexed_lines`` (and synced FTS5 tables) without touching source files."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM indexed_lines WHERE line_uid = ?", (line_uid,))
            return cur.rowcount > 0

    def delete_document(self, document_id: str) -> bool:
        """Remove a document and all its pages/lines from the index without touching source files."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM indexed_documents WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0

    def list_document_ids(self) -> list[str]:
        """Return sorted list of indexed ``document_id`` values."""
        rows = self._conn.execute(
            "SELECT document_id FROM indexed_documents ORDER BY document_id ASC"
        ).fetchall()
        return [str(r["document_id"]) for r in rows]

    def export_document_bundle(
        self,
        document_id: str,
        *,
        redact_non_public: bool = True,
        exported_at_utc: str | None = None,
    ) -> DocumentOCRBundle:
        """Reconstruct a complete ``DocumentOCRBundle`` from the SQLite index."""
        doc_row = self._conn.execute(
            """
            SELECT d.*, s.title_or_work AS src_title_or_work, s.author AS src_author,
                   s.publisher_or_archive AS src_publisher_or_archive,
                   s.date_or_period AS src_date_or_period,
                   s.license_status, s.license_name_or_terms, s.access_control_policy,
                   s.contains_personal_or_private_data, s.attribution_requirements
            FROM indexed_documents d
            JOIN indexed_sources s ON s.source_id = d.source_id
            WHERE d.document_id = ?
            """,
            (document_id,),
        ).fetchone()
        if doc_row is None:
            raise SearchQueryError(f"Document not found in index: {document_id!r}.")

        page_rows = self._conn.execute(
            """
            SELECT * FROM indexed_pages
            WHERE document_id = ?
            ORDER BY page_index ASC, page_id ASC
            """,
            (document_id,),
        ).fetchall()

        pages_out: list[BundlePageRecord] = []
        for p_row in page_rows:
            line_rows = self._conn.execute(
                """
                SELECT * FROM indexed_lines
                WHERE page_uid = ?
                ORDER BY
                    CASE stream
                        WHEN 'primary' THEN 0
                        WHEN 'footnote' THEN 1
                        WHEN 'marginalia' THEN 2
                        ELSE 3
                    END,
                    reading_order ASC,
                    line_id ASC
                """,
                (p_row["page_uid"],),
            ).fetchall()

            lines_out: list[BundleLineRecord] = []
            for l_row in line_rows:
                bbox = (
                    {
                        "x_min": int(l_row["bbox_x_min"]),
                        "y_min": int(l_row["bbox_y_min"]),
                        "x_max": int(l_row["bbox_x_max"]),
                        "y_max": int(l_row["bbox_y_max"]),
                        "coordinate_frame": str(l_row["bbox_frame"] or "original_page"),
                    }
                    if l_row["bbox_x_min"] is not None
                    else None
                )
                polygon = json.loads(l_row["polygon_json"]) if l_row["polygon_json"] else None
                lines_out.append(
                    BundleLineRecord(
                        line_id=str(l_row["line_id"]),
                        reading_order=int(l_row["reading_order"]),
                        stream=str(l_row["stream"]),
                        region_id=l_row["region_id"],
                        region_class=l_row["region_class"],
                        anchor_line_id=l_row["anchor_line_id"],
                        bbox=bbox,
                        polygon=polygon,
                        crop_rel_path=l_row["crop_rel_path"],
                        confidence=float(l_row["confidence"]) if l_row["confidence"] is not None else None,
                        review_status=str(l_row["review_status"]),
                        has_uncertainty=bool(l_row["has_uncertainty"]),
                        special_tokens_used=tuple(json.loads(l_row["special_tokens_json"])),
                        initial_ocr_text_raw=l_row["initial_ocr_text_raw"],
                        text_raw=str(l_row["text_raw"]),
                        text_normalized=str(l_row["text_normalized"]),
                        text_search_strict=str(l_row["text_search_strict"]),
                        text_search_broad=str(l_row["text_search_broad"]),
                    )
                )

            pages_out.append(
                BundlePageRecord(
                    page_id=str(p_row["page_id"]),
                    page_index=int(p_row["page_index"]),
                    source_mode=str(p_row["source_mode"]),
                    page_image_path=p_row["page_image_path"],
                    page_image_sha256=p_row["page_image_sha256"],
                    width=int(p_row["width"]) if p_row["width"] is not None else None,
                    height=int(p_row["height"]) if p_row["height"] is not None else None,
                    warnings=tuple(json.loads(p_row["warnings_json"])),
                    lines=tuple(lines_out),
                )
            )

        bundle = DocumentOCRBundle(
            exported_at_utc=exported_at_utc or utc_now_iso(),
            redacted_for_privacy=False,
            banners=tuple(json.loads(doc_row["banners_json"])),
            document=BundleDocumentInfo(
                document_id=str(doc_row["document_id"]),
                profile_id=str(doc_row["profile_id"]),
                language_code=str(doc_row["language_code"]),
                script_code=str(doc_row["script_code"]),
                reading_direction=str(doc_row["reading_direction"]),
                recognition_task=str(doc_row["recognition_task"]),
                text_modality=str(doc_row["text_modality"]),
                writing_style=doc_row["writing_style"],
                style_verified=bool(doc_row["style_verified"]),
                writer_id=doc_row["writer_id"],
                title=doc_row["title"],
                author=doc_row["author"],
                date_or_period=doc_row["date_or_period"],
                archive_or_publisher=doc_row["archive_or_publisher"],
                catalog_id=doc_row["catalog_id"],
                work_type=doc_row["work_type"],
                volume_or_issue=doc_row["volume_or_issue"],
                edition=doc_row["edition"],
            ),
            provenance=SourceProvenanceSnapshot(
                source_id=str(doc_row["source_id"]),
                title_or_work=str(doc_row["src_title_or_work"]),
                author=str(doc_row["src_author"]),
                publisher_or_archive=str(doc_row["src_publisher_or_archive"]),
                date_or_period=str(doc_row["src_date_or_period"]),
                license_status=str(doc_row["license_status"]),
                license_name_or_terms=str(doc_row["license_name_or_terms"]),
                access_control_policy=str(doc_row["access_control_policy"]),
                contains_personal_or_private_data=bool(doc_row["contains_personal_or_private_data"]),
                attribution_requirements=str(doc_row["attribution_requirements"]),
            ),
            recognition_metadata=RecognitionProvenanceMetadata(
                model_version=doc_row["model_version"],
                charset_version=doc_row["charset_version"],
                transcription_policy_id=str(doc_row["transcription_policy_id"]),
                normalization_policy_id=str(doc_row["normalization_policy_id"]),
                search_policy_id=str(doc_row["search_policy_id"]),
                preprocessing_recipe=doc_row["preprocessing_recipe"],
                layout_config_name=doc_row["layout_config_name"],
            ),
            pages=tuple(pages_out),
        )
        return redact_document_bundle(bundle) if redact_non_public else bundle

    def get_summary(self) -> dict[str, Any]:
        """Return deterministic counts by profile, stream, and privacy policy."""
        doc_cnt = int(self._conn.execute("SELECT COUNT(*) FROM indexed_documents").fetchone()[0])
        page_cnt = int(self._conn.execute("SELECT COUNT(*) FROM indexed_pages").fetchone()[0])
        line_cnt = int(self._conn.execute("SELECT COUNT(*) FROM indexed_lines").fetchone()[0])
        corr_cnt = int(self._conn.execute("SELECT COUNT(*) FROM line_correction_history").fetchone()[0])

        by_profile = {
            str(r["profile_id"]): int(r["cnt"])
            for r in self._conn.execute(
                "SELECT profile_id, COUNT(*) AS cnt FROM indexed_lines GROUP BY profile_id ORDER BY profile_id"
            ).fetchall()
        }
        by_stream = {
            str(r["stream"]): int(r["cnt"])
            for r in self._conn.execute(
                "SELECT stream, COUNT(*) AS cnt FROM indexed_lines GROUP BY stream ORDER BY stream"
            ).fetchall()
        }
        by_acl = {
            str(r["access_control_policy"]): int(r["cnt"])
            for r in self._conn.execute(
                "SELECT access_control_policy, COUNT(*) AS cnt FROM indexed_lines GROUP BY access_control_policy ORDER BY access_control_policy"
            ).fetchall()
        }
        return {
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "normalization_engine_version": SEARCH_NORMALIZATION_ENGINE_VERSION,
            "document_count": doc_cnt,
            "page_count": page_cnt,
            "line_count": line_cnt,
            "correction_revision_count": corr_cnt,
            "lines_by_profile": by_profile,
            "lines_by_stream": by_stream,
            "lines_by_access_control_policy": by_acl,
        }
