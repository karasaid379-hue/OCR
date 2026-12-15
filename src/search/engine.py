"""Multi-script search engine over the local SQLite + FTS5 index (Phase P12)."""

from __future__ import annotations

from collections import defaultdict
import json
from typing import Any

from src.datasets.profiles import ProfileRegistry
from src.search.exceptions import SearchQueryError
from src.search.governance import redact_search_response
from src.search.index_db import SearchIndexDB
from src.search.models import STREAM_SORT_RANK, SearchFilters, SearchHit, SearchResponse
from src.search.normalization import (
    VALID_MATCH_MODES,
    VALID_SEARCH_TIERS,
    MatchMode,
    SearchTier,
    find_tier_matches_with_raw_spans,
    format_highlighted_text,
    normalize_query_for_profile,
)

_TIER_TO_COLUMN: dict[str, str] = {
    "raw": "text_raw",
    "normalized": "text_normalized",
    "strict": "text_search_strict",
    "broad": "text_search_broad",
}


def _escape_fts5_phrase(text: str) -> str:
    """Wrap arbitrary UTF-8 text safely in double-quoted FTS5 phrase syntax."""
    return '"' + text.replace('"', '""') + '"'


def _build_filter_sql(filters: SearchFilters) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    def add_in(col: str, values: tuple[str, ...]) -> None:
        if values:
            placeholders = ", ".join("?" for _ in values)
            clauses.append(f"{col} IN ({placeholders})")
            params.extend(values)

    def add_not_in(col: str, values: tuple[str, ...]) -> None:
        if values:
            placeholders = ", ".join("?" for _ in values)
            clauses.append(f"{col} NOT IN ({placeholders})")
            params.extend(values)

    add_in("l.profile_id", filters.profile_ids)
    add_in("l.language_code", filters.language_codes)
    add_in("l.script_code", filters.script_codes)
    add_in("l.text_modality", filters.text_modalities)
    add_in("l.source_id", filters.source_ids)
    add_in("l.document_id", filters.document_ids)
    add_in("l.page_id", filters.page_ids)
    add_in("l.stream", filters.include_streams)
    add_not_in("l.stream", filters.exclude_streams)

    if filters.min_confidence is not None:
        clauses.append("l.confidence IS NOT NULL AND l.confidence >= ?")
        params.append(float(filters.min_confidence))

    if not clauses:
        return "", []
    return " AND " + " AND ".join(clauses), params


def _select_candidate_rows(
    db: SearchIndexDB,
    *,
    col_name: str,
    norm_query: str,
    profile_group: tuple[str, ...],
    match_mode: MatchMode,
    filter_sql: str,
    filter_params: list[Any],
) -> list[Any]:
    """Use FTS5 trigram/token index when applicable, falling back to B-tree + INSTR for 1-2 char queries."""
    profile_placeholders = ", ".join("?" for _ in profile_group)
    base_sql = (
        "SELECT l.*, d.title, d.author, d.date_or_period, "
        "d.archive_or_publisher, d.catalog_id, d.work_type "
        "FROM indexed_lines l "
        "JOIN indexed_documents d ON d.document_id = l.document_id "
        f"WHERE l.profile_id IN ({profile_placeholders}) "
        f"{filter_sql}"
    )
    params: list[Any] = [*profile_group, *filter_params]

    use_trigram = False
    fts_expr = ""
    if match_mode in ("substring", "phrase") and len(norm_query) >= 3:
        use_trigram = True
        fts_expr = f"{col_name} : {_escape_fts5_phrase(norm_query)}"
    elif match_mode == "token":
        tokens = [tok for tok in norm_query.split() if tok]
        long_tokens = [tok for tok in tokens if len(tok) >= 3]
        if long_tokens and len(long_tokens) == len(tokens):
            use_trigram = True
            fts_expr = " AND ".join(f"{col_name} : {_escape_fts5_phrase(tok)}" for tok in long_tokens)

    if use_trigram:
        sql = (
            f"{base_sql} "
            "AND l.line_pk IN ("
            "SELECT rowid FROM lines_fts_trigram WHERE lines_fts_trigram MATCH ?"
            ")"
        )
        return db.connection.execute(sql, [*params, fts_expr]).fetchall()

    # Exact short-query fallback (1-2 chars such as 'ڭ', 'ٮ', 'ڢ', 'İ'): exact UTF-8 substring check.
    if match_mode in ("substring", "phrase"):
        sql = f"{base_sql} AND INSTR(l.{col_name}, ?) > 0"
        return db.connection.execute(sql, [*params, norm_query]).fetchall()

    tokens = [tok for tok in norm_query.split() if tok]
    if not tokens:
        return []
    instr_clauses = " AND ".join(f"INSTR(l.{col_name}, ?) > 0" for _ in tokens)
    sql = f"{base_sql} AND {instr_clauses}"
    return db.connection.execute(sql, [*params, *tokens]).fetchall()


def search_index(
    db: SearchIndexDB,
    query: str,
    *,
    tier: SearchTier = "strict",
    match_mode: MatchMode = "substring",
    filters: SearchFilters | None = None,
    limit: int = 100,
    redact_non_public: bool = True,
    profile_registry: ProfileRegistry | None = None,
) -> SearchResponse:
    """Execute a multi-script query across the local SQLite index with provenance & raw spans."""
    if not isinstance(query, str) or not query.strip():
        raise SearchQueryError("Search query must be a non-empty string.")
    if tier not in VALID_SEARCH_TIERS:
        raise SearchQueryError(
            f"Invalid search tier {tier!r}; expected one of {sorted(VALID_SEARCH_TIERS)}."
        )
    if match_mode not in VALID_MATCH_MODES:
        raise SearchQueryError(
            f"Invalid match_mode {match_mode!r}; expected one of {sorted(VALID_MATCH_MODES)}."
        )
    if limit < 1:
        raise SearchQueryError(f"limit must be >= 1; got {limit}.")

    eff_filters = filters or SearchFilters()
    prof_reg = profile_registry or ProfileRegistry.from_yaml_file()
    col_name = _TIER_TO_COLUMN[tier]

    filter_sql, filter_params = _build_filter_sql(eff_filters)
    if eff_filters.profile_ids:
        candidate_profiles = tuple(
            prof_reg.resolve_profile_id(p, allow_aliases=True)[0] for p in eff_filters.profile_ids
        )
    else:
        rows_p = db.connection.execute(
            f"SELECT DISTINCT l.profile_id FROM indexed_lines l WHERE 1=1 {filter_sql} ORDER BY l.profile_id",
            filter_params,
        ).fetchall()
        candidate_profiles = tuple(str(r["profile_id"]) for r in rows_p)

    normalized_queries_by_profile: dict[str, str] = {}
    profiles_by_norm_query: dict[str, list[str]] = defaultdict(list)
    for pid in candidate_profiles:
        nq = normalize_query_for_profile(query, pid, tier, registry=prof_reg)
        normalized_queries_by_profile[pid] = nq
        if nq:
            profiles_by_norm_query[nq].append(pid)

    hits: list[SearchHit] = []
    seen_line_uids: set[str] = set()

    for norm_q, profile_group in profiles_by_norm_query.items():
        rows = _select_candidate_rows(
            db,
            col_name=col_name,
            norm_query=norm_q,
            profile_group=tuple(profile_group),
            match_mode=match_mode,
            filter_sql=filter_sql,
            filter_params=filter_params,
        )
        for row in rows:
            l_uid = str(row["line_uid"])
            if l_uid in seen_line_uids:
                continue

            pid = str(row["profile_id"])
            text_raw = str(row["text_raw"])
            tier_spans, raw_spans = find_tier_matches_with_raw_spans(
                text_raw,
                pid,
                query,
                tier,
                match_mode=match_mode,
                registry=prof_reg,
            )
            if not raw_spans:
                continue

            seen_line_uids.add(l_uid)
            bbox = (
                {
                    "x_min": int(row["bbox_x_min"]),
                    "y_min": int(row["bbox_y_min"]),
                    "x_max": int(row["bbox_x_max"]),
                    "y_max": int(row["bbox_y_max"]),
                    "coordinate_frame": str(row["bbox_frame"] or "original_page"),
                }
                if row["bbox_x_min"] is not None
                else None
            )
            polygon = json.loads(row["polygon_json"]) if row["polygon_json"] else None
            highlighted = format_highlighted_text(text_raw, raw_spans)

            hits.append(
                SearchHit(
                    line_uid=l_uid,
                    document_id=str(row["document_id"]),
                    source_id=str(row["source_id"]),
                    page_id=str(row["page_id"]),
                    page_index=int(row["page_index"]),
                    line_id=str(row["line_id"]),
                    profile_id=pid,
                    language_code=str(row["language_code"]),
                    script_code=str(row["script_code"]),
                    reading_direction=str(row["reading_direction"]),
                    text_modality=str(row["text_modality"]),
                    writing_style=row["writing_style"],
                    stream=str(row["stream"]),
                    region_id=row["region_id"],
                    region_class=row["region_class"],
                    reading_order=int(row["reading_order"]),
                    bbox=bbox,
                    polygon=polygon,
                    confidence=float(row["confidence"]) if row["confidence"] is not None else None,
                    review_status=str(row["review_status"]),
                    access_control_policy=str(row["access_control_policy"]),
                    redacted_for_privacy=False,
                    title=row["title"],
                    author=row["author"],
                    date_or_period=row["date_or_period"],
                    archive_or_publisher=row["archive_or_publisher"],
                    catalog_id=row["catalog_id"],
                    work_type=row["work_type"],
                    initial_ocr_text_raw=row["initial_ocr_text_raw"],
                    text_raw=text_raw,
                    text_normalized=str(row["text_normalized"]),
                    text_search_strict=str(row["text_search_strict"]),
                    text_search_broad=str(row["text_search_broad"]),
                    matched_field=col_name,
                    match_spans_tier=tier_spans,
                    match_spans_raw=raw_spans,
                    highlighted_text_raw=highlighted,
                )
            )

    hits.sort(
        key=lambda h: (
            h.document_id,
            h.page_index,
            h.page_id,
            STREAM_SORT_RANK.get(h.stream, 99),
            h.reading_order,
            h.line_id,
        )
    )
    limited_hits = tuple(hits[:limit])
    response = SearchResponse(
        query=query,
        search_tier=tier,
        match_mode=match_mode,
        filters=eff_filters,
        normalized_queries_by_profile=normalized_queries_by_profile,
        hits=limited_hits,
    )
    return redact_search_response(response) if redact_non_public else response
