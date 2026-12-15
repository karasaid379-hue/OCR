(() => {
  "use strict";

  const STREAM_COLORS = {
    primary: "#3b82f6",
    footnote: "#14b8a6",
    marginalia: "#f59e0b",
    non_text: "#64748b",
  };

  const state = {
    profilesData: null,
    sources: [],
    documents: [],
    activeDocId: null,
    activePageId: null,
    layout: null,
    lines: [],
    selectedLineId: null,
    recZoom: null,
    recImage: null,
    layoutImage: null,
    activeJobTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("Content-Type") || "";
    if (contentType.includes("application/json")) {
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      return data;
    }
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return resp.text();
  }

  function showGlobalBanner(msg) {
    const el = $("global-banner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function showStatus(id, msg, isErr = false) {
    const el = $(id);
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.className = `status-msg ${isErr ? "err" : "ok"}`;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "layout") {
      renderLayoutCanvas();
    } else if (tabName === "recognize") {
      renderRecCanvas();
    }
  }

  function getActiveDoc() {
    return state.documents.find((d) => d.document_id === state.activeDocId) || null;
  }

  function getActivePage() {
    const doc = getActiveDoc();
    if (!doc) return null;
    return doc.pages.find((p) => p.page_id === state.activePageId) || doc.pages[0] || null;
  }

  function getProfileObj(profileId) {
    if (!state.profilesData) return null;
    return state.profilesData.profiles.find((p) => p.profile_id === profileId) || null;
  }

  async function refreshHealth() {
    const h = await apiFetch("/api/health");
    const pill = $("health-pill");
    pill.textContent = `${h.device.toUpperCase()} · ${h.index_summary.lines || 0} indexed lines`;
    pill.className = "badge ok";
  }

  async function refreshProfiles() {
    state.profilesData = await apiFetch("/api/profiles");
    const upProf = $("upload-profile-select");
    const searchProf = $("search-profile-filter");
    const prevUp = upProf.value;

    upProf.innerHTML = "";
    searchProf.innerHTML = '<option value="">All Profiles</option>';

    state.profilesData.profiles.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.profile_id;
      if (!p.eligible_for_general_training) {
        opt.textContent = `${p.profile_id} [LOCKED: future specialist]`;
        opt.disabled = true;
      } else {
        opt.textContent = `${p.profile_id} (${p.language_code}/${p.script_code}, ${p.reading_direction.toUpperCase()}, ${p.recognition_task}) [${p.status_badge}]`;
      }
      upProf.appendChild(opt);

      if (p.eligible_for_general_training) {
        const sOpt = document.createElement("option");
        sOpt.value = p.profile_id;
        sOpt.textContent = p.profile_id;
        searchProf.appendChild(sOpt);
      }
    });

    if (prevUp && [...upProf.options].some((o) => o.value === prevUp && !o.disabled)) {
      upProf.value = prevUp;
    }

    // Recipes & layout configs
    const recipeEls = [$("layout-recipe-select"), $("rec-recipe-select")];
    recipeEls.forEach((sel) => {
      const prev = sel.value;
      sel.innerHTML = "";
      state.profilesData.preprocessing_recipes.forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r.recipe_name;
        opt.textContent = r.is_default_baseline
          ? `${r.recipe_name} (default)`
          : `${r.recipe_name} [${r.scope}]`;
        sel.appendChild(opt);
      });
      if (prev && [...sel.options].some((o) => o.value === prev)) {
        sel.value = prev;
      }
    });

    const layoutSel = $("layout-config-select");
    layoutSel.innerHTML = "";
    state.profilesData.layout_configs.forEach((cfg) => {
      const opt = document.createElement("option");
      opt.value = cfg.config_name;
      opt.textContent = `${cfg.config_name} (${cfg.reading_direction.toUpperCase()})`;
      layoutSel.appendChild(opt);
    });

    updateProfileSelectionUI();
  }

  function populateCheckpointSelect(selectEl, profileId) {
    selectEl.innerHTML = "";
    const prof = getProfileObj(profileId);
    if (!prof || !prof.checkpoints || prof.checkpoints.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = `No checkpoint loaded for ${profileId || "profile"}`;
      selectEl.appendChild(opt);
      return;
    }
    prof.checkpoints.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.checkpoint_id;
      const cerTxt = c.best_val_cer !== null ? `val_cer=${c.best_val_cer.toFixed(4)}` : "val_cer=n/a";
      opt.textContent = `${c.run_name} (${cerTxt}) [${c.maturity_badge}]`;
      selectEl.appendChild(opt);
    });
    if (prof.default_checkpoint_id) {
      selectEl.value = prof.default_checkpoint_id;
    }
  }

  function updateProfileSelectionUI() {
    const pid = $("upload-profile-select").value;
    const prof = getProfileObj(pid);
    populateCheckpointSelect($("upload-checkpoint-select"), pid);

    const box = $("profile-honesty-box");
    if (!prof) {
      box.textContent = "Select a profile.";
      box.className = "notice-box";
    } else if (!prof.eligible_for_general_training) {
      box.className = "notice-box locked";
      box.textContent = `LOCKED: ${prof.honesty_note}`;
    } else if (prof.availability_status === "no_checkpoint_available") {
      box.className = "notice-box warn";
      box.textContent = prof.honesty_note;
    } else {
      box.className = "notice-box warn";
      box.innerHTML = `<strong>${prof.status_badge}</strong>: ${prof.honesty_note}`;
    }
    filterSourcesForProfile();
  }

  async function refreshSources() {
    const data = await apiFetch("/api/sources");
    state.sources = data.sources || [];
    filterSourcesForProfile();
  }

  function filterSourcesForProfile() {
    const pid = $("upload-profile-select").value;
    const sel = $("upload-source-select");
    const prev = sel.value;
    sel.innerHTML = "";

    const matching = state.sources.filter((s) => s.profile_id === pid);
    const list = matching.length > 0 ? matching : state.sources;

    list.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.source_id;
      const blocked = !s.eligible_for_upload ? " [BLOCKED]" : "";
      opt.textContent = `${s.source_id} · ${s.title_or_work} (${s.license_status}, ${s.access_control_policy})${blocked}`;
      sel.appendChild(opt);
    });

    if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
    updateSourceGovernanceBox();
  }

  function updateSourceGovernanceBox() {
    const sid = $("upload-source-select").value;
    const src = state.sources.find((s) => s.source_id === sid);
    const box = $("source-governance-box");
    if (!src) {
      box.className = "notice-box";
      box.textContent = "No source selected.";
      return;
    }
    if (!src.eligible_for_upload) {
      box.className = "notice-box locked";
      box.textContent = `BLOCKED: ${src.governance_reasons.join("; ")}`;
    } else if (src.is_non_public) {
      box.className = "notice-box warn";
      box.textContent = `Non-public source (${src.access_control_policy}, ${src.license_status}): local inspection allowed, shared exports will redact sensitive text as [REDACTED_NON_PUBLIC_SOURCE].`;
    } else {
      box.className = "notice-box";
      box.textContent = `Permitted source (${src.license_status}, ${src.access_control_policy}). Attribution: ${src.attribution_requirements || "none"}.`;
    }
  }

  async function refreshDocuments() {
    const data = await apiFetch("/api/documents");
    state.documents = data.documents || [];
    $("doc-count").textContent = String(state.documents.length);

    const docSel = $("active-doc-select");
    const expSel = $("export-doc-select");
    const listEl = $("documents-list");
    docSel.innerHTML = "";
    expSel.innerHTML = "";
    listEl.innerHTML = "";

    if (state.documents.length === 0) {
      state.activeDocId = null;
      state.activePageId = null;
      docSel.innerHTML = '<option value="">No documents uploaded</option>';
      expSel.innerHTML = '<option value="">No documents</option>';
      $("active-page-select").innerHTML = "";
      listEl.innerHTML = '<div class="muted">Upload an image or PDF to begin.</div>';
      updateActiveDocumentUI();
      return;
    }

    state.documents.forEach((doc) => {
      const opt1 = document.createElement("option");
      opt1.value = doc.document_id;
      opt1.textContent = `${doc.document_id} (${doc.profile_id}, ${doc.total_page_count}p)`;
      docSel.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = doc.document_id;
      opt2.textContent = `${doc.document_id} (${doc.profile_id})`;
      expSel.appendChild(opt2);

      const card = document.createElement("div");
      card.className = "doc-item";
      card.innerHTML = `
        <div class="card-header-row">
          <strong>${escapeHtml(doc.document_id)}</strong>
          <div>
            <span class="badge">${escapeHtml(doc.profile_id)}</span>
            <span class="badge ${doc.is_non_public ? "warn" : "ok"}">${escapeHtml(doc.access_control_policy)}</span>
          </div>
        </div>
        <div class="muted">
          File: ${escapeHtml(doc.original_filename)} · ${escapeHtml(doc.source_format)} (${doc.total_page_count} page(s)) · SHA256: <code>${escapeHtml(doc.source_sha256.slice(0, 12))}...</code>
        </div>
        <div class="actions-row">
          <button type="button" class="secondary-btn open-doc-btn" data-doc="${escapeHtml(doc.document_id)}">Inspect</button>
          <button type="button" class="danger-btn del-doc-btn" data-doc="${escapeHtml(doc.document_id)}">Delete</button>
        </div>
      `;
      listEl.appendChild(card);
    });

    listEl.querySelectorAll(".open-doc-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectDocument(btn.dataset.doc);
        switchTab("layout");
      });
    });
    listEl.querySelectorAll(".del-doc-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await apiFetch(`/api/documents/${encodeURIComponent(btn.dataset.doc)}`, { method: "DELETE" });
        await refreshDocuments();
        await refreshHealth();
      });
    });

    if (!state.activeDocId || !state.documents.some((d) => d.document_id === state.activeDocId)) {
      state.activeDocId = state.documents[0].document_id;
    }
    docSel.value = state.activeDocId;
    expSel.value = state.activeDocId;
    populatePageSelect();
    await updateActiveDocumentUI();
  }

  function populatePageSelect() {
    const doc = getActiveDoc();
    const pgSel = $("active-page-select");
    pgSel.innerHTML = "";
    if (!doc) return;
    doc.pages.forEach((pg) => {
      const opt = document.createElement("option");
      opt.value = pg.page_id;
      opt.textContent = `p${pg.page_index + 1}: ${pg.page_id} (${pg.source_mode}, ${pg.line_count} lines)`;
      pgSel.appendChild(opt);
    });
    if (!state.activePageId || !doc.pages.some((p) => p.page_id === state.activePageId)) {
      state.activePageId = doc.pages[0]?.page_id || null;
    }
    pgSel.value = state.activePageId || "";
  }

  async function selectDocument(docId, pageId = null, lineId = null) {
    state.activeDocId = docId;
    $("active-doc-select").value = docId;
    $("export-doc-select").value = docId;
    populatePageSelect();
    if (pageId) {
      state.activePageId = pageId;
      $("active-page-select").value = pageId;
    }
    state.selectedLineId = lineId;
    await updateActiveDocumentUI();
  }

  async function updateActiveDocumentUI() {
    const doc = getActiveDoc();
    const pg = getActivePage();
    const badgesEl = $("active-badges");
    badgesEl.innerHTML = "";
    showGlobalBanner("");
    updateExportPrivacyBox();

    if (!doc || !pg) {
      $("prep-original-img").removeAttribute("src");
      $("prep-output-img").removeAttribute("src");
      state.layout = null;
      state.lines = [];
      renderRecLinesList();
      return;
    }

    const prof = getProfileObj(doc.profile_id);
    const badgeStatus = prof ? prof.status_badge : "synthetic_pipeline_validation";
    badgesEl.innerHTML = `
      <span class="badge">${escapeHtml(doc.profile_id)}</span>
      <span class="badge">${escapeHtml(doc.reading_direction.toUpperCase())}</span>
      <span class="badge">${escapeHtml(pg.source_mode)}</span>
      <span class="badge ${escapeHtml(badgeStatus)}">${escapeHtml(badgeStatus)}</span>
    `;

    if (doc.governance_warnings && doc.governance_warnings.length > 0) {
      showGlobalBanner(doc.governance_warnings.join(" | "));
    }

    // Set layout config & checkpoint selects to match active document's profile
    populateCheckpointSelect($("rec-checkpoint-select"), doc.profile_id);
    const defaultLayout = doc.reading_direction === "ltr" ? "tr_latin_ltr_default" : "arabic_ottoman_rtl_conservative";
    if ([...$("layout-config-select").options].some((o) => o.value === defaultLayout)) {
      $("layout-config-select").value = defaultLayout;
    }

    // Set RTL/LTR direction on diplomatic editor
    $("editor-text-raw").setAttribute("dir", doc.reading_direction);
    $("editor-initial-text").setAttribute("dir", doc.reading_direction);
    $("tier-normalized").setAttribute("dir", doc.reading_direction);
    $("tier-strict").setAttribute("dir", doc.reading_direction);
    $("tier-broad").setAttribute("dir", doc.reading_direction);

    const imgUrl = `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/image.png`;
    $("prep-original-img").src = imgUrl;
    $("prep-output-img").src = imgUrl;
    $("prep-recipe-label").textContent = pg.last_preprocessing_recipe || "no_preprocessing";

    await loadLayoutAndLinesForActivePage();
  }

  async function loadLayoutAndLinesForActivePage() {
    const doc = getActiveDoc();
    const pg = getActivePage();
    if (!doc || !pg) return;

    // Load layout if present
    state.layout = null;
    if (pg.has_layout) {
      try {
        const res = await apiFetch(
          `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/layout`
        );
        state.layout = res.layout;
      } catch (_err) {
        state.layout = null;
      }
    }
    updateLayoutSummaryUI();

    // Load indexed lines
    try {
      const lRes = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines`
      );
      state.lines = lRes.lines || [];
    } catch (_err) {
      state.lines = [];
    }

    if (state.lines.length > 0 && (!state.selectedLineId || !state.lines.some((l) => l.line_id === state.selectedLineId))) {
      state.selectedLineId = state.lines[0].line_id;
    }

    await loadPageImageForCanvases();
    renderRecLinesList();
    populateLineEditor();
  }

  async function loadPageImageForCanvases() {
    const doc = getActiveDoc();
    const pg = getActivePage();
    if (!doc || !pg) return;

    const usePrep = $("toggle-preprocessed-bg").checked && pg.last_preprocessing_recipe && pg.last_preprocessing_recipe !== "no_preprocessing";
    const baseUrl = `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/image.png`;
    const layoutUrl = usePrep ? `${baseUrl}?recipe=${encodeURIComponent(pg.last_preprocessing_recipe)}` : baseUrl;

    state.recImage = await loadImg(baseUrl);
    state.layoutImage = await loadImg(layoutUrl);
    state.recZoom = null;
    renderLayoutCanvas();
    renderRecCanvas();
  }

  function loadImg(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = url;
    });
  }

  function updateLayoutSummaryUI() {
    const banner = $("layout-review-banner");
    const box = $("layout-summary");
    if (!state.layout) {
      banner.classList.add("hidden");
      box.textContent = "No layout segmentation run on this page yet.";
      return;
    }
    const l = state.layout;
    if (l.requires_manual_review) {
      banner.textContent = `Manual layout review flagged: ${(l.manual_review_reasons || []).join(", ") || "ambiguous reading order"}`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }
    box.textContent = `Config: ${l.config_name} · Direction: ${l.reading_direction.toUpperCase()} · Regions: ${(l.regions || []).length} · Lines: ${(l.lines || []).length} · Warnings: ${(l.warnings || []).length}`;
  }

  function renderLayoutCanvas() {
    const canvas = $("layout-canvas");
    const box = canvas.parentElement;
    canvas.width = Math.max(260, box.clientWidth);
    canvas.height = Math.max(240, box.clientHeight);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!state.layoutImage) return;
    const scale = Math.min((canvas.width - 20) / state.layoutImage.width, (canvas.height - 20) / state.layoutImage.height);
    const ox = (canvas.width - state.layoutImage.width * scale) / 2;
    const oy = (canvas.height - state.layoutImage.height * scale) / 2;
    ctx.drawImage(state.layoutImage, ox, oy, state.layoutImage.width * scale, state.layoutImage.height * scale);

    if (!state.layout) return;
    if ($("toggle-regions").checked) {
      (state.layout.regions || []).forEach((reg) => {
        const bb = reg.original_bbox;
        if (!bb) return;
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(ox + bb.x_min * scale, oy + bb.y_min * scale, (bb.x_max - bb.x_min) * scale, (bb.y_max - bb.y_min) * scale);
      });
    }
    if ($("toggle-lines").checked) {
      (state.layout.lines || []).forEach((ln) => {
        const color = STREAM_COLORS[ln.stream] || "#3b82f6";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        const poly = ln.original_polygon && ln.original_polygon.points;
        if (poly && poly.length >= 3) {
          ctx.beginPath();
          poly.forEach((pt, idx) => {
            const px = ox + pt[0] * scale;
            const py = oy + pt[1] * scale;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.stroke();
        } else if (ln.original_bbox) {
          const bb = ln.original_bbox;
          ctx.strokeRect(ox + bb.x_min * scale, oy + bb.y_min * scale, (bb.x_max - bb.x_min) * scale, (bb.y_max - bb.y_min) * scale);
        }
        const bb = ln.original_bbox;
        if (bb) {
          ctx.fillStyle = color;
          ctx.font = "11px sans-serif";
          ctx.fillText(`#${ln.order_index}`, ox + bb.x_min * scale + 2, oy + bb.y_min * scale - 2);
        }
      });
    }
  }

  function getRecTransform() {
    const canvas = $("rec-canvas");
    if (!state.recImage) return { scale: 1, ox: 0, oy: 0 };
    const fitScale = Math.min((canvas.width - 24) / state.recImage.width, (canvas.height - 24) / state.recImage.height);
    const scale = state.recZoom || fitScale;
    const ox = (canvas.width - state.recImage.width * scale) / 2;
    const oy = (canvas.height - state.recImage.height * scale) / 2;
    return { scale, ox, oy };
  }

  function renderRecCanvas() {
    const canvas = $("rec-canvas");
    const wrap = $("rec-canvas-wrap");
    canvas.width = Math.max(260, wrap.clientWidth);
    canvas.height = Math.max(240, wrap.clientHeight);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!state.recImage) return;
    const { scale, ox, oy } = getRecTransform();
    $("rec-zoom-label").textContent = `${Math.round(scale * 100)}%`;
    ctx.drawImage(state.recImage, ox, oy, state.recImage.width * scale, state.recImage.height * scale);

    const overlayItems = state.lines.length > 0
      ? state.lines.map((l) => ({ line_id: l.line_id, stream: l.stream, bbox: l.bbox, order: l.reading_order }))
      : ((state.layout && state.layout.lines) || []).map((l) => ({
          line_id: l.line_id,
          stream: l.stream,
          bbox: l.original_bbox,
          order: l.order_index,
        }));

    overlayItems.forEach((item) => {
      if (!item.bbox) return;
      const isSel = item.line_id === state.selectedLineId;
      ctx.strokeStyle = isSel ? "#facc15" : (STREAM_COLORS[item.stream] || "#3b82f6");
      ctx.lineWidth = isSel ? 3 : 1.8;
      ctx.strokeRect(
        ox + item.bbox.x_min * scale,
        oy + item.bbox.y_min * scale,
        (item.bbox.x_max - item.bbox.x_min) * scale,
        (item.bbox.y_max - item.bbox.y_min) * scale
      );
    });
  }

  function renderRecLinesList() {
    const list = $("rec-line-list");
    const items = state.lines;
    $("rec-line-count").textContent = String(items.length);
    list.innerHTML = "";
    if (items.length === 0) {
      list.innerHTML = '<div class="muted">No recognized lines yet. Run "Recognize Full Page".</div>';
      return;
    }
    items.forEach((ln) => {
      const row = document.createElement("div");
      row.className = `line-item ${ln.line_id === state.selectedLineId ? "selected" : ""}`;
      const conf = ln.confidence !== null ? ln.confidence.toFixed(3) : "n/a";
      row.innerHTML = `
        <div>
          <span class="badge stream-${escapeHtml(ln.stream)}">${escapeHtml(ln.stream)}</span>
          <strong>${escapeHtml(ln.line_id)}</strong>
          <span class="muted">ord=${ln.reading_order} · conf=${conf} · ${escapeHtml(ln.review_status)}</span>
        </div>
        <bdi dir="${escapeHtml(ln.reading_direction)}">${escapeHtml(ln.text_raw.slice(0, 42))}</bdi>
      `;
      row.addEventListener("click", async () => {
        state.selectedLineId = ln.line_id;
        renderRecLinesList();
        renderRecCanvas();
        await populateLineEditor();
      });
      list.appendChild(row);
    });
  }

  async function populateLineEditor() {
    const doc = getActiveDoc();
    const pg = getActivePage();
    const ln = state.lines.find((l) => l.line_id === state.selectedLineId) || null;
    const cropImg = $("editor-crop-img");
    const cropEmpty = $("editor-crop-empty");
    const initBox = $("editor-initial-ocr");

    if (!doc || !pg || !ln) {
      cropImg.removeAttribute("src");
      cropImg.classList.add("hidden");
      cropEmpty.classList.remove("hidden");
      $("editor-line-meta").textContent = "";
      $("editor-text-raw").value = "";
      $("tier-normalized").textContent = "";
      $("tier-strict").textContent = "";
      $("tier-broad").textContent = "";
      initBox.classList.add("hidden");
      $("editor-history").textContent = "No line selected.";
      return;
    }

    if (ln.bbox) {
      cropImg.src = `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/crop.png?x_min=${ln.bbox.x_min}&y_min=${ln.bbox.y_min}&x_max=${ln.bbox.x_max}&y_max=${ln.bbox.y_max}`;
      cropImg.classList.remove("hidden");
      cropEmpty.classList.add("hidden");
    } else {
      cropImg.classList.add("hidden");
      cropEmpty.classList.remove("hidden");
    }

    const confStr = ln.confidence !== null ? `${ln.confidence.toFixed(4)} (uncalibrated)` : "n/a";
    $("editor-line-meta").textContent = `Line: ${ln.line_id} | Stream: ${ln.stream} | Order: ${ln.reading_order} | Conf: ${confStr} | Status: ${ln.review_status}`;
    $("editor-text-raw").value = ln.text_raw;
    $("tier-normalized").textContent = ln.text_normalized;
    $("tier-strict").textContent = ln.text_search_strict;
    $("tier-broad").textContent = ln.text_search_broad;

    if (ln.initial_ocr_text_raw !== null && ln.initial_ocr_text_raw !== undefined) {
      $("editor-initial-text").textContent = ln.initial_ocr_text_raw;
      initBox.classList.remove("hidden");
    } else {
      initBox.classList.add("hidden");
    }

    try {
      const hRes = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines/${encodeURIComponent(ln.line_id)}/history`
      );
      renderHistory(hRes.history || []);
    } catch (_err) {
      renderHistory([]);
    }
  }

  function renderHistory(history) {
    const el = $("editor-history");
    if (!history || history.length === 0) {
      el.innerHTML = '<div class="muted">No correction revisions yet.</div>';
      return;
    }
    el.innerHTML = "";
    history.forEach((ev) => {
      const div = document.createElement("div");
      div.className = "audit-entry";
      div.innerHTML = `
        <div><strong>#${ev.revision_id}</strong> ${escapeHtml(ev.actor_id)} · ${escapeHtml(ev.previous_review_status)} → ${escapeHtml(ev.new_review_status)} · <span class="muted">${escapeHtml(ev.updated_at_utc)}</span></div>
        <div><span class="muted">From:</span> <bdi dir="auto">${escapeHtml(ev.previous_text_raw)}</bdi></div>
        <div><span class="muted">To:</span> <bdi dir="auto">${escapeHtml(ev.new_text_raw)}</bdi></div>
        ${ev.note ? `<div class="muted">Note: ${escapeHtml(ev.note)}</div>` : ""}
      `;
      el.appendChild(div);
    });
  }

  function pollJob(jobId) {
    if (state.activeJobTimer) clearInterval(state.activeJobTimer);
    const jb = $("job-banner");
    jb.classList.remove("hidden");
    jb.textContent = `Job ${jobId}: queued...`;

    state.activeJobTimer = setInterval(async () => {
      try {
        const job = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        jb.textContent = `Job ${job.job_id} [${job.status}]: ${job.progress_message}`;
        if (job.status === "succeeded") {
          clearInterval(state.activeJobTimer);
          state.activeJobTimer = null;
          setTimeout(() => jb.classList.add("hidden"), 2500);
          await refreshDocuments();
          await refreshHealth();
          await loadLayoutAndLinesForActivePage();
          showStatus("editor-status-msg", `Recognition finished (${job.result.line_count} line(s)).`);
        } else if (job.status === "failed") {
          clearInterval(state.activeJobTimer);
          state.activeJobTimer = null;
          showStatus("editor-status-msg", job.error || "Recognition failed.", true);
        }
      } catch (err) {
        clearInterval(state.activeJobTimer);
        state.activeJobTimer = null;
        showStatus("editor-status-msg", err.message, true);
      }
    }, 450);
  }

  function updateExportPrivacyBox() {
    const docId = $("export-doc-select").value || state.activeDocId;
    const doc = state.documents.find((d) => d.document_id === docId);
    const box = $("export-privacy-box");
    if (!doc) {
      box.className = "notice-box";
      box.textContent = "Select a recognized document to export.";
      return;
    }
    if (doc.is_non_public) {
      box.className = "notice-box warn";
      box.textContent = `Privacy Redaction Active: source '${doc.source_id}' uses access_control_policy='${doc.access_control_policy}'. Shared exports redact line text and file paths to [REDACTED_NON_PUBLIC_SOURCE].`;
    } else {
      box.className = "notice-box";
      box.textContent = `Public open source ('${doc.source_id}'): full diplomatic & normalized text exported cleanly.`;
    }
  }

  function insertAtCursor(textarea, token) {
    const start = textarea.selectionStart || 0;
    const end = textarea.selectionEnd || 0;
    const val = textarea.value;
    textarea.value = val.slice(0, start) + token + val.slice(end);
    textarea.focus();
    const pos = start + token.length;
    textarea.setSelectionRange(pos, pos);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // Wire event listeners
  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("upload-profile-select").addEventListener("change", updateProfileSelectionUI);
    $("upload-source-select").addEventListener("change", updateSourceGovernanceBox);

    $("btn-reg-ckpt").addEventListener("click", async () => {
      try {
        const path = $("reg-ckpt-path").value.trim();
        const pid = $("reg-ckpt-profile").value.trim() || null;
        await apiFetch("/api/checkpoints/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ checkpoint_path: path, expected_profile_id: pid, set_as_default: true }),
        });
        await refreshProfiles();
        showStatus("upload-status", "Checkpoint validated and registered.");
      } catch (err) {
        showStatus("upload-status", err.message, true);
      }
    });

    $("btn-reg-source").addEventListener("click", async () => {
      try {
        const payload = {
          source_id: $("new-src-id").value.trim(),
          profile_id: $("upload-profile-select").value,
          title_or_work: $("new-src-title").value.trim(),
          author: $("new-src-author").value.trim(),
          publisher_or_archive: $("new-src-archive").value.trim(),
          date_or_period: $("new-src-date").value.trim(),
          handwriting_or_print_style: $("new-src-style").value.trim(),
          license_status: $("new-src-license").value,
          access_control_policy: $("new-src-acl").value,
          contains_personal_or_private_data: $("new-src-private").checked,
          reviewer_id: $("new-src-reviewer").value.trim(),
          review_date: $("new-src-review-date").value.trim(),
        };
        const res = await apiFetch("/api/sources", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        await refreshSources();
        $("upload-source-select").value = res.source.source_id;
        updateSourceGovernanceBox();
        showStatus("upload-status", `Registered local source '${res.source.source_id}'.`);
      } catch (err) {
        showStatus("upload-status", err.message, true);
      }
    });

    $("upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = $("upload-file");
      if (!fileInput.files || fileInput.files.length === 0) return;

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("source_id", $("upload-source-select").value);
      fd.append("profile_id", $("upload-profile-select").value);
      fd.append("pdf_dpi", $("upload-pdf-dpi").value || "300");
      if ($("upload-doc-id").value.trim()) {
        fd.append("document_id", $("upload-doc-id").value.trim());
      }
      const bib = {
        title: $("upload-bib-title").value.trim() || null,
        author: $("upload-bib-author").value.trim() || null,
        date_or_period: $("upload-bib-date").value.trim() || null,
        catalog_id: $("upload-bib-catalog").value.trim() || null,
      };
      fd.append("bibliographic_json", JSON.stringify(bib));

      try {
        const res = await apiFetch("/api/documents/upload", { method: "POST", body: fd });
        state.activeDocId = res.document.document_id;
        state.activePageId = res.document.pages[0]?.page_id || null;
        await refreshDocuments();
        showStatus("upload-status", `Ingested '${res.document.document_id}' (${res.document.total_page_count} page(s), SHA-256 verified).`);
      } catch (err) {
        showStatus("upload-status", err.message, true);
      }
    });

    $("active-doc-select").addEventListener("change", async () => {
      await selectDocument($("active-doc-select").value);
    });

    $("active-page-select").addEventListener("change", async () => {
      state.activePageId = $("active-page-select").value;
      state.selectedLineId = null;
      await updateActiveDocumentUI();
    });

    $("btn-preview-preprocess").addEventListener("click", async () => {
      const doc = getActiveDoc();
      const pg = getActivePage();
      if (!doc || !pg) return;
      const recipe = $("layout-recipe-select").value;
      const res = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/preprocess`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ recipe_name: recipe }),
        }
      );
      $("prep-output-img").src = `${res.preview_url}${res.preview_url.includes("?") ? "&" : "?"}t=${Date.now()}`;
      $("prep-recipe-label").textContent = res.recipe_name;
      pg.last_preprocessing_recipe = res.recipe_name;
      if (res.steps.length === 0) {
        $("prep-steps-audit").innerHTML = '<div class="muted">no_preprocessing baseline (0 transforms applied).</div>';
      } else {
        const rows = res.steps
          .map((s) => `<tr><td>${s.index}</td><td>${escapeHtml(s.operation)}</td><td>${s.enabled}</td><td>${escapeHtml(s.input_mode)} → ${escapeHtml(s.output_mode)}</td><td>${s.elapsed_ms.toFixed(2)} ms</td></tr>`)
          .join("");
        $("prep-steps-audit").innerHTML = `<table><thead><tr><th>#</th><th>Op</th><th>On</th><th>Mode</th><th>Time</th></tr></thead><tbody>${rows}</tbody></table>`;
      }
      await loadPageImageForCanvases();
    });

    $("btn-run-segment").addEventListener("click", async () => {
      const doc = getActiveDoc();
      const pg = getActivePage();
      if (!doc || !pg) return;
      const cfg = $("layout-config-select").value;
      const res = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/segment`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ layout_config_name: cfg }),
        }
      );
      state.layout = res.layout;
      pg.has_layout = true;
      pg.line_count = (res.layout.lines || []).length;
      updateLayoutSummaryUI();
      renderLayoutCanvas();
      renderRecCanvas();
    });

    ["toggle-preprocessed-bg", "toggle-regions", "toggle-lines"].forEach((id) => {
      $(id).addEventListener("change", () => loadPageImageForCanvases());
    });

    $("btn-recognize-page").addEventListener("click", async () => {
      const doc = getActiveDoc();
      const pg = getActivePage();
      if (!doc || !pg) return;
      try {
        showStatus("editor-status-msg", "");
        const job = await apiFetch(
          `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/recognize`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              checkpoint_id: $("rec-checkpoint-select").value || null,
              preprocessing_recipe: $("rec-recipe-select").value || "no_preprocessing",
              layout_config_name: $("layout-config-select").value || null,
            }),
          }
        );
        pollJob(job.job_id);
      } catch (err) {
        showStatus("editor-status-msg", err.message, true);
      }
    });

    $("btn-recognize-line").addEventListener("click", async () => {
      const doc = getActiveDoc();
      const pg = getActivePage();
      if (!doc || !pg || !state.selectedLineId) {
        showStatus("editor-status-msg", "Select a line first.", true);
        return;
      }
      try {
        const job = await apiFetch(
          `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/recognize`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              checkpoint_id: $("rec-checkpoint-select").value || null,
              preprocessing_recipe: $("rec-recipe-select").value || "no_preprocessing",
              line_id: state.selectedLineId,
            }),
          }
        );
        pollJob(job.job_id);
      } catch (err) {
        showStatus("editor-status-msg", err.message, true);
      }
    });

    $("rec-zoom-in").addEventListener("click", () => {
      const t = getRecTransform();
      state.recZoom = Math.min(5.0, t.scale * 1.25);
      renderRecCanvas();
    });
    $("rec-zoom-out").addEventListener("click", () => {
      const t = getRecTransform();
      state.recZoom = Math.max(0.15, t.scale / 1.25);
      renderRecCanvas();
    });
    $("rec-zoom-fit").addEventListener("click", () => {
      state.recZoom = null;
      renderRecCanvas();
    });

    $("rec-canvas").addEventListener("click", async (e) => {
      if (!state.recImage) return;
      const rect = $("rec-canvas").getBoundingClientRect();
      const { scale, ox, oy } = getRecTransform();
      const ix = (e.clientX - rect.left - ox) / scale;
      const iy = (e.clientY - rect.top - oy) / scale;
      const hit = state.lines.find(
        (l) => l.bbox && ix >= l.bbox.x_min && ix <= l.bbox.x_max && iy >= l.bbox.y_min && iy <= l.bbox.y_max
      );
      if (hit) {
        state.selectedLineId = hit.line_id;
        renderRecLinesList();
        renderRecCanvas();
        await populateLineEditor();
      }
    });

    document.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => insertAtCursor($("editor-text-raw"), btn.dataset.insert));
    });

    $("btn-save-correction").addEventListener("click", async () => {
      const doc = getActiveDoc();
      const pg = getActivePage();
      if (!doc || !pg || !state.selectedLineId) {
        showStatus("editor-status-msg", "Select a line to save corrections.", true);
        return;
      }
      try {
        const res = await apiFetch(
          `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines/${encodeURIComponent(state.selectedLineId)}`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text_raw: $("editor-text-raw").value,
              review_status: $("editor-review-status").value,
              actor_id: $("editor-actor-id").value.trim() || "reviewer_01",
              note: $("editor-note").value.trim(),
            }),
          }
        );
        const idx = state.lines.findIndex((l) => l.line_id === state.selectedLineId);
        if (idx >= 0 && res.line) {
          state.lines[idx] = res.line;
        }
        renderRecLinesList();
        await populateLineEditor();
        showStatus("editor-status-msg", "Saved diplomatic correction and updated FTS5 search index.");
      } catch (err) {
        showStatus("editor-status-msg", err.message, true);
      }
    });

    $("search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = $("search-query").value.trim();
      if (!q) return;
      const filters = {};
      if ($("search-profile-filter").value) filters.profile_ids = [$("search-profile-filter").value];
      if ($("search-stream-filter").value) filters.include_streams = [$("search-stream-filter").value];
      if ($("search-min-conf").value !== "") filters.min_confidence = Number($("search-min-conf").value);

      const res = await apiFetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          tier: $("search-tier").value,
          match_mode: $("search-match-mode").value,
          filters,
        }),
      });

      const bannersEl = $("search-banners");
      if (res.banners && res.banners.length > 0) {
        bannersEl.textContent = res.banners.join(" | ");
        bannersEl.classList.remove("hidden");
      } else {
        bannersEl.classList.add("hidden");
      }

      $("search-meta").textContent = `Total hits: ${res.total_hits} (redacted hits: ${res.redacted_hit_count}) · Tier: ${res.search_tier} · Mode: ${res.match_mode}`;
      const resultsEl = $("search-results");
      resultsEl.innerHTML = "";

      if (res.hits.length === 0) {
        resultsEl.innerHTML = '<div class="muted">No matching lines found.</div>';
        return;
      }

      res.hits.forEach((hit) => {
        const card = document.createElement("div");
        card.className = "search-hit-card";
        card.innerHTML = `
          <div class="card-header-row">
            <div>
              <span class="badge">${escapeHtml(hit.profile_id)}</span>
              <span class="badge stream-${escapeHtml(hit.stream)}">${escapeHtml(hit.stream)}</span>
              <strong>${escapeHtml(hit.document_id)}</strong> / ${escapeHtml(hit.page_id)} / ${escapeHtml(hit.line_id)}
            </div>
            <button type="button" class="secondary-btn jump-hit-btn">Jump to Line</button>
          </div>
          <bdi class="hit-text-preview ${hit.reading_direction === "rtl" ? "text-rtl" : "text-ltr"}" dir="${escapeHtml(hit.reading_direction)}">${hit.highlighted_html}</bdi>
          <div class="muted">Source: ${escapeHtml(hit.source_id)} · Status: ${escapeHtml(hit.review_status)} · Matched field: <code>${escapeHtml(hit.matched_field)}</code></div>
        `;
        card.querySelector(".jump-hit-btn").addEventListener("click", async () => {
          await selectDocument(hit.document_id, hit.page_id, hit.line_id);
          switchTab("recognize");
        });
        resultsEl.appendChild(card);
      });
    });

    $("export-doc-select").addEventListener("change", updateExportPrivacyBox);

    document.querySelectorAll(".export-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const docId = $("export-doc-select").value || state.activeDocId;
        if (!docId) return;
        const fmt = btn.dataset.fmt;
        const tier = btn.dataset.tier || "diplomatic";
        const url = `/api/documents/${encodeURIComponent(docId)}/export?format=${encodeURIComponent(fmt)}&text_tier=${encodeURIComponent(tier)}`;
        try {
          const resp = await fetch(url);
          if (!resp.ok) {
            const err = await resp.json();
            throw new Error(err.error || `HTTP ${resp.status}`);
          }
          const text = await resp.text();
          $("export-preview").textContent = text;
          const dl = $("export-download-link");
          dl.href = `${url}&download=true`;
          dl.classList.remove("hidden");
        } catch (err) {
          $("export-preview").textContent = `Export failed: ${err.message}`;
        }
      });
    });
  }

  async function init() {
    bindEvents();
    try {
      await refreshHealth();
      await refreshProfiles();
      await refreshSources();
      await refreshDocuments();
    } catch (err) {
      showGlobalBanner(`Initialization error: ${err.message}`);
    }
  }

  init();
})();
