(() => {
  "use strict";

  const state = {
    pages: [],
    currentPageId: null,
    bundle: null,
    image: null,
    lines: [],
    seedBoxes: [],
    selectedLineId: null,
    selectedSeedIndex: null,
    mode: "draw", // "draw" | "select" | "pan"
    zoom: 1.0,
    panX: 24,
    panY: 24,
    spaceDown: false,
    drag: null,
  };

  const els = {
    pageSelect: document.getElementById("page-select"),
    profileBadges: document.getElementById("profile-badges"),
    licenseBadge: document.getElementById("license-badge"),
    governanceBanner: document.getElementById("governance-banner"),
    roleSelect: document.getElementById("role-select"),
    actorId: document.getElementById("actor-id"),
    modeDraw: document.getElementById("mode-draw"),
    modeSelect: document.getElementById("mode-select"),
    modePan: document.getElementById("mode-pan"),
    zoomOut: document.getElementById("zoom-out"),
    zoomIn: document.getElementById("zoom-in"),
    zoomFit: document.getElementById("zoom-fit"),
    zoomLabel: document.getElementById("zoom-label"),
    btnSeedP03: document.getElementById("btn-seed-p03"),
    btnReload: document.getElementById("btn-reload"),
    canvasWrap: document.getElementById("canvas-wrap"),
    canvas: document.getElementById("page-canvas"),
    lineCount: document.getElementById("line-count"),
    lineList: document.getElementById("line-list"),
    cropPreview: document.getElementById("crop-preview"),
    cropEmptyMsg: document.getElementById("crop-empty-msg"),
    lineForm: document.getElementById("line-form"),
    lineId: document.getElementById("line-id"),
    orderIndex: document.getElementById("order-index"),
    annotationType: document.getElementById("annotation-type"),
    streamKind: document.getElementById("stream-kind"),
    diacriticsStatus: document.getElementById("diacritics-status"),
    reviewStatus: document.getElementById("review-status"),
    bboxXmin: document.getElementById("bbox-xmin"),
    bboxYmin: document.getElementById("bbox-ymin"),
    bboxXmax: document.getElementById("bbox-xmax"),
    bboxYmax: document.getElementById("bbox-ymax"),
    textRaw: document.getElementById("text-raw"),
    uncertaintyNotes: document.getElementById("uncertainty-notes"),
    previewNorm: document.getElementById("preview-norm"),
    previewSearch: document.getElementById("preview-search"),
    statusMsg: document.getElementById("status-msg"),
    btnDeleteLine: document.getElementById("btn-delete-line"),
    reviewerPanel: document.getElementById("reviewer-panel"),
    reviewerComment: document.getElementById("reviewer-comment"),
    btnReviewAccept: document.getElementById("btn-review-accept"),
    btnReviewCorrect: document.getElementById("btn-review-correct"),
    btnReviewReject: document.getElementById("btn-review-reject"),
    auditTrail: document.getElementById("audit-trail"),
  };

  const ctx = els.canvas.getContext("2d");

  function setStatus(msg, isError = false) {
    if (!msg) {
      els.statusMsg.classList.add("hidden");
      els.statusMsg.textContent = "";
      return;
    }
    els.statusMsg.textContent = msg;
    els.statusMsg.className = `status-msg ${isError ? "err" : "ok"}`;
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function setMode(mode) {
    state.mode = mode;
    els.modeDraw.classList.toggle("active", mode === "draw");
    els.modeSelect.classList.toggle("active", mode === "select");
    els.modePan.classList.toggle("active", mode === "pan");
    els.canvas.style.cursor = mode === "pan" ? "grab" : mode === "draw" ? "crosshair" : "default";
  }

  function resizeCanvas() {
    const rect = els.canvasWrap.getBoundingClientRect();
    els.canvas.width = Math.max(200, Math.floor(rect.width));
    els.canvas.height = Math.max(200, Math.floor(rect.height));
    drawCanvas();
  }

  function fitImage() {
    if (!state.image) return;
    const pad = 32;
    const zx = (els.canvas.width - pad) / state.image.width;
    const zy = (els.canvas.height - pad) / state.image.height;
    state.zoom = Math.max(0.15, Math.min(4.0, Math.min(zx, zy)));
    state.panX = Math.floor((els.canvas.width - state.image.width * state.zoom) / 2);
    state.panY = Math.floor((els.canvas.height - state.image.height * state.zoom) / 2);
    updateZoomLabel();
    drawCanvas();
  }

  function updateZoomLabel() {
    els.zoomLabel.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function screenToImage(sx, sy) {
    return {
      x: (sx - state.panX) / state.zoom,
      y: (sy - state.panY) / state.zoom,
    };
  }

  function boxColor(line) {
    if (line.review_status === "accepted") return "#22c55e";
    if (line.review_status === "corrected") return "#14b8a6";
    if (line.review_status === "rejected") return "#ef4444";
    return "#3b82f6";
  }

  function getHandles(b) {
    const mx = (b.x_min + b.x_max) / 2;
    const my = (b.y_min + b.y_max) / 2;
    return [
      { id: "nw", x: b.x_min, y: b.y_min },
      { id: "n", x: mx, y: b.y_min },
      { id: "ne", x: b.x_max, y: b.y_min },
      { id: "e", x: b.x_max, y: my },
      { id: "se", x: b.x_max, y: b.y_max },
      { id: "s", x: mx, y: b.y_max },
      { id: "sw", x: b.x_min, y: b.y_max },
      { id: "w", x: b.x_min, y: my },
    ];
  }

  function drawCanvas() {
    ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
    if (!state.image) return;

    ctx.save();
    ctx.translate(state.panX, state.panY);
    ctx.scale(state.zoom, state.zoom);
    ctx.drawImage(state.image, 0, 0);

    // Draw untranscribed P03 seed suggestions with dashed amber lines.
    state.seedBoxes.forEach((seed, idx) => {
      const b = seed.bbox;
      ctx.save();
      ctx.setLineDash([6 / state.zoom, 4 / state.zoom]);
      ctx.strokeStyle = state.selectedSeedIndex === idx ? "#facc15" : "#f59e0b";
      ctx.lineWidth = 2 / state.zoom;
      ctx.strokeRect(b.x_min, b.y_min, b.x_max - b.x_min, b.y_max - b.y_min);
      ctx.restore();
    });

    // Draw saved annotation lines.
    state.lines.forEach((line) => {
      const b = line.bbox;
      const isSel = line.line_id === state.selectedLineId;
      ctx.strokeStyle = isSel ? "#facc15" : boxColor(line);
      ctx.lineWidth = (isSel ? 3 : 2) / state.zoom;
      ctx.strokeRect(b.x_min, b.y_min, b.x_max - b.x_min, b.y_max - b.y_min);

      ctx.fillStyle = isSel ? "#facc15" : boxColor(line);
      const fontSize = Math.max(11, Math.round(13 / state.zoom));
      ctx.font = `bold ${fontSize}px sans-serif`;
      ctx.fillText(`#${line.order_index} ${line.line_id}`, b.x_min + 2 / state.zoom, Math.max(fontSize, b.y_min - 3 / state.zoom));

      if (isSel) {
        const hs = 6 / state.zoom;
        ctx.fillStyle = "#facc15";
        getHandles(b).forEach((h) => {
          ctx.fillRect(h.x - hs / 2, h.y - hs / 2, hs, hs);
        });
      }
    });

    if (state.drag && state.drag.kind === "draw") {
      const d = state.drag;
      const x = Math.min(d.startX, d.curX);
      const y = Math.min(d.startY, d.curY);
      const w = Math.abs(d.curX - d.startX);
      const h = Math.abs(d.curY - d.startY);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2 / state.zoom;
      ctx.strokeRect(x, y, w, h);
    }

    ctx.restore();
  }

  function refreshCropPreview() {
    const x0 = parseInt(els.bboxXmin.value, 10);
    const y0 = parseInt(els.bboxYmin.value, 10);
    const x1 = parseInt(els.bboxXmax.value, 10);
    const y1 = parseInt(els.bboxYmax.value, 10);
    if (!state.currentPageId || [x0, y0, x1, y1].some(Number.isNaN) || x1 <= x0 || y1 <= y0) {
      els.cropPreview.classList.add("hidden");
      els.cropEmptyMsg.classList.remove("hidden");
      return;
    }
    const url = `/api/pages/${encodeURIComponent(state.currentPageId)}/crop.png?x_min=${x0}&y_min=${y0}&x_max=${x1}&y_max=${y1}&t=${Date.now()}`;
    els.cropPreview.src = url;
    els.cropPreview.classList.remove("hidden");
    els.cropEmptyMsg.classList.add("hidden");
  }

  function populateFormFromBbox(bbox, meta = {}) {
    els.lineId.value = meta.line_id || "";
    els.orderIndex.value = meta.order_index !== undefined ? meta.order_index : state.lines.length;
    els.annotationType.value = meta.annotation_type || "text_line";
    els.streamKind.value = meta.stream || "primary";
    els.diacriticsStatus.value = meta.diacritics_status || "absent";
    els.reviewStatus.value = meta.review_status || "pending_review";
    els.bboxXmin.value = bbox.x_min;
    els.bboxYmin.value = bbox.y_min;
    els.bboxXmax.value = bbox.x_max;
    els.bboxYmax.value = bbox.y_max;
    els.textRaw.value = meta.text_raw !== undefined ? meta.text_raw : "";
    els.uncertaintyNotes.value = meta.uncertainty_notes || "";
    els.previewNorm.textContent = meta.text_normalized || "";
    els.previewSearch.textContent = meta.text_search || "";
    renderAuditTrail(meta.audit_trail || []);
    refreshCropPreview();
  }

  function renderAuditTrail(events) {
    if (!events || events.length === 0) {
      els.auditTrail.textContent = "No saved events for this line yet.";
      return;
    }
    els.auditTrail.innerHTML = "";
    events.forEach((ev) => {
      const div = document.createElement("div");
      div.className = "audit-entry";
      div.innerHTML = `<div><strong>${ev.action.toUpperCase()}</strong> by <code>${ev.actor_id}</code> (${ev.actor_role}) → <code>${ev.new_review_status}</code></div>`
        + `<div class="muted">${ev.timestamp_utc}${ev.comment ? " — " + ev.comment : ""}</div>`;
      els.auditTrail.appendChild(div);
    });
  }

  function renderLineList() {
    els.lineCount.textContent = String(state.lines.length);
    els.lineList.innerHTML = "";
    state.lines.forEach((ln) => {
      const row = document.createElement("div");
      row.className = `line-item ${ln.line_id === state.selectedLineId ? "selected" : ""}`;
      const snippet = ln.text_raw ? ln.text_raw.slice(0, 28) : `[${ln.annotation_type}]`;
      row.innerHTML = `<span>#${ln.order_index} ${ln.line_id}</span><span dir="auto">${snippet}</span><span class="badge">${ln.review_status}</span>`;
      row.addEventListener("click", () => selectSavedLine(ln.line_id));
      els.lineList.appendChild(row);
    });
  }

  function selectSavedLine(lineId) {
    state.selectedLineId = lineId;
    state.selectedSeedIndex = null;
    const found = state.lines.find((l) => l.line_id === lineId);
    if (found) {
      populateFormFromBbox(found.bbox, found);
    }
    renderLineList();
    drawCanvas();
  }

  function applyBundle(bundle) {
    state.bundle = bundle;
    state.lines = bundle.document.lines || [];
    state.seedBoxes = bundle.seed_boxes || [];
    const prof = bundle.profile;
    const gov = bundle.source_governance;

    els.profileBadges.innerHTML = "";
    [
      prof.profile_id,
      `${prof.language_code}/${prof.script_code}`,
      prof.reading_direction.toUpperCase(),
      prof.recognition_task,
      bundle.document.handwriting_style || prof.text_modality,
    ].forEach((txt) => {
      const span = document.createElement("span");
      span.className = "badge";
      span.textContent = txt;
      els.profileBadges.appendChild(span);
    });

    els.licenseBadge.textContent = `License: ${gov.license_status}`;
    els.licenseBadge.className = `badge ${gov.license_status}`;

    const bannerNotes = [];
    if (!gov.training_eligible) {
      bannerNotes.push(`Training Excluded (${gov.training_block_reasons.join(", ")})`);
    }
    if (gov.warnings && gov.warnings.length > 0) {
      bannerNotes.push(...gov.warnings);
    }
    if (bannerNotes.length > 0) {
      els.governanceBanner.textContent = bannerNotes.join(" | ");
      els.governanceBanner.classList.remove("hidden");
    } else {
      els.governanceBanner.classList.add("hidden");
    }

    els.textRaw.dir = prof.reading_direction === "rtl" ? "rtl" : "ltr";
    renderLineList();
    if (state.selectedLineId && state.lines.some((l) => l.line_id === state.selectedLineId)) {
      selectSavedLine(state.selectedLineId);
    } else if (state.lines.length > 0) {
      selectSavedLine(state.lines[0].line_id);
    } else {
      state.selectedLineId = null;
      els.cropPreview.classList.add("hidden");
      els.cropEmptyMsg.classList.remove("hidden");
      renderAuditTrail([]);
      drawCanvas();
    }
  }

  async function loadPage(pageId) {
    state.currentPageId = pageId;
    state.selectedLineId = null;
    setStatus("");
    const bundle = await apiJson(`/api/pages/${encodeURIComponent(pageId)}`);
    const img = new Image();
    img.onload = () => {
      state.image = img;
      applyBundle(bundle);
      fitImage();
    };
    img.src = `/api/pages/${encodeURIComponent(pageId)}/image.png?t=${Date.now()}`;
  }

  async function init() {
    const res = await apiJson("/api/pages");
    state.pages = res.pages || [];
    els.pageSelect.innerHTML = "";
    state.pages.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.page_id;
      opt.textContent = `${p.page_id} [${p.profile_id}] (${p.line_count} lines)`;
      els.pageSelect.appendChild(opt);
    });
    resizeCanvas();
    if (state.pages.length > 0) {
      await loadPage(state.pages[0].page_id);
    }
  }

  // Event bindings
  window.addEventListener("resize", resizeCanvas);
  window.addEventListener("keydown", (e) => { if (e.code === "Space" && document.activeElement !== els.textRaw) { state.spaceDown = true; } });
  window.addEventListener("keyup", (e) => { if (e.code === "Space") { state.spaceDown = false; } });

  els.pageSelect.addEventListener("change", () => loadPage(els.pageSelect.value));
  els.roleSelect.addEventListener("change", () => {
    const isRev = els.roleSelect.value === "reviewer";
    els.reviewerPanel.classList.toggle("hidden", !isRev);
    if (isRev && els.actorId.value === "annotator_01") {
      els.actorId.value = "reviewer_01";
    } else if (!isRev && els.actorId.value === "reviewer_01") {
      els.actorId.value = "annotator_01";
    }
  });

  els.modeDraw.addEventListener("click", () => setMode("draw"));
  els.modeSelect.addEventListener("click", () => setMode("select"));
  els.modePan.addEventListener("click", () => setMode("pan"));

  els.zoomIn.addEventListener("click", () => { state.zoom = Math.min(8.0, state.zoom * 1.25); updateZoomLabel(); drawCanvas(); });
  els.zoomOut.addEventListener("click", () => { state.zoom = Math.max(0.15, state.zoom / 1.25); updateZoomLabel(); drawCanvas(); });
  els.zoomFit.addEventListener("click", fitImage);

  els.canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = els.canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const before = screenToImage(sx, sy);
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    state.zoom = Math.max(0.15, Math.min(8.0, state.zoom * factor));
    state.panX = sx - before.x * state.zoom;
    state.panY = sy - before.y * state.zoom;
    updateZoomLabel();
    drawCanvas();
  }, { passive: false });

  els.canvas.addEventListener("mousedown", (e) => {
    if (!state.image) return;
    const rect = els.canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const pt = screenToImage(sx, sy);

    if (state.mode === "pan" || state.spaceDown || e.button === 1) {
      state.drag = { kind: "pan", startSx: sx, startSy: sy, origPanX: state.panX, origPanY: state.panY };
      return;
    }

    if (state.mode === "select") {
      const sel = state.lines.find((l) => l.line_id === state.selectedLineId);
      if (sel) {
        const tol = 10 / state.zoom;
        const h = getHandles(sel.bbox).find((item) => Math.abs(item.x - pt.x) <= tol && Math.abs(item.y - pt.y) <= tol);
        if (h) {
          state.drag = { kind: "resize", handle: h.id, line: sel, orig: { ...sel.bbox } };
          return;
        }
      }
      const hit = [...state.lines].reverse().find((l) => (
        pt.x >= l.bbox.x_min && pt.x <= l.bbox.x_max && pt.y >= l.bbox.y_min && pt.y <= l.bbox.y_max
      ));
      if (hit) {
        selectSavedLine(hit.line_id);
        state.drag = { kind: "move", line: hit, startX: pt.x, startY: pt.y, orig: { ...hit.bbox } };
        return;
      }
      const seedIdx = state.seedBoxes.findIndex((s) => (
        pt.x >= s.bbox.x_min && pt.x <= s.bbox.x_max && pt.y >= s.bbox.y_min && pt.y <= s.bbox.y_max
      ));
      if (seedIdx >= 0) {
        state.selectedLineId = null;
        state.selectedSeedIndex = seedIdx;
        populateFormFromBbox(state.seedBoxes[seedIdx].bbox, {
          line_id: state.seedBoxes[seedIdx].line_id,
          order_index: state.seedBoxes[seedIdx].order_index,
          stream: state.seedBoxes[seedIdx].stream,
        });
        drawCanvas();
      }
      return;
    }

    // Draw mode
    const cx = Math.max(0, Math.min(state.image.width, pt.x));
    const cy = Math.max(0, Math.min(state.image.height, pt.y));
    state.drag = { kind: "draw", startX: cx, startY: cy, curX: cx, curY: cy };
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.drag || !state.image) return;
    const rect = els.canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const pt = screenToImage(sx, sy);

    if (state.drag.kind === "pan") {
      state.panX = state.drag.origPanX + (sx - state.drag.startSx);
      state.panY = state.drag.origPanY + (sy - state.drag.startSy);
      drawCanvas();
    } else if (state.drag.kind === "draw") {
      state.drag.curX = Math.max(0, Math.min(state.image.width, pt.x));
      state.drag.curY = Math.max(0, Math.min(state.image.height, pt.y));
      drawCanvas();
    } else if (state.drag.kind === "move") {
      const o = state.drag.orig;
      const w = o.x_max - o.x_min;
      const h = o.y_max - o.y_min;
      const nx0 = Math.max(0, Math.min(state.image.width - w, Math.round(o.x_min + (pt.x - state.drag.startX))));
      const ny0 = Math.max(0, Math.min(state.image.height - h, Math.round(o.y_min + (pt.y - state.drag.startY))));
      state.drag.line.bbox = { x_min: nx0, y_min: ny0, x_max: nx0 + w, y_max: ny0 + h, coordinate_frame: "original_page" };
      populateFormFromBbox(state.drag.line.bbox, state.drag.line);
      drawCanvas();
    } else if (state.drag.kind === "resize") {
      const o = { ...state.drag.orig };
      const px = Math.max(0, Math.min(state.image.width, Math.round(pt.x)));
      const py = Math.max(0, Math.min(state.image.height, Math.round(pt.y)));
      const hid = state.drag.handle;
      if (hid.includes("w")) o.x_min = Math.min(o.x_max - 4, px);
      if (hid.includes("e")) o.x_max = Math.max(o.x_min + 4, px);
      if (hid.includes("n")) o.y_min = Math.min(o.y_max - 4, py);
      if (hid.includes("s")) o.y_max = Math.max(o.y_min + 4, py);
      state.drag.line.bbox = o;
      populateFormFromBbox(o, state.drag.line);
      drawCanvas();
    }
  });

  window.addEventListener("mouseup", () => {
    if (!state.drag) return;
    const d = state.drag;
    state.drag = null;
    if (d.kind === "draw") {
      const x0 = Math.round(Math.min(d.startX, d.curX));
      const y0 = Math.round(Math.min(d.startY, d.curY));
      const x1 = Math.round(Math.max(d.startX, d.curX));
      const y1 = Math.round(Math.max(d.startY, d.curY));
      if (x1 - x0 >= 6 && y1 - y0 >= 6) {
        state.selectedLineId = null;
        populateFormFromBbox({ x_min: x0, y_min: y0, x_max: x1, y_max: y1, coordinate_frame: "original_page" });
        els.textRaw.focus();
      }
      drawCanvas();
    }
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ins = btn.getAttribute("data-insert") || "";
      const ta = els.textRaw;
      const start = ta.selectionStart || 0;
      const end = ta.selectionEnd || 0;
      ta.value = ta.value.slice(0, start) + ins + ta.value.slice(end);
      ta.focus();
      ta.selectionStart = ta.selectionEnd = start + ins.length;
    });
  });

  [els.bboxXmin, els.bboxYmin, els.bboxXmax, els.bboxYmax].forEach((inp) => {
    inp.addEventListener("change", refreshCropPreview);
  });

  els.lineForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentPageId) return;
    try {
      const payload = {
        line_id: els.lineId.value.trim() || null,
        order_index: parseInt(els.orderIndex.value, 10),
        annotation_type: els.annotationType.value,
        stream: els.streamKind.value,
        diacritics_status: els.diacriticsStatus.value,
        bbox: {
          x_min: parseInt(els.bboxXmin.value, 10),
          y_min: parseInt(els.bboxYmin.value, 10),
          x_max: parseInt(els.bboxXmax.value, 10),
          y_max: parseInt(els.bboxYmax.value, 10),
          coordinate_frame: "original_page",
        },
        text_raw: els.textRaw.value,
        uncertainty_notes: els.uncertaintyNotes.value,
        annotator_id: els.actorId.value.trim(),
      };
      const bundle = await apiJson(`/api/pages/${encodeURIComponent(state.currentPageId)}/lines`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.selectedLineId = els.lineId.value.trim() || (bundle.document.lines.slice(-1)[0] || {}).line_id || null;
      applyBundle(bundle);
      setStatus("Saved line annotation and verified schema.");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  els.btnDeleteLine.addEventListener("click", async () => {
    if (!state.currentPageId || !state.selectedLineId) return;
    try {
      const actor = encodeURIComponent(els.actorId.value.trim() || "annotator");
      const bundle = await apiJson(
        `/api/pages/${encodeURIComponent(state.currentPageId)}/lines/${encodeURIComponent(state.selectedLineId)}?actor_id=${actor}`,
        { method: "DELETE" },
      );
      state.selectedLineId = null;
      applyBundle(bundle);
      setStatus("Deleted line annotation.");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  async function sendReview(action) {
    if (!state.currentPageId || !state.selectedLineId) return;
    try {
      const body = {
        reviewer_id: els.actorId.value.trim(),
        action,
        comment: els.reviewerComment.value,
      };
      if (action === "correct") {
        body.corrected_text_raw = els.textRaw.value;
        body.corrected_bbox = {
          x_min: parseInt(els.bboxXmin.value, 10),
          y_min: parseInt(els.bboxYmin.value, 10),
          x_max: parseInt(els.bboxXmax.value, 10),
          y_max: parseInt(els.bboxYmax.value, 10),
        };
      }
      const bundle = await apiJson(
        `/api/pages/${encodeURIComponent(state.currentPageId)}/lines/${encodeURIComponent(state.selectedLineId)}/review`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
      applyBundle(bundle);
      setStatus(`Review action '${action}' recorded in audit trail.`);
    } catch (err) {
      setStatus(err.message, true);
    }
  }

  els.btnReviewAccept.addEventListener("click", () => sendReview("accept"));
  els.btnReviewCorrect.addEventListener("click", () => sendReview("correct"));
  els.btnReviewReject.addEventListener("click", () => sendReview("reject"));

  els.btnSeedP03.addEventListener("click", async () => {
    if (!state.currentPageId) return;
    try {
      const res = await apiJson(`/api/pages/${encodeURIComponent(state.currentPageId)}/seed-p03`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      state.seedBoxes = res.seed_boxes || [];
      drawCanvas();
      setStatus(`Seeded ${state.seedBoxes.length} P03 candidate boxes (switch to Select / Adjust to click & transcribe).`);
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  els.btnReload.addEventListener("click", async () => {
    if (!state.currentPageId) return;
    try {
      const bundle = await apiJson(`/api/pages/${encodeURIComponent(state.currentPageId)}/reload`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      applyBundle(bundle);
      setStatus("Reloaded and verified JSON from disk.");
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  init().catch((err) => setStatus(`Initialization error: ${err.message}`, true));
})();
