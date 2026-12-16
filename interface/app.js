(() => {
  "use strict";

  const PROFILE_LABELS = {
    tr_latin_print: { title: "Türkçe (Basılı)", sub: "Latin · Soldan Sağa" },
    ottoman_print: { title: "Osmanlıca (Matbu)", sub: "Matbu · Sağdan Sola" },
    ottoman_handwritten: { title: "Osmanlıca (El Yazısı)", sub: "El Yazısı · Sağdan Sola" },
    ar_modern_print: { title: "Modern Arapça", sub: "Basılı · Sağdan Sola" },
    ar_historical_print: { title: "Tarihî Arapça (Basılı)", sub: "Eski Baskı · Sağdan Sola" },
    ar_handwritten: { title: "Tarihî Arapça (El Yazısı)", sub: "El Yazısı · Sağdan Sola" },
    quran_mushaf_future: { title: "Kur'an / Mushaf", sub: "Yakında" },
  };

  const state = {
    profiles: [],
    sources: [],
    selectedProfileId: "tr_latin_print",
    activeDoc: null,
    activePageIndex: 0,
    extractionMethod: "crnn_ocr",
    lines: [],
    selectedLineId: null,
    editingLineId: null,
    filterQuery: "",
    pageImage: null,
    zoom: null,
    panX: 0,
    panY: 0,
    isDragging: false,
    dragMoved: false,
    dragX: 0,
    dragY: 0,
    pollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function translateErrorToTurkish(errMsg, errorCode = "") {
    const msg = String(errMsg || "");
    const lower = msg.toLowerCase();
    if (errorCode === "checkpoint_unavailable" || lower.includes("no crnn checkpoint")) {
      return "Seçilen yazı modeli için henüz eğitilmiş model dosyası bulunamadı.";
    }
    if (errorCode === "profile_locked" || lower.includes("locked")) {
      return "Bu profil henüz kullanıma açılmamıştır.";
    }
    if (errorCode === "governance_blocked" || lower.includes("restricted")) {
      return "Seçilen kaynak izin politikası nedeniyle kullanılamıyor.";
    }
    if (errorCode === "payload_too_large" || lower.includes("exceeds maximum") || lower.includes("limit")) {
      return "Yüklenen dosya boyutu izin verilen sınırı aşıyor.";
    }
    if (lower.includes("encrypted") || lower.includes("password")) {
      return "Şifreli PDF dosyaları okunamaz. Lütfen şifresiz bir PDF yükleyin.";
    }
    if (lower.includes("unsupported") || lower.includes("corrupt") || lower.includes("empty") || lower.includes("extension") || lower.includes("header")) {
      return "Desteklenmeyen veya bozuk dosya. Lütfen geçerli bir PNG, JPG, TIFF veya PDF yükleyin.";
    }
    if (lower.includes("cannot be empty")) {
      return "Satır metni boş bırakılamaz.";
    }
    return "İşlem sırasında bir hata oluştu. Lütfen dosyayı kontrol edip tekrar deneyin.";
  }

  function translateJobProgress(job) {
    const p = String(job.progress_message || "").toLowerCase();
    if (job.status === "queued") return "Okuma işlemi sıraya alındı...";
    if (p.includes("loading")) return "Model hazırlanıyor...";
    if (p.includes("segmenting")) return "Sayfadaki satırlar tespit ediliyor...";
    if (p.includes("recognizing") || p.includes("running crnn")) return "Metin okunuyor...";
    if (p.includes("indexing")) return "Sonuçlar düzenleniyor...";
    if (job.status === "succeeded") return "Okuma tamamlandı.";
    return "İşleniyor...";
  }

  function setStatus(msg, kind = "info") {
    const bar = $("status-bar");
    if (!msg) {
      bar.classList.add("hidden");
      bar.textContent = "";
      return;
    }
    bar.textContent = msg;
    bar.className = `status-bar ${kind}`;
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const ctype = resp.headers.get("Content-Type") || "";
    if (ctype.includes("application/json")) {
      const data = await resp.json();
      if (!resp.ok) {
        const err = new Error(translateErrorToTurkish(data.error, data.error_code));
        err.code = data.error_code;
        throw err;
      }
      return data;
    }
    if (!resp.ok) {
      throw new Error("Sunucuya bağlanılamadı. Lütfen tekrar deneyin.");
    }
    return resp.text();
  }

  // Theme toggle (light by default)
  function initTheme() {
    const saved = localStorage.getItem("miras_theme") || "light";
    applyTheme(saved);
    $("btn-theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("miras_theme", next);
    });
  }

  function applyTheme(theme) {
    if (theme === "dark") {
      document.documentElement.dataset.theme = "dark";
      $("btn-theme-toggle").textContent = "Açık Tema";
    } else {
      delete document.documentElement.dataset.theme;
      $("btn-theme-toggle").textContent = "Koyu Tema";
    }
  }

  function getDefaultSourceForProfile(profileId) {
    const matching = state.sources.filter((s) => s.profile_id === profileId && s.eligible_for_upload);
    const openMatch = matching.find((s) => !s.is_non_public);
    if (openMatch) return openMatch.source_id;
    if (matching.length > 0) return matching[0].source_id;
    const anyOpen = state.sources.find((s) => s.eligible_for_upload && !s.is_non_public);
    return anyOpen ? anyOpen.source_id : "";
  }

  function renderModelSelector() {
    const grid = $("model-selector");
    grid.innerHTML = "";

    const activeProfiles = state.profiles.filter((p) => p.eligible_for_general_training);
    const lockedProfiles = state.profiles.filter((p) => !p.eligible_for_general_training);

    if (!activeProfiles.some((p) => p.profile_id === state.selectedProfileId) && activeProfiles.length > 0) {
      state.selectedProfileId = activeProfiles[0].profile_id;
    }

    [...activeProfiles, ...lockedProfiles].forEach((p) => {
      const meta = PROFILE_LABELS[p.profile_id] || { title: p.profile_id, sub: "" };
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-pill";
      const isLocked = !p.eligible_for_general_training;
      if (isLocked) {
        btn.disabled = true;
      } else if (p.profile_id === state.selectedProfileId) {
        btn.classList.add("selected");
      }
      btn.innerHTML = `
        <span class="model-pill-title">${escapeHtml(meta.title)}</span>
        <span class="model-pill-sub">${escapeHtml(meta.sub)}</span>
      `;
      if (!isLocked) {
        btn.addEventListener("click", () => {
          state.selectedProfileId = p.profile_id;
          renderModelSelector();
        });
      }
      grid.appendChild(btn);
    });

    const chosen = state.profiles.find((p) => p.profile_id === state.selectedProfileId);
    const meta = PROFILE_LABELS[state.selectedProfileId] || { title: state.selectedProfileId };
    const noteEl = $("model-note");
    if (!chosen) {
      noteEl.textContent = "";
    } else if (chosen.availability_status === "no_checkpoint_available") {
      noteEl.textContent = `Seçili model: ${meta.title} · Bu profil için yüklü model dosyası yok.`;
    } else if (chosen.status_badge === "real_data_approved") {
      noteEl.textContent = `Seçili model: ${meta.title} · Onaylı model`;
    } else {
      const ckpt = (chosen.checkpoints || []).find((c) => c.checkpoint_id === chosen.default_checkpoint_id);
      if (ckpt && typeof ckpt.best_val_cer === "number" && (ckpt.run_name || "").includes("v2")) {
        const cerPct = (ckpt.best_val_cer * 100).toFixed(1);
        noteEl.textContent = `Seçili model: ${meta.title} · Çoklu-Font v2 Modeli (Doğrulama Hata Oranı CER: %${cerPct})`;
      } else {
        noteEl.textContent = `Seçili model: ${meta.title} · Deneysel doğrulama modeli`;
      }
    }
  }

  async function initData() {
    const [h, pData, sData] = await Promise.all([
      apiFetch("/api/health"),
      apiFetch("/api/profiles"),
      apiFetch("/api/sources"),
    ]);

    const pill = $("health-pill");
    pill.textContent = h.device === "cuda" ? "Sistem Hazır · Hızlı Okuma (GPU)" : "Sistem Hazır (CPU)";
    pill.className = "pill pill-ok";

    state.profiles = pData.profiles || [];
    state.sources = sData.sources || [];
    renderModelSelector();
  }

  async function runRecognitionForPage(docId, pageId, extractionMode = "ocr") {
    setStatus(
      extractionMode === "native_text"
        ? "Gömülü PDF metin katmanı çıkarılıyor..."
        : "Okuma işlemi başlatılıyor...",
      "info"
    );
    const job = await apiFetch(
      `/api/documents/${encodeURIComponent(docId)}/pages/${encodeURIComponent(pageId)}/recognize`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preprocessing_recipe: "no_preprocessing",
          extraction_mode: extractionMode,
        }),
      }
    );

    if (state.pollTimer) clearInterval(state.pollTimer);
    return new Promise((resolve, reject) => {
      state.pollTimer = setInterval(async () => {
        try {
          const j = await apiFetch(`/api/jobs/${encodeURIComponent(job.job_id)}`);
          setStatus(translateJobProgress(j), j.status === "failed" ? "err" : "info");
          if (j.status === "succeeded") {
            clearInterval(state.pollTimer);
            state.pollTimer = null;
            resolve(j.result);
          } else if (j.status === "failed") {
            clearInterval(state.pollTimer);
            state.pollTimer = null;
            reject(new Error(translateErrorToTurkish(j.error, j.error_type === "ApiCheckpointUnavailableError" ? "checkpoint_unavailable" : "")));
          }
        } catch (err) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          reject(err);
        }
      }, 400);
    });
  }

  async function loadPageResult(doc, pageIndex) {
    state.activeDoc = doc;
    state.activePageIndex = pageIndex;
    const pg = doc.pages[pageIndex];
    if (!pg) return;

    $("result-section").classList.remove("hidden");
    $("result-doc-title").textContent = doc.original_filename;

    const nav = $("pdf-page-nav");
    if (doc.total_page_count > 1) {
      nav.classList.remove("hidden");
      $("page-indicator").textContent = `Sayfa ${pageIndex + 1} / ${doc.total_page_count}`;
      $("btn-prev-page").disabled = pageIndex <= 0;
      $("btn-next-page").disabled = pageIndex >= doc.total_page_count - 1;
    } else {
      nav.classList.add("hidden");
    }

    $("btn-download-txt").href = `/api/documents/${encodeURIComponent(doc.document_id)}/export?format=txt&text_tier=diplomatic&download=true`;

    // Load page image
    const imgUrl = `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/image.png`;
    state.pageImage = await new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = imgUrl;
    });
    state.zoom = null;
    state.panX = 0;
    state.panY = 0;

    // Fetch recognized lines; if this page wasn't recognized yet, recognize it now
    let lRes = await apiFetch(
      `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines`
    );
    if (!lRes.lines || lRes.lines.length === 0) {
      await runRecognitionForPage(doc.document_id, pg.page_id, "ocr");
      lRes = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines`
      );
    }

    const modeBar = $("extraction-mode-bar");
    const hasNativeLayer = pg.source_mode === "native_text" || pg.source_mode === "mixed";
    modeBar.classList.toggle("hidden", !hasNativeLayer);
    state.extractionMethod = lRes.extraction_method || "crnn_ocr";
    $("btn-mode-ocr").classList.toggle("active", state.extractionMethod !== "native_pdf_text");
    $("btn-mode-native").classList.toggle("active", state.extractionMethod === "native_pdf_text");

    state.lines = lRes.lines || [];
    state.selectedLineId = state.lines[0]?.line_id || null;
    state.editingLineId = null;

    renderMetrics();
    renderFullText();
    renderLinesList();
    renderCanvas();
    setStatus("Okuma tamamlandı.", "ok");
    setTimeout(() => setStatus("", "info"), 3000);
  }

  function confClass(conf) {
    if (conf === null || conf === undefined) return "pill-neutral";
    if (conf >= 0.8) return "conf-high";
    if (conf >= 0.5) return "conf-mid";
    return "conf-low";
  }

  function looksLikeScriptMismatchRtl(line) {
    if (!line || line.reading_direction !== "rtl") return false;
    if (state.extractionMethod === "native_pdf_text") return false;
    if (line.review_status === "corrected") return false;
    const raw = String(line.text_raw || "").replace(/\s+/g, "");
    if (!raw) return false;
    const conf = typeof line.confidence === "number" ? line.confidence : 1.0;
    let arabicLetters = 0;
    let numericOrSymbol = 0;
    for (const ch of raw) {
      if (/[\u0621-\u064A\u0671-\u06D3\u06EE-\u06FF\u067E\u0686\u0698\u06AF\u06AD\u06C0\u06C1\u06BE\u06CC\u06A9]/.test(ch)) {
        arabicLetters += 1;
      } else if (/[0-9\u0660-\u0669\u06F0-\u06F9\[\]\(\)\/\-–—_:]/.test(ch)) {
        numericOrSymbol += 1;
      }
    }
    const arabRatio = arabicLetters / raw.length;
    const symRatio = numericOrSymbol / raw.length;
    return (conf < 0.75 && symRatio >= 0.35) || (conf < 0.80 && arabRatio < 0.45);
  }

  function renderMetrics() {
    const count = state.lines.length;
    $("line-count-pill").textContent = `${count} Satır Okundu`;

    const validConfs = state.lines
      .map((l) => l.confidence)
      .filter((c) => typeof c === "number" && !Number.isNaN(c));

    const avgPill = $("avg-confidence-pill");
    if (state.extractionMethod === "native_pdf_text") {
      avgPill.textContent = "Gömülü PDF Metni (OCR Değil)";
      avgPill.className = "pill pill-neutral";
    } else if (validConfs.length === 0) {
      avgPill.textContent = "Ortalama Tahmin Güveni: -";
      avgPill.className = "pill pill-neutral";
    } else {
      const avg = validConfs.reduce((a, b) => a + b, 0) / validConfs.length;
      const pct = Math.round(avg * 100);
      avgPill.textContent = `Ortalama Tahmin Güveni: %${pct}`;
      avgPill.className = `pill ${confClass(avg)}`;
    }
  }

  function renderFullText() {
    const box = $("full-text-output");
    if (state.lines.length === 0) {
      box.className = "full-text-box";
      box.textContent = "Bu sayfada okunabilir metin satırı bulunamadı.";
      return;
    }
    const dir = state.activeDoc?.reading_direction || "ltr";
    box.setAttribute("dir", dir);
    box.className = `full-text-box ${dir === "rtl" ? "text-rtl" : "text-ltr"}`;
    box.textContent = state.lines.map((l) => l.text_raw).join("\n");
  }

  function highlightMatchesHtml(text, query) {
    if (!query) return escapeHtml(text);
    const lowerText = text.toLowerCase();
    const lowerQ = query.toLowerCase();
    let out = "";
    let cursor = 0;
    while (cursor < text.length) {
      const idx = lowerText.indexOf(lowerQ, cursor);
      if (idx < 0) {
        out += escapeHtml(text.slice(cursor));
        break;
      }
      out += escapeHtml(text.slice(cursor, idx));
      out += `<mark class="miras-hit">${escapeHtml(text.slice(idx, idx + query.length))}</mark>`;
      cursor = idx + query.length;
    }
    return out;
  }

  function renderLinesList() {
    const listEl = $("lines-list");
    listEl.innerHTML = "";

    const q = state.filterQuery.trim();
    const visibleLines = q
      ? state.lines.filter((l) => l.text_raw.toLowerCase().includes(q.toLowerCase()))
      : state.lines;

    if (visibleLines.length === 0) {
      listEl.innerHTML = `<div class="model-note">${q ? "Aramanızla eşleşen satır bulunamadı." : "Okunan satır yok."}</div>`;
      return;
    }

    const doc = state.activeDoc;
    const pg = doc?.pages[state.activePageIndex];

    visibleLines.forEach((ln) => {
      const card = document.createElement("div");
      card.className = `line-card ${ln.line_id === state.selectedLineId ? "selected" : ""}`;
      const hasConf = typeof ln.confidence === "number";
      const pct = hasConf ? Math.round(ln.confidence * 100) : null;
      const cls = confClass(ln.confidence);
      const confBadge = state.extractionMethod === "native_pdf_text"
        ? `<span class="pill pill-neutral">Gömülü PDF Metni</span>`
        : hasConf
          ? `<span class="pill ${cls}">Tahmin Güveni: %${pct}</span>
             <span class="conf-bar-wrap"><span class="conf-bar-fill ${cls}" style="width:${pct}%"></span></span>`
          : `<span class="pill pill-neutral">Güven: Belirsiz</span>`;

      const dirClass = ln.reading_direction === "rtl" ? "text-rtl" : "text-ltr";
      const isEditing = state.editingLineId === ln.line_id;
      const scriptMismatchBadge = looksLikeScriptMismatchRtl(ln)
        ? `<span class="pill conf-mid" title="Bu satır seçili Arap/Osmanlı alfabesi dışında (ör. Latin) olabilir.">Farklı alfabe olabilir (Latin?)</span>`
        : "";
      const cropSrc = ln.bbox && doc && pg
        ? `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/crop.png?x_min=${ln.bbox.x_min}&y_min=${ln.bbox.y_min}&x_max=${ln.bbox.x_max}&y_max=${ln.bbox.y_max}`
        : "";

      card.innerHTML = `
        <div class="line-card-top">
          <div class="line-meta-left">
            <span class="line-num">${ln.reading_order + 1}. Satır</span>
            ${confBadge}
            ${scriptMismatchBadge}
          </div>
          <button type="button" class="btn btn-ghost btn-sm toggle-edit-btn">${isEditing ? "Kapat" : "Düzenle"}</button>
        </div>
        <bdi class="line-text-display ${dirClass}" dir="${escapeHtml(ln.reading_direction)}">${highlightMatchesHtml(ln.text_raw, q)}</bdi>
      `;

      if (isEditing) {
        const editBox = document.createElement("div");
        editBox.className = "line-edit-box";
        editBox.innerHTML = `
          ${cropSrc ? `<img class="crop-preview" src="${cropSrc}" alt="Satır görseli" />` : ""}
          <input type="text" class="line-edit-input ${dirClass}" dir="${escapeHtml(ln.reading_direction)}" value="${escapeHtml(ln.text_raw)}" />
          <div class="edit-actions">
            <button type="button" class="btn btn-primary btn-sm save-line-btn">Kaydet</button>
            <button type="button" class="btn btn-secondary btn-sm cancel-line-btn">İptal</button>
          </div>
        `;
        const cropImg = editBox.querySelector(".crop-preview");
        if (cropImg) {
          cropImg.addEventListener("error", () => {
            if (!cropImg.dataset.retried) {
              cropImg.dataset.retried = "1";
              cropImg.src = `${cropSrc}&_retry=${Date.now()}`;
            }
          });
        }
        editBox.addEventListener("click", (e) => e.stopPropagation());
        editBox.querySelector(".cancel-line-btn").addEventListener("click", () => {
          state.editingLineId = null;
          renderLinesList();
        });
        editBox.querySelector(".save-line-btn").addEventListener("click", async () => {
          const newVal = editBox.querySelector(".line-edit-input").value;
          try {
            const res = await apiFetch(
              `/api/documents/${encodeURIComponent(doc.document_id)}/pages/${encodeURIComponent(pg.page_id)}/lines/${encodeURIComponent(ln.line_id)}`,
              {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  text_raw: newVal,
                  review_status: "corrected",
                  actor_id: "kullanici",
                }),
              }
            );
            const idx = state.lines.findIndex((item) => item.line_id === ln.line_id);
            if (idx >= 0 && res.line) state.lines[idx] = res.line;
            state.editingLineId = null;
            renderFullText();
            renderLinesList();
            setStatus("Satır düzeltmesi kaydedildi.", "ok");
            setTimeout(() => setStatus("", "info"), 2000);
          } catch (err) {
            setStatus(err.message, "err");
          }
        });
        card.appendChild(editBox);
      }

      card.querySelector(".toggle-edit-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        state.selectedLineId = ln.line_id;
        state.editingLineId = isEditing ? null : ln.line_id;
        renderLinesList();
        renderCanvas();
      });

      card.addEventListener("click", () => {
        state.selectedLineId = ln.line_id;
        renderLinesList();
        renderCanvas();
      });

      listEl.appendChild(card);
    });
  }

  function getCanvasTransform() {
    const canvas = $("page-canvas");
    if (!state.pageImage) return { scale: 1, ox: 0, oy: 0 };
    const fitScale = Math.min((canvas.width - 20) / state.pageImage.width, (canvas.height - 20) / state.pageImage.height);
    const scale = state.zoom || fitScale;
    const ox = (canvas.width - state.pageImage.width * scale) / 2 + state.panX;
    const oy = (canvas.height - state.pageImage.height * scale) / 2 + state.panY;
    return { scale, ox, oy };
  }

  function renderCanvas() {
    const canvas = $("page-canvas");
    const wrap = $("canvas-wrap");
    if (!canvas || !wrap) return;
    canvas.width = Math.max(260, wrap.clientWidth);
    canvas.height = Math.max(240, wrap.clientHeight);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!state.pageImage) return;
    const { scale, ox, oy } = getCanvasTransform();
    $("zoom-label").textContent = `${Math.round(scale * 100)}%`;
    ctx.drawImage(state.pageImage, ox, oy, state.pageImage.width * scale, state.pageImage.height * scale);

    state.lines.forEach((ln) => {
      if (!ln.bbox) return;
      const isSel = ln.line_id === state.selectedLineId;
      ctx.strokeStyle = isSel ? "#facc15" : "#2563eb";
      ctx.lineWidth = isSel ? 3 : 1.6;
      ctx.strokeRect(
        ox + ln.bbox.x_min * scale,
        oy + ln.bbox.y_min * scale,
        (ln.bbox.x_max - ln.bbox.x_min) * scale,
        (ln.bbox.y_max - ln.bbox.y_min) * scale
      );
    });
  }

  function updateFileText() {
    const fileInput = $("upload-file");
    const label = $("upload-file-name");
    if (fileInput.files && fileInput.files.length > 0) {
      const f = fileInput.files[0];
      const kb = Math.max(1, Math.round(f.size / 1024));
      label.textContent = `${f.name} (${kb} KB)`;
    } else {
      label.textContent = "Görsel veya PDF Seçin (PNG, JPG, TIFF, PDF)";
    }
  }

  function bindEvents() {
    $("upload-file").addEventListener("change", updateFileText);

    const dropzone = $("upload-dropzone");
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        $("upload-file").files = e.dataTransfer.files;
        updateFileText();
      }
    });

    $("read-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fileInput = $("upload-file");
      if (!fileInput.files || fileInput.files.length === 0) {
        setStatus("Lütfen önce bir görsel veya PDF dosyası seçin.", "err");
        return;
      }
      const sourceId = getDefaultSourceForProfile(state.selectedProfileId);
      if (!sourceId) {
        setStatus("Seçilen model için uygun kaynak bulunamadı.", "err");
        return;
      }

      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("source_id", sourceId);
      fd.append("profile_id", state.selectedProfileId);

      try {
        setStatus("Belge yükleniyor...", "info");
        const res = await apiFetch("/api/documents/upload", { method: "POST", body: fd });
        await loadPageResult(res.document, 0);
      } catch (err) {
        setStatus(err.message, "err");
      }
    });

    $("btn-prev-page").addEventListener("click", async () => {
      if (state.activeDoc && state.activePageIndex > 0) {
        try {
          await loadPageResult(state.activeDoc, state.activePageIndex - 1);
        } catch (err) {
          setStatus(err.message, "err");
        }
      }
    });

    $("btn-next-page").addEventListener("click", async () => {
      if (state.activeDoc && state.activePageIndex < state.activeDoc.total_page_count - 1) {
        try {
          await loadPageResult(state.activeDoc, state.activePageIndex + 1);
        } catch (err) {
          setStatus(err.message, "err");
        }
      }
    });

    async function switchExtractionMode(mode) {
      if (!state.activeDoc) return;
      const pg = state.activeDoc.pages[state.activePageIndex];
      if (!pg) return;
      try {
        await runRecognitionForPage(state.activeDoc.document_id, pg.page_id, mode);
        await loadPageResult(state.activeDoc, state.activePageIndex);
      } catch (err) {
        setStatus(err.message, "err");
      }
    }
    $("btn-mode-ocr").addEventListener("click", () => switchExtractionMode("ocr"));
    $("btn-mode-native").addEventListener("click", () => switchExtractionMode("native_text"));

    $("btn-copy-text").addEventListener("click", async () => {
      const text = state.lines.map((l) => l.text_raw).join("\n");
      if (navigator.clipboard && text) {
        await navigator.clipboard.writeText(text);
        $("btn-copy-text").textContent = "Kopyalandı ✓";
        setTimeout(() => {
          $("btn-copy-text").textContent = "Metni Kopyala";
        }, 1600);
      }
    });

    $("inline-filter").addEventListener("input", (e) => {
      state.filterQuery = e.target.value || "";
      renderLinesList();
    });

    $("btn-zoom-in").addEventListener("click", () => {
      const t = getCanvasTransform();
      state.zoom = Math.min(5.0, t.scale * 1.25);
      renderCanvas();
    });
    $("btn-zoom-out").addEventListener("click", () => {
      const t = getCanvasTransform();
      state.zoom = Math.max(0.15, t.scale / 1.25);
      renderCanvas();
    });
    $("btn-zoom-fit").addEventListener("click", () => {
      state.zoom = null;
      state.panX = 0;
      state.panY = 0;
      renderCanvas();
    });

    const canvas = $("page-canvas");
    canvas.addEventListener("mousedown", (e) => {
      state.isDragging = true;
      state.dragMoved = false;
      state.dragX = e.clientX;
      state.dragY = e.clientY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!state.isDragging) return;
      const dx = e.clientX - state.dragX;
      const dy = e.clientY - state.dragY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) state.dragMoved = true;
      if (state.dragMoved) {
        state.panX += dx;
        state.panY += dy;
        state.dragX = e.clientX;
        state.dragY = e.clientY;
        renderCanvas();
      }
    });
    window.addEventListener("mouseup", () => {
      state.isDragging = false;
    });
    canvas.addEventListener("click", (e) => {
      if (!state.pageImage || state.dragMoved) return;
      const rect = canvas.getBoundingClientRect();
      const { scale, ox, oy } = getCanvasTransform();
      const ix = (e.clientX - rect.left - ox) / scale;
      const iy = (e.clientY - rect.top - oy) / scale;
      const hit = state.lines.find(
        (l) => l.bbox && ix >= l.bbox.x_min && ix <= l.bbox.x_max && iy >= l.bbox.y_min && iy <= l.bbox.y_max
      );
      if (hit) {
        state.selectedLineId = hit.line_id;
        renderLinesList();
        renderCanvas();
      }
    });
  }

  async function init() {
    initTheme();
    bindEvents();
    try {
      await initData();
    } catch (err) {
      setStatus(translateErrorToTurkish(err.message), "err");
    }
  }

  init();
})();
