(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmtPct = (v) => `${(v * 100).toFixed(1)}%`;
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = {
    file: null,          // File to analyse
    originalUrl: null,   // object URL of the uploaded image
    result: null,        // last analysis result
    view: "scan",
    zoom: 1, tx: 0, ty: 0,
    bright: 100, contrast: 100, invert: false, opacity: 55,
    worklist: [],
  };

  // ---------- case fields ----------
  const fields = { id: $("f-id"), age: $("f-age"), sex: $("f-sex"), date: $("f-date"), seq: $("f-seq"), note: $("f-note") };
  const today = () => new Date().toISOString().slice(0, 10);
  fields.date.value = today();
  const caseInfo = () => ({
    id: fields.id.value.trim() || "Unlabelled case",
    age: fields.age.value.trim(),
    sex: fields.sex.value,
    date: fields.date.value,
    seq: fields.seq.value || "Not specified",
    note: fields.note.value.trim(),
  });
  Object.values(fields).forEach((el) => el.addEventListener("input", updateCorners));

  // ---------- file intake ----------
  const drop = $("drop"), input = $("file"), analyze = $("analyze");

  function setError(msg) {
    $("error").textContent = msg || "";
    $("error").hidden = !msg;
  }

  function choose(file, sampleBtn) {
    if (!file) return;
    if (!file.type.startsWith("image/")) { setError("That file is not an image."); return; }
    setError("");
    state.file = file;
    state.result = null;
    if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
    state.originalUrl = URL.createObjectURL(file);
    $("file-name").textContent = file.name;
    $("file-name").hidden = false;
    document.querySelectorAll(".sample").forEach((b) => b.classList.toggle("active", b === sampleBtn));
    analyze.disabled = false;
    showFindings(null);
    setView("scan");
    renderImages();
    resetView();
  }

  input.addEventListener("change", () => choose(input.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));
  // Also accept drops anywhere on the viewer.
  const viewer = $("viewer");
  ["dragover", "drop"].forEach((t) => viewer.addEventListener(t, (e) => e.preventDefault()));
  viewer.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));

  document.querySelectorAll(".sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const src = btn.dataset.src;
      const blob = await fetch(src).then((r) => r.blob());
      const label = btn.querySelector("span").textContent;
      choose(new File([blob], src.split("/").pop(), { type: blob.type || "image/jpeg" }), btn);
      if (!fields.id.value.trim() || fields.id.dataset.auto === "1") {
        fields.id.value = `Example ${label}`;
        fields.id.dataset.auto = "1";
      }
      run();
    });
  });
  fields.id.addEventListener("input", () => { fields.id.dataset.auto = "0"; });

  $("new-case").addEventListener("click", () => {
    $("case-form").reset();
    fields.date.value = today();
    fields.id.dataset.auto = "0";
    state.file = null; state.result = null;
    input.value = "";
    $("file-name").hidden = true;
    analyze.disabled = true;
    document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
    setError("");
    showFindings(null);
    $("stage").hidden = true;
    $("viewer-empty").hidden = false;
    $("legend").hidden = true;
    updateCorners();
  });

  // ---------- analysis ----------
  analyze.addEventListener("click", run);

  async function run() {
    if (!state.file) return;
    setError("");
    $("analyzing").hidden = false;
    analyze.disabled = true;
    const body = new FormData();
    body.append("file", state.file, state.file.name || "scan.png");
    try {
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({ error: "The server sent an unexpected reply." }));
      if (!res.ok || data.error) throw new Error(data.error || `Request failed (${res.status}).`);
      data.case = caseInfo();
      data.time = new Date();
      data.fileName = state.file.name;
      state.result = data;
      showFindings(data);
      addToWorklist(data);
      setView("overlay");
      renderImages();
      resetView();
    } catch (err) {
      setError(err.message || "Analysis failed. Please try again.");
    } finally {
      $("analyzing").hidden = true;
      analyze.disabled = !state.file;
    }
  }

  function interpret(d) {
    const p = d.probabilities.Tumor, c = d.confidence;
    const band = c >= 0.9 ? "high" : c >= 0.7 ? "moderate" : "low";
    let label, action;
    if (d.tumor) {
      label = band === "low" ? "Indeterminate, leaning tumor" : "Findings suggestive of tumor";
      action = band === "high"
        ? "Suggestive of an intracranial mass. Prioritise review by a radiologist."
        : "Possible mass; the model is uncertain. Radiologist review recommended.";
    } else {
      label = band === "low" ? "Indeterminate, leaning no tumor" : "No tumor detected";
      action = band === "high"
        ? "No mass identified by the model. This does not exclude pathology; routine radiologist review."
        : "The model is uncertain. Radiologist review recommended.";
    }
    return { p, band, label, action, bandText: { high: "High confidence", moderate: "Moderate confidence", low: "Low confidence" }[band] };
  }

  function showFindings(d) {
    $("find-empty").hidden = !!d;
    $("find").hidden = !d;
    document.querySelectorAll('.seg-btn[data-view="overlay"], .seg-btn[data-view="split"]').forEach((b) => { b.disabled = !d; });
    $("find-time").textContent = d ? d.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
    if (!d) return;
    const it = interpret(d);
    $("result-card").className = "result-card " + (d.tumor ? "pos" : "neg");
    $("result-label").textContent = it.label;
    $("result-band").className = "band " + it.band;
    $("result-band").textContent = `${it.bandText} · ${fmtPct(d.confidence)}`;
    $("prob-value").textContent = fmtPct(it.p);
    $("gauge-marker").style.left = `${(it.p * 100).toFixed(1)}%`;
    $("kv-finding").textContent = d.tumor ? "Mass-like abnormality suspected" : "No mass-like abnormality identified";
    $("kv-conf").textContent = `${it.bandText} (${fmtPct(d.confidence)})`;
    $("kv-region").textContent = d.tumor ? d.region : "Not applicable";
    $("kv-action").textContent = it.action;
    $("kv-members").textContent = Object.entries(d.members).map(([k, v]) => `${k} ${fmtPct(v)}`).join(" · ");
    $("kv-input").textContent = `${d.original_size[0]}×${d.original_size[1]} px, cropped to brain, resized to ${d.input_size[0]}×${d.input_size[1]}`;
    $("kv-ms").textContent = `${d.ms} ms on server`;
  }

  // ---------- worklist ----------
  function addToWorklist(d) {
    state.worklist.unshift(d);
    renderWorklist();
  }

  function renderWorklist() {
    const body = $("worklist");
    if (!state.worklist.length) {
      body.innerHTML = '<tr class="empty-row"><td colspan="7">No cases analysed yet.</td></tr>';
      return;
    }
    body.innerHTML = state.worklist.map((d, i) => {
      const it = interpret(d);
      const ageSex = [d.case.age && `${d.case.age} y`, d.case.sex].filter(Boolean).join(" / ") || "—";
      return `<tr data-i="${i}" tabindex="0">
        <td>${d.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</td>
        <td>${esc(d.case.id)}</td><td>${esc(ageSex)}</td><td>${esc(d.case.seq)}</td>
        <td><span class="tag ${d.tumor ? "pos" : "neg"}">${d.tumor ? "Tumor" : "No tumor"}</span></td>
        <td class="num">${fmtPct(it.p)}</td><td>${it.bandText}</td></tr>`;
    }).join("");
  }

  $("worklist").addEventListener("click", (e) => {
    const row = e.target.closest("tr[data-i]");
    if (!row) return;
    const d = state.worklist[+row.dataset.i];
    state.result = d;
    showFindings(d);
    setView("overlay");
    renderImages();
    resetView();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  // ---------- viewer ----------
  const segBtns = document.querySelectorAll(".seg-btn");
  segBtns.forEach((b) => b.addEventListener("click", () => { if (!b.disabled) { setView(b.dataset.view); renderImages(); } }));

  function setView(v) {
    state.view = v;
    segBtns.forEach((b) => {
      const on = b.dataset.view === v;
      b.classList.toggle("active", on);
      b.setAttribute("aria-checked", String(on));
    });
  }

  function renderImages() {
    const d = state.result;
    if (!state.originalUrl && !d) return;
    $("viewer-empty").hidden = true;
    $("stage").hidden = false;
    const scanSrc = d ? d.scan : state.originalUrl;
    $("img-scan").src = scanSrc;
    $("label-a").textContent = d ? "Analysed slice" : "Original upload";
    const showHeatA = !!d && state.view === "overlay";
    $("img-heat").hidden = !showHeatA;
    if (d) $("img-heat").src = d.heatmap;
    const split = !!d && state.view === "split";
    $("pane-b").hidden = !split;
    if (split) { $("img-scan-b").src = d.scan; $("img-heat-b").src = d.heatmap; }
    $("legend").hidden = !(showHeatA || split);
    applyFilters();
    requestAnimationFrame(layout);
    updateCorners();
  }

  function layout() {
    document.querySelectorAll(".pane:not([hidden])").forEach((pane) => {
      const stack = pane.querySelector(".img-stack");
      const img = stack.querySelector("img");
      const iw = img.naturalWidth || 240, ih = img.naturalHeight || 240;
      const pw = pane.clientWidth, ph = pane.clientHeight;
      const s = Math.min(pw / iw, ph / ih) * 0.92;
      stack.style.width = `${Math.round(iw * s)}px`;
      stack.style.height = `${Math.round(ih * s)}px`;
      stack.querySelectorAll("img").forEach((im) => { im.style.width = "100%"; im.style.height = "100%"; });
    });
    applyTransform();
  }
  ["img-scan", "img-scan-b"].forEach((id) => $(id).addEventListener("load", layout));
  window.addEventListener("resize", layout);

  function applyFilters() {
    const f = `brightness(${state.bright}%) contrast(${state.contrast}%)${state.invert ? " invert(1)" : ""}`;
    ["img-scan", "img-scan-b"].forEach((id) => { $(id).style.filter = f; });
    ["img-heat", "img-heat-b"].forEach((id) => { $(id).style.opacity = state.opacity / 100; });
  }

  function applyTransform() {
    const t = `translate(${state.tx}px, ${state.ty}px) scale(${state.zoom})`;
    document.querySelectorAll(".img-stack").forEach((s) => { s.style.transform = t; });
    $("zoom-level").textContent = `${Math.round(state.zoom * 100)}%`;
    updateCorners();
  }

  function setZoom(z) {
    state.zoom = Math.min(8, Math.max(0.5, z));
    if (state.zoom <= 1) { state.tx = 0; state.ty = 0; }
    applyTransform();
  }

  function resetView() {
    state.zoom = 1; state.tx = 0; state.ty = 0;
    state.bright = 100; state.contrast = 100; state.invert = false;
    $("bright").value = 100; $("contrast").value = 100;
    $("invert").setAttribute("aria-pressed", "false");
    applyFilters();
    applyTransform();
  }

  $("zoom-in").addEventListener("click", () => setZoom(state.zoom * 1.25));
  $("zoom-out").addEventListener("click", () => setZoom(state.zoom / 1.25));
  $("reset").addEventListener("click", resetView);
  $("invert").addEventListener("click", () => {
    state.invert = !state.invert;
    $("invert").setAttribute("aria-pressed", String(state.invert));
    applyFilters();
  });
  $("bright").addEventListener("input", (e) => { state.bright = +e.target.value; applyFilters(); });
  $("contrast").addEventListener("input", (e) => { state.contrast = +e.target.value; applyFilters(); });
  $("opacity").addEventListener("input", (e) => { state.opacity = +e.target.value; applyFilters(); });

  viewer.addEventListener("wheel", (e) => {
    if ($("stage").hidden) return;
    e.preventDefault();
    setZoom(state.zoom * (e.deltaY < 0 ? 1.12 : 1 / 1.12));
  }, { passive: false });

  let drag = null;
  viewer.addEventListener("pointerdown", (e) => {
    if ($("stage").hidden || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, tx: state.tx, ty: state.ty };
    viewer.setPointerCapture(e.pointerId);
  });
  viewer.addEventListener("pointermove", (e) => {
    if (!drag) return;
    state.tx = drag.tx + (e.clientX - drag.x);
    state.ty = drag.ty + (e.clientY - drag.y);
    applyTransform();
  });
  ["pointerup", "pointercancel"].forEach((t) => viewer.addEventListener(t, () => { drag = null; }));
  viewer.addEventListener("dblclick", resetView);

  function updateCorners() {
    const c = caseInfo();
    const hasImg = !$("stage").hidden;
    const ageSex = [c.age && `${c.age}Y`, c.sex && c.sex[0]].filter(Boolean).join(" ");
    $("corner-tl").textContent = hasImg ? [c.id, ageSex, c.seq !== "Not specified" ? c.seq : "", c.date].filter(Boolean).join("\n") : "";
    const d = state.result;
    $("corner-br").textContent = hasImg
      ? [d ? `${d.input_size[0]}×${d.input_size[1]} analysed` : "original", `Zoom ${Math.round(state.zoom * 100)}%`,
         state.invert ? "Inverted" : ""].filter(Boolean).join("\n")
      : "";
  }

  // ---------- report ----------
  function composite(scanUrl, heatUrl, alpha) {
    return new Promise((resolve) => {
      const a = new Image(), b = new Image();
      let n = 0;
      const done = () => {
        if (++n < 2) return;
        const cv = document.createElement("canvas");
        cv.width = a.naturalWidth; cv.height = a.naturalHeight;
        const ctx = cv.getContext("2d");
        ctx.drawImage(a, 0, 0);
        ctx.globalAlpha = alpha;
        ctx.drawImage(b, 0, 0, cv.width, cv.height);
        resolve(cv.toDataURL("image/png"));
      };
      a.onload = done; b.onload = done;
      a.src = scanUrl; b.src = heatUrl;
    });
  }

  $("print").addEventListener("click", async () => {
    const d = state.result;
    if (!d) return;
    const it = interpret(d);
    const c = d.case;
    const rid = `NS-${d.time.toISOString().replace(/[-:T]/g, "").slice(0, 14)}`;
    $("r-meta").textContent = `Report ${rid}\nGenerated ${d.time.toLocaleString()}`;
    const row = (k, v) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`;
    $("r-case").innerHTML = row("Case ID", c.id) + row("Age / Sex", [c.age && `${c.age} years`, c.sex].filter(Boolean).join(" / ") || "Not recorded")
      + row("Scan date", c.date || "Not recorded") + row("Sequence", c.seq) + (c.note ? row("Clinical note", c.note) : "") + row("Image file", d.fileName || "");
    $("r-find").innerHTML = row("Model impression", it.label) + row("Tumor probability", fmtPct(it.p))
      + row("Confidence", `${it.bandText} (${fmtPct(d.confidence)})`) + row("Attention region", d.tumor ? d.region : "Not applicable")
      + row("Suggested action", it.action)
      + row("Model", `EfficientNetV2-S + ResNet50V2 ensemble (${Object.entries(d.members).map(([k, v]) => `${k} ${fmtPct(v)}`).join(", ")})`);
    $("r-scan").src = d.scan;
    $("r-heat").src = await composite(d.scan, d.heatmap, 0.6);
    await new Promise((r) => setTimeout(r, 150));
    window.print();
  });

  updateCorners();
})();
