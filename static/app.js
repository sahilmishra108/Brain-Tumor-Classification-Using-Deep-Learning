(() => {
  const $ = (id) => document.getElementById(id);
  const drop = $("drop"), input = $("file"), preview = $("preview"), dropText = $("drop-text");
  const analyze = $("analyze");
  const ICON_TUMOR = '<svg viewBox="0 0 24 24" width="24" height="24"><path fill="currentColor" d="M1 21h22L12 2zm12-3h-2v-2h2zm0-4h-2v-4h2z"/></svg>';
  const ICON_CLEAR = '<svg viewBox="0 0 24 24" width="24" height="24"><path fill="currentColor" d="M9 16.2 4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4z"/></svg>';
  let current = null; // File or Blob to send

  function show(id) {
    for (const el of ["empty", "loading", "result"]) $(el).hidden = el !== id;
  }

  function setError(msg) {
    $("error").textContent = msg || "";
    $("error").hidden = !msg;
  }

  function choose(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("That file is not an image.");
      return;
    }
    setError("");
    current = file;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    dropText.hidden = true;
    analyze.disabled = false;
    document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
    show("empty");
  }

  input.addEventListener("change", () => choose(input.files[0]));
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));

  document.querySelectorAll(".sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const src = btn.dataset.src;
      const blob = await fetch(src).then((r) => r.blob());
      const name = src.split("/").pop();
      choose(new File([blob], name, { type: blob.type || "image/jpeg" }));
      btn.classList.add("active");
      run();
    });
  });

  analyze.addEventListener("click", run);

  async function run() {
    if (!current) return;
    setError("");
    show("loading");
    analyze.disabled = true;
    const body = new FormData();
    body.append("file", current, current.name || "scan.png");
    try {
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({ error: "The server sent an unexpected reply." }));
      if (!res.ok || data.error) throw new Error(data.error || `Request failed (${res.status}).`);
      render(data);
    } catch (err) {
      show("empty");
      setError(err.message || "Something went wrong. Please try again.");
    } finally {
      analyze.disabled = false;
    }
  }

  function render(d) {
    const pct = (v) => `${(v * 100).toFixed(1)}%`;
    const verdict = $("verdict");
    verdict.className = "verdict " + (d.tumor ? "is-tumor" : "is-clear");
    $("verdict-icon").innerHTML = d.tumor ? ICON_TUMOR : ICON_CLEAR;
    $("verdict-label").textContent = d.tumor ? "Tumor detected" : "No tumor detected";
    $("verdict-sub").textContent = `${pct(d.confidence)} confidence` +
      (d.confidence < 0.7 ? " · low confidence, treat with extra caution" : "");
    const t = d.probabilities["Tumor"], c = d.probabilities["No tumor"];
    $("pct-tumor").textContent = pct(t);
    $("pct-clear").textContent = pct(c);
    $("scan-img").src = d.scan;
    $("heat-img").src = d.heatmap;
    $("bar-tumor").style.width = "0";
    $("bar-clear").style.width = "0";
    show("result");
    requestAnimationFrame(() => {
      $("bar-tumor").style.width = pct(t);
      $("bar-clear").style.width = pct(c);
    });
  }
})();
