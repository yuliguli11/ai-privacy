(() => {
  const dropzone      = document.getElementById("dropzone");
  const fileInput     = document.getElementById("fileInput");
  const controls      = document.getElementById("controls");
  const protectBtn    = document.getElementById("protectBtn");
  const progressSec   = document.getElementById("progressSection");
  const progressLabel = document.getElementById("progressLabel");
  const resultSec     = document.getElementById("resultSection");
  const originalPrev  = document.getElementById("originalPreview");
  const protectedPrev = document.getElementById("protectedPreview");
  const downloadBtn   = document.getElementById("downloadBtn");
  const errorBanner   = document.getElementById("errorBanner");
  const errorMsg      = document.getElementById("errorMsg");
  const tryAnotherBtn = document.getElementById("tryAnotherBtn");

  let selectedFile     = null;
  let selectedStrength = "balanced";

  // ── File input (overlay handles click natively) ───────
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  // ── Drag & drop ───────────────────────────────────────
  dropzone.addEventListener("dragover", e => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", e => {
    if (!dropzone.contains(e.relatedTarget)) dropzone.classList.remove("drag-over");
  });
  dropzone.addEventListener("drop", e => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // ── Handle selected file ──────────────────────────────
  function handleFile(file) {
    if (!file.type.startsWith("image/")) {
      showError("Please upload an image file (PNG, JPG, WEBP, etc.).");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      showError("File is too large. Maximum size is 20 MB.");
      return;
    }

    selectedFile = file;
    hideError();
    resetResult();

    const reader = new FileReader();
    reader.onload = ev => {
      originalPrev.src = ev.target.result;

      const dropContent = document.getElementById("dropContent");
      dropContent.innerHTML = `
        <img src="${ev.target.result}"
             style="max-height:200px;border-radius:10px;object-fit:contain;pointer-events:none;"
             alt="Selected image" />
        <p style="margin-top:.7rem;font-size:.85rem;color:var(--muted);pointer-events:none;">
          ${file.name} &nbsp;·&nbsp; ${(file.size / 1024).toFixed(0)} KB
        </p>
        <p style="font-size:.75rem;color:var(--subtle);margin-top:.2rem;pointer-events:none;">
          Click or drop to choose a different image
        </p>
      `;
    };
    reader.readAsDataURL(file);

    controls.hidden = false;
  }

  // ── Strength selector ─────────────────────────────────
  document.querySelectorAll(".strength-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".strength-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedStrength = btn.dataset.value;
    });
  });

  // ── Protect ───────────────────────────────────────────
  protectBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    hideError();
    protectBtn.disabled = true;
    controls.hidden     = true;
    progressSec.hidden  = false;

    const steps = [
      "Analysing image features…",
      "Computing adversarial gradients…",
      "Applying perturbations…",
      "Finalising protected image…",
    ];
    let si = 0;
    const ticker = setInterval(() => {
      si = (si + 1) % steps.length;
      progressLabel.textContent = steps[si];
    }, 4500);

    try {
      const form = new FormData();
      form.append("image", selectedFile);
      form.append("strength", selectedStrength);

      const res = await fetch("/protect", { method: "POST", body: form });

      if (!res.ok) {
        const json = await res.json().catch(() => ({}));
        throw new Error(json.error || `Server error ${res.status}`);
      }

      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);

      protectedPrev.src       = url;
      downloadBtn.href        = url;
      downloadBtn.download    = selectedFile.name.replace(/\.[^.]+$/, "") + "_protected.png";

      progressSec.hidden = true;
      resultSec.hidden   = false;

    } catch (err) {
      progressSec.hidden = true;
      controls.hidden    = false;
      showError(err.message || "Protection failed. Please try again.");
    } finally {
      clearInterval(ticker);
      protectBtn.disabled = false;
    }
  });

  // ── Reset ─────────────────────────────────────────────
  tryAnotherBtn.addEventListener("click", resetAll);

  function resetAll() {
    selectedFile      = null;
    fileInput.value   = "";
    controls.hidden   = true;
    resultSec.hidden  = true;
    progressSec.hidden = true;
    hideError();

    document.getElementById("dropContent").innerHTML = `
      <div class="upload-icon-wrap">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="17 8 12 3 7 8"/>
          <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
      </div>
      <p class="drop-label">Drop your image here</p>
      <p class="drop-sub">or <span class="browse-link">browse to upload</span></p>
      <p class="drop-formats">PNG · JPG · WEBP · up to 20 MB</p>
    `;
  }

  function resetResult() {
    resultSec.hidden   = true;
    progressSec.hidden = true;
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorBanner.hidden   = false;
  }

  function hideError() {
    errorBanner.hidden = true;
  }
})();
