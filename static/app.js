(() => {
  const dropzone       = document.getElementById("dropzone");
  const fileInput      = document.getElementById("fileInput");
  const controls       = document.getElementById("controls");
  const protectBtn     = document.getElementById("protectBtn");
  const progressSec    = document.getElementById("progressSection");
  const progressLabel  = document.getElementById("progressLabel");
  const resultSec      = document.getElementById("resultSection");
  const originalPrev   = document.getElementById("originalPreview");
  const protectedPrev  = document.getElementById("protectedPreview");
  const downloadBtn    = document.getElementById("downloadBtn");
  const errorBanner    = document.getElementById("errorBanner");
  const errorMsg       = document.getElementById("errorMsg");
  const tryAnotherBtn  = document.getElementById("tryAnotherBtn");

  let selectedFile = null;
  let selectedStrength = "balanced";

  // ── Drag & drop ──────────────────────────────────────
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") fileInput.click(); });

  dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("drag-over"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", e => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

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

    // Show original preview inside dropzone
    const reader = new FileReader();
    reader.onload = ev => {
      originalPrev.src = ev.target.result;
      const dropContent = document.getElementById("dropContent");
      dropContent.innerHTML = `
        <img src="${ev.target.result}" style="max-height:220px;border-radius:8px;object-fit:contain;" alt="Selected image" />
        <p style="margin-top:.75rem;font-size:.85rem;color:var(--muted);">${file.name} · ${(file.size/1024).toFixed(0)} KB</p>
        <p style="font-size:.78rem;color:#44446a;margin-top:.3rem;">Click or drop to choose a different image</p>
      `;
    };
    reader.readAsDataURL(file);

    controls.hidden = false;
  }

  // ── Strength buttons ──────────────────────────────────
  document.querySelectorAll(".strength-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".strength-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedStrength = btn.dataset.value;
    });
  });

  // ── Protect ──────────────────────────────────────────
  protectBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    hideError();
    protectBtn.disabled = true;
    controls.hidden = true;
    progressSec.hidden = false;

    const labels = [
      "Analysing image features…",
      "Computing adversarial gradients…",
      "Applying perturbations…",
      "Finalising protected image…",
    ];
    let li = 0;
    const labelInterval = setInterval(() => {
      li = (li + 1) % labels.length;
      progressLabel.textContent = labels[li];
    }, 4000);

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

      protectedPrev.src  = url;
      downloadBtn.href   = url;

      const rawName = selectedFile.name.replace(/\.[^.]+$/, "");
      downloadBtn.download = `${rawName}_protected.png`;

      progressSec.hidden = true;
      resultSec.hidden   = false;

    } catch (err) {
      progressSec.hidden = true;
      controls.hidden    = false;
      showError(err.message || "Protection failed. Please try again.");
    } finally {
      clearInterval(labelInterval);
      protectBtn.disabled = false;
    }
  });

  // ── Try another ──────────────────────────────────────
  tryAnotherBtn.addEventListener("click", resetAll);

  function resetAll() {
    selectedFile = null;
    fileInput.value = "";
    controls.hidden = true;
    resultSec.hidden = true;
    progressSec.hidden = true;
    hideError();
    document.getElementById("dropContent").innerHTML = `
      <svg class="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="17 8 12 3 7 8"/>
        <line x1="12" y1="3" x2="12" y2="15"/>
      </svg>
      <p class="drop-label">Drag &amp; drop your image here</p>
      <p class="drop-sub">or <span class="browse-link">browse to upload</span></p>
      <p class="drop-formats">PNG · JPG · WEBP · up to 20 MB</p>
    `;
  }

  function resetResult() {
    resultSec.hidden = true;
    progressSec.hidden = true;
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorBanner.hidden = false;
  }

  function hideError() {
    errorBanner.hidden = true;
  }
})();
