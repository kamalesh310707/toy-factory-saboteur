/**
 * The Toy Factory Saboteur — Frontend Controller
 * Vanilla JS controller for FastAPI integration, camera capture,
 * 15s normal enrollment, anomaly overlay rendering, and audit telemetry.
 */

(() => {
  "use strict";

  const API_BASE =
    typeof window.__API_BASE__ === "string"
      ? window.__API_BASE__
      : window.location.protocol === "file:"
      ? "http://127.0.0.1:8000"
      : "";

  const REQUEST_TIMEOUT_MS = 12000;
  const CALIBRATION_DURATION_MS = 15000;
  const CALIBRATION_CAPTURE_INTERVAL_MS = 500;

  const SECTION_META = {
    overview: {
      title: "Overview Dashboard",
      subtitle: "Real-time zero-defect-label industrial inspection telemetry",
    },
    inspect: {
      title: "Live Inspection",
      subtitle: "Upload or capture a frame for DINOv2-S anomaly localization",
    },
    calibrate: {
      title: "Calibration",
      subtitle: "Enroll ~15 seconds of defect-free samples to build a normal memory bank",
    },
    history: {
      title: "Inspection History",
      subtitle: "Searchable SQLite audit trail with verdict filters and CSV export",
    },
    analytics: {
      title: "Analytics & Benchmarks",
      subtitle: "Observed latency, throughput, and memory-bank footprint from backend",
    },
    architecture: {
      title: "System Architecture",
      subtitle: "End-to-end computer vision and frozen DINOv2-S inference pipeline",
    },
    about: {
      title: "About",
      subtitle: "Methodology, glare separation, severity grading, and current limitations",
    },
  };

  const state = {
    activeSection: "overview",
    backendOnline: false,
    health: null,
    statsCounts: null,
    historyItems: [],
    historyFilter: "ALL",
    historySearch: "",
    benchmarks: null,
    inspect: {
      stream: null,
      devices: [],
      selectedDeviceId: "",
      userManuallySelected: false,
      selectedBlob: null,
      selectedName: "",
      originalImage: null,
      lastResult: null,
      processedImage: null,
      heatmapImage: null,
      isRunning: false,
    },
    calibrate: {
      stream: null,
      samples: [], // Array<{ id: string, blob: Blob, url: string, name: string }>
      isCapturing15s: false,
      captureTimerId: null,
      progressRafId: null,
      captureStartMs: 0,
      isSubmitting: false,
      confirmedInfo: null,
    },
  };

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // Reusable FastAPI Client Functions
  // =========================================================================

  class ApiError extends Error {
    constructor(message, status = 0, isNetworkError = false) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.isNetworkError = isNetworkError;
    }
  }

  async function apiRequest(path, options = {}) {
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs ?? REQUEST_TIMEOUT_MS;
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await fetch(`${API_BASE}${path}`, {
        method: options.method || "GET",
        body: options.body,
        headers: options.headers,
        signal: controller.signal,
      });

      const contentType = response.headers.get("content-type") || "";
      const isJson = contentType.includes("application/json");
      const payload = isJson ? await response.json().catch(() => null) : await response.text().catch(() => "");

      if (!response.ok) {
        const detail =
          (payload && typeof payload === "object" && (payload.detail || payload.message || payload.error)) ||
          (typeof payload === "string" && payload.trim()) ||
          `HTTP ${response.status} ${response.statusText}`;
        throw new ApiError(detail, response.status, false);
      }

      return payload;
    } catch (err) {
      if (err instanceof ApiError) {
        throw err;
      }
      if (err && err.name === "AbortError") {
        throw new ApiError(`Request timed out after ${Math.round(timeoutMs / 1000)}s.`, 0, true);
      }
      throw new ApiError(
        "FastAPI backend is unreachable. Start the backend server and try again.",
        0,
        true
      );
    } finally {
      window.clearTimeout(timer);
    }
  }

  async function fetchHealthStatus() {
    return apiRequest("/api/health");
  }

  async function fetchStats() {
    return apiRequest("/api/stats");
  }

  async function fetchArchitecture() {
    return apiRequest("/api/architecture");
  }

  async function inspectImageRequest(imageBlob, filename, productName) {
    const formData = new FormData();
    formData.append("file", imageBlob, filename || "frame.png");
    const profileSel = $("inspect-profile-select");
    const chosenProduct =
      productName && productName.trim()
        ? productName.trim()
        : profileSel && profileSel.value
        ? profileSel.value
        : "";
    if (chosenProduct) {
      formData.append("product_name", chosenProduct);
    }
    const slider = $("threshold-scale-slider");
    if (slider) {
      formData.append("threshold_scale", String(Number(slider.value || 1.0)));
    }
    return apiRequest("/api/inspect", {
      method: "POST",
      body: formData,
      timeoutMs: 45000,
    });
  }

  async function fetchCalibrationProfiles() {
    return apiRequest("/api/calibrations");
  }

  async function loadCalibrationProfileRequest(productName) {
    const formData = new FormData();
    formData.append("product_name", productName);
    return apiRequest("/api/calibrations/load", {
      method: "POST",
      body: formData,
      timeoutMs: 30000,
    });
  }

  async function calibrateNormalSamplesRequest(productName, samples) {
    const formData = new FormData();
    formData.append("product_name", productName.trim());
    if (samples.length <= 15) {
      formData.append("rot_aug", "true");
    }
    samples.forEach((sample, idx) => {
      formData.append("files", sample.blob, sample.name || `normal_${idx}.png`);
    });
    return apiRequest("/api/calibrate", {
      method: "POST",
      body: formData,
      timeoutMs: 120000,
    });
  }

  async function validateCalibrationRequest(samples) {
    const formData = new FormData();
    samples.forEach((sample, idx) => {
      formData.append("files", sample.blob, sample.name || `val_${idx}.png`);
    });
    return apiRequest("/api/validate", {
      method: "POST",
      body: formData,
      timeoutMs: 60000,
    });
  }

  async function confirmValidationRequest() {
    return apiRequest("/api/validate/confirm", {
      method: "POST",
      timeoutMs: 15000,
    });
  }

  async function fetchInspectionHistory() {
    return apiRequest("/api/history");
  }

  async function fetchBenchmarks() {
    return apiRequest("/api/benchmarks");
  }

  // Expose reusable API client cleanly on window for debugging/integration
  window.SaboteurAPI = {
    apiRequest,
    fetchHealthStatus,
    fetchStats,
    fetchArchitecture,
    inspectImageRequest,
    calibrateNormalSamplesRequest,
    fetchInspectionHistory,
    fetchBenchmarks,
  };

  // =========================================================================
  // Utilities
  // =========================================================================

  function setHidden(el, shouldHide) {
    if (!el) return;
    el.classList.toggle("hidden", Boolean(shouldHide));
  }

  function showInlineAlert(el, message, variant = "info") {
    if (!el) return;
    el.className = `inline-alert ${variant}`;
    el.textContent = message;
    setHidden(el, false);
  }

  function hideInlineAlert(el) {
    if (!el) return;
    setHidden(el, true);
    el.textContent = "";
  }

  function showGlobalAlert(message) {
    $("global-alert-text").textContent = message;
    setHidden($("global-alert"), false);
  }

  function hideGlobalAlert() {
    setHidden($("global-alert"), true);
  }

  function setIndicator(dotEl, mode) {
    if (!dotEl) return;
    dotEl.className = `status-indicator ${mode}`;
  }

  function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value == null ? "" : String(value);
    return div.innerHTML;
  }

  function formatNumber(val, decimals = 2) {
    if (typeof val !== "number" || !Number.isFinite(val)) return null;
    return val.toFixed(decimals);
  }

  function formatTimestamp(ts) {
    if (!ts) return "—";
    const parsed = new Date(ts);
    if (Number.isNaN(parsed.getTime())) return String(ts);
    return parsed.toLocaleString();
  }

  function loadImageFromSource(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to decode image."));
      img.src = src;
    });
  }

  function canvasToPngBlob(canvas) {
    return new Promise((resolve, reject) => {
      canvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject(new Error("Failed to encode canvas frame."));
        },
        "image/png",
        1.0
      );
    });
  }

  // =========================================================================
  // Navigation
  // =========================================================================

  function switchSection(sectionKey, updateHash = true) {
    if (!SECTION_META[sectionKey]) return;
    state.activeSection = sectionKey;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      const active = btn.dataset.section === sectionKey;
      btn.classList.toggle("active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });

    document.querySelectorAll(".view-section").forEach((sec) => {
      const active = sec.id === `section-${sectionKey}`;
      sec.classList.toggle("active", active);
      sec.hidden = !active;
    });

    $("page-title").textContent = SECTION_META[sectionKey].title;
    $("page-subtitle").textContent = SECTION_META[sectionKey].subtitle;

    closeMobileSidebar();

    if (updateHash) {
      window.history.replaceState(null, "", `#${sectionKey}`);
    }

    if (sectionKey === "overview") {
      drawVerdictDistributionChart();
    } else if (sectionKey === "inspect") {
      refreshCameraDevices({ requestPermission: false, preferDroidCam: true });
    } else if (sectionKey === "history") {
      refreshHistory();
    } else if (sectionKey === "analytics") {
      refreshBenchmarks();
    }
  }

  function openMobileSidebar() {
    $("sidebar").classList.add("open");
    $("sidebar-backdrop").classList.add("open");
    $("mobile-menu-btn").setAttribute("aria-expanded", "true");
  }

  function closeMobileSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-backdrop").classList.remove("open");
    $("mobile-menu-btn").setAttribute("aria-expanded", "false");
  }

  // =========================================================================
  // Backend Status, Overview & Telemetry Sync
  // =========================================================================

  async function refreshAllStatus() {
    try {
      const health = await fetchHealthStatus();
      state.backendOnline = true;
      state.health = health || {};
      hideGlobalAlert();
      applyHealthToUI(state.health);
      await Promise.allSettled([
        refreshStats({ silent: true }),
        refreshHistory({ silent: true }),
        refreshBenchmarks({ silent: true }),
        refreshSavedProfiles(),
      ]);
    } catch (err) {
      state.backendOnline = false;
      state.health = null;
      applyOfflineToUI(err.message);
    }
  }

  async function refreshStats(opts = {}) {
    try {
      const stats = await fetchStats();
      if (stats && typeof stats.total === "number") {
        state.statsCounts = {
          total: stats.total,
          pass: Number(stats.pass || 0),
          reject: Number(stats.reject || 0),
          ood: Number(stats.ood || 0),
        };
        applyOverviewCounts(state.statsCounts);
      }
    } catch (err) {
      if (!opts.silent) {
        showGlobalAlert(`Failed to fetch statistics: ${err.message}`);
      }
    }
  }

  function applyHealthToUI(health) {
    const engine = health.engine || {};
    const cal = health.calibration || {};

    setIndicator($("dot-backend"), "online");
    $("hdr-backend-status").textContent = "Online";
    $("ov-system-status").textContent = "Online";
    $("ov-system-detail").textContent = API_BASE || window.location.origin;

    const engineLoaded = Boolean(engine.loaded);
    setIndicator($("dot-engine"), engineLoaded ? "online" : "warn");
    $("hdr-engine-status").textContent = engineLoaded ? "Ready" : "Standby";
    $("ov-engine-status").textContent = engineLoaded ? "Loaded" : "Standby (Lazy)";
    $("ov-engine-detail").textContent = `${engine.model_name || "vit_small_patch14_dinov2"} · ${
      (engine.device || "cpu").toUpperCase()
    }`;

    const calibrated = Boolean(cal.calibrated);
    setIndicator($("dot-calibration"), calibrated ? "online" : "warn");
    $("hdr-cal-status").textContent = calibrated ? cal.product_name || "Calibrated" : "Uncalibrated";
    $("ov-cal-status").textContent = calibrated ? "Calibrated" : "Uncalibrated";
    $("ov-cal-detail").textContent = calibrated
      ? `${cal.product_name || "Active SKU"} · ${cal.generation_id || "Confirmed"}`
      : "Enroll ~15s normal frames";

    if (calibrated) {
      renderConfirmedCalibrationDetails(cal);
    }
  }

  function applyOfflineToUI(reason) {
    state.statsCounts = null;
    setIndicator($("dot-backend"), "offline");
    setIndicator($("dot-engine"), "offline");
    setIndicator($("dot-calibration"), "offline");

    $("hdr-backend-status").textContent = "Offline";
    $("hdr-engine-status").textContent = "Unavailable";
    $("hdr-cal-status").textContent = "Unavailable";

    $("ov-system-status").textContent = "Offline";
    $("ov-system-detail").textContent = reason || "FastAPI backend not connected";
    $("ov-engine-status").textContent = "Unavailable";
    $("ov-cal-status").textContent = "Unavailable";
    $("ov-cal-detail").textContent = "Backend required";

    showGlobalAlert(
      "Backend API is offline or not yet implemented. UI controls remain inspectable, and no results or benchmarks are fabricated."
    );
    updateOverviewCounts([]);
    renderRecentActivity([]);
    renderBenchmarks(null);
  }

  function applyOverviewCounts(counts) {
    const total = Number(counts.total || 0);
    const passCount = Number(counts.pass || 0);
    const rejectCount = Number(counts.reject || 0);
    const oodCount = Number(counts.ood || 0);
    const pct = (n) => (total > 0 ? `${((n / total) * 100).toFixed(1)}%` : "0.0%");

    $("ov-total-count").textContent = String(total);
    $("ov-pass-count").textContent = String(passCount);
    $("ov-reject-count").textContent = String(rejectCount);
    $("ov-ood-count").textContent = String(oodCount);
    $("ov-pass-pct").textContent = pct(passCount);
    $("ov-reject-pct").textContent = pct(rejectCount);
    $("ov-ood-pct").textContent = pct(oodCount);
    $("ov-chart-total").textContent = `${total} sample${total === 1 ? "" : "s"}`;

    drawVerdictDistributionChart({ pass: passCount, reject: rejectCount, ood: oodCount, total });
  }

  function updateOverviewCounts(items) {
    const list = Array.isArray(items) ? items : [];
    let passCount = 0;
    let rejectCount = 0;
    let oodCount = 0;

    list.forEach((item) => {
      const v = String(item.verdict || "").toUpperCase();
      if (v === "PASS") passCount += 1;
      else if (v === "REJECT") rejectCount += 1;
      else if (v === "OOD") oodCount += 1;
    });

    applyOverviewCounts({ total: list.length, pass: passCount, reject: rejectCount, ood: oodCount });
  }

  function renderRecentActivity(items) {
    const container = $("ov-recent-container");
    const list = Array.isArray(items) ? items.slice(0, 6) : [];
    if (list.length === 0) {
      const title = state.backendOnline
        ? "No inspection records yet"
        : "Backend API not connected";
      const desc = state.backendOnline
        ? "No sample rows are pre-loaded in SQLite. Enroll normal frames in Calibration and inspect a frame to log real verdicts here."
        : "Start the FastAPI backend to load calibration state and real SQLite inspection activity.";
      container.innerHTML = `
        <div class="empty-state-box">
          <strong>${escapeHtml(title)}</strong>
          <p>${escapeHtml(desc)}</p>
          <div class="empty-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-jump="calibrate">Go to Calibration →</button>
            <button type="button" class="btn btn-secondary btn-sm" data-jump="inspect">Open Live Inspection →</button>
          </div>
        </div>`;
      return;
    }

    const rows = list
      .map((row) => {
        const verdict = String(row.verdict || "UNKNOWN").toUpperCase();
        const badgeCls =
          verdict === "PASS"
            ? "badge-pass"
            : verdict === "REJECT"
            ? "badge-reject"
            : verdict === "OOD"
            ? "badge-ood"
            : "badge-neutral";
        const score = formatNumber(row.anomaly_score, 3) ?? "—";
        return `
          <tr>
            <td class="mono">${escapeHtml(formatTimestamp(row.timestamp))}</td>
            <td>${escapeHtml(row.product_name || "—")}</td>
            <td><span class="badge ${badgeCls}">${escapeHtml(verdict)}</span></td>
            <td class="mono">${escapeHtml(score)}</td>
          </tr>`;
      })
      .join("");

    container.innerHTML = `
      <table class="data-table">
        <thead>
          <tr><th>Time</th><th>Product</th><th>Verdict</th><th>Score</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  // =========================================================================
  // Canvas Charts (Real Backend Data Only)
  // =========================================================================

  function prepareHiDpiCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.round(rect.width || canvas.width));
    const height = Math.max(200, Math.round(canvas.height));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawEmptyChartMessage(ctx, width, height, text) {
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.strokeRect(12, 12, width - 24, height - 24);
    ctx.fillStyle = "#64748b";
    ctx.font = '13px "Inter", system-ui, sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2);
  }

  function drawVerdictDistributionChart(countsOverride = null) {
    const canvas = $("overview-dist-canvas");
    if (!canvas) return;
    const { ctx, width, height } = prepareHiDpiCanvas(canvas);

    let pass = 0;
    let reject = 0;
    let ood = 0;
    if (countsOverride) {
      pass = countsOverride.pass;
      reject = countsOverride.reject;
      ood = countsOverride.ood;
    } else if (state.statsCounts) {
      pass = state.statsCounts.pass;
      reject = state.statsCounts.reject;
      ood = state.statsCounts.ood;
    } else {
      state.historyItems.forEach((it) => {
        const v = String(it.verdict || "").toUpperCase();
        if (v === "PASS") pass += 1;
        else if (v === "REJECT") reject += 1;
        else if (v === "OOD") ood += 1;
      });
    }

    const total = pass + reject + ood;
    if (total === 0) {
      const cx = width / 2;
      const cy = height / 2;
      const radius = Math.min(width, height) * 0.34;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.lineWidth = 22;
      const ringColor =
        getComputedStyle(document.documentElement).getPropertyValue("--border-strong").trim() ||
        "#cbd5e1";
      ctx.strokeStyle = ringColor;
      ctx.stroke();

      const textColor =
        getComputedStyle(document.documentElement).getPropertyValue("--text-secondary").trim() ||
        "#64748b";
      ctx.fillStyle = textColor;
      ctx.font = '13px "Inter", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("No inspections yet", cx, cy);
      return;
    }

    const segments = [
      { value: pass, color: "#10b981" },
      { value: reject, color: "#ef4444" },
      { value: ood, color: "#f59e0b" },
    ];

    const cx = width / 2;
    const cy = height / 2;
    const radius = Math.min(width, height) * 0.34;
    let angle = -Math.PI / 2;

    segments.forEach((seg) => {
      if (seg.value <= 0) return;
      const slice = (seg.value / total) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, angle, angle + slice);
      ctx.lineWidth = 24;
      ctx.strokeStyle = seg.color;
      ctx.stroke();
      angle += slice;
    });

    ctx.fillStyle = "#e2e8f0";
    ctx.font = 'bold 20px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(total), cx, cy - 8);
    ctx.fillStyle = "#94a3b8";
    ctx.font = '11px "Inter", system-ui, sans-serif';
    ctx.fillText("TOTAL", cx, cy + 14);
  }

  function drawLatencyBreakdownChart(data) {
    const canvas = $("analytics-latency-canvas");
    if (!canvas) return;
    const { ctx, width, height } = prepareHiDpiCanvas(canvas);

    if (!data) {
      drawEmptyChartMessage(ctx, width, height, "Not measured yet");
      return;
    }

    const bars = [
      { label: "Preprocess", val: data.avg_preprocess_latency_ms, color: "#38bdf8" },
      { label: "Inference", val: data.avg_inference_latency_ms, color: "#818cf8" },
      { label: "Scoring", val: data.avg_scoring_latency_ms, color: "#10b981" },
    ].filter((b) => typeof b.val === "number" && Number.isFinite(b.val));

    if (bars.length === 0) {
      drawEmptyChartMessage(ctx, width, height, "Not measured yet");
      return;
    }

    const maxVal = Math.max(...bars.map((b) => b.val), 1);
    const padL = 96;
    const padR = 54;
    const padT = 28;
    const barH = 32;
    const gap = 22;
    const plotW = Math.max(80, width - padL - padR);

    bars.forEach((b, idx) => {
      const y = padT + idx * (barH + gap);
      const w = (b.val / maxVal) * plotW;

      ctx.fillStyle = "#94a3b8";
      ctx.font = '12px "Inter", system-ui, sans-serif';
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(b.label, padL - 12, y + barH / 2);

      ctx.fillStyle = "#162033";
      ctx.fillRect(padL, y, plotW, barH);

      ctx.fillStyle = b.color;
      ctx.fillRect(padL, y, Math.max(2, w), barH);

      ctx.fillStyle = "#e2e8f0";
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.textAlign = "left";
      ctx.fillText(`${b.val.toFixed(1)} ms`, padL + w + 8, y + barH / 2);
    });
  }

  function drawScoreTrendChart(series) {
    const canvas = $("analytics-trend-canvas");
    if (!canvas) return;
    const { ctx, width, height } = prepareHiDpiCanvas(canvas);

    if (!Array.isArray(series) || series.length === 0) {
      drawEmptyChartMessage(ctx, width, height, "Not measured yet");
      return;
    }

    const values = series
      .map((pt) => (typeof pt === "number" ? pt : pt && pt.anomaly_score))
      .filter((v) => typeof v === "number" && Number.isFinite(v));

    if (values.length === 0) {
      drawEmptyChartMessage(ctx, width, height, "Not measured yet");
      return;
    }

    const pad = { l: 42, r: 16, t: 20, b: 28 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;
    const minV = Math.min(0, ...values);
    const maxV = Math.max(...values, 1e-6);
    const span = maxV - minV || 1;

    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(width - pad.r, y);
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    values.forEach((v, idx) => {
      const x = pad.l + (values.length === 1 ? plotW / 2 : (idx / (values.length - 1)) * plotW);
      const y = pad.t + plotH - ((v - minV) / span) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    values.forEach((v, idx) => {
      const x = pad.l + (values.length === 1 ? plotW / 2 : (idx / (values.length - 1)) * plotW);
      const y = pad.t + plotH - ((v - minV) / span) * plotH;
      ctx.beginPath();
      ctx.fillStyle = "#38bdf8";
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // =========================================================================
  // Live Inspection Section
  // =========================================================================

  function setInspectFrame(blob, name, imgElement) {
    state.inspect.selectedBlob = blob;
    state.inspect.selectedName = name;
    state.inspect.originalImage = imgElement;
    state.inspect.lastResult = null;
    state.inspect.processedImage = null;
    state.inspect.heatmapImage = null;

    $("inspect-file-meta").textContent = `${name} (${Math.round(blob.size / 1024)} KB)`;
    $("inspect-input-dims").textContent = `${imgElement.naturalWidth || imgElement.width}×${
      imgElement.naturalHeight || imgElement.height
    }`;
    $("btn-run-inspect").disabled = false;
    hideInlineAlert($("inspect-error-box"));

    drawImageToCanvas($("inspect-original-canvas"), imgElement);
    setHidden($("inspect-original-empty"), true);

    clearResultCanvas();
    resetInspectTelemetry();
  }

  function drawImageToCanvas(canvas, img) {
    const w = img.naturalWidth || img.videoWidth || img.width || 448;
    const h = img.naturalHeight || img.videoHeight || img.height || 336;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
  }

  function clearResultCanvas() {
    const canvas = $("inspect-result-canvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setHidden($("inspect-result-empty"), false);
  }

  function resetInspectTelemetry() {
    const banner = $("inspect-verdict-banner");
    banner.className = "verdict-banner neutral";
    $("inspect-verdict-text").textContent = "READY TO INSPECT";
    $("inspect-score").textContent = "—";
    $("inspect-severity").textContent = "—";
    $("inspect-glare-pct").textContent = "—";
    $("inspect-glare-warn").textContent = "—";
    $("inspect-latency").textContent = "—";
    $("inspect-box-count").textContent = "—";
    setHidden($("inspect-glare-banner"), true);
    $("inspect-bbox-list").innerHTML = '<li class="muted">Click "Inspect Image" to run analysis.</li>';
  }

  async function handleInspectFileSelection(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showInlineAlert($("inspect-error-box"), "Please select a valid image file (PNG, JPG, BMP, WebP).", "error");
      return;
    }

    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageFromSource(url);
      stopInspectCamera({ keepMessage: true });
      hideInlineAlert($("inspect-camera-msg"));
      setInspectFrame(file, file.name, img);
    } catch (err) {
      showInlineAlert($("inspect-error-box"), err.message || "Could not decode image.", "error");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function isDroidCamLabel(label) {
    return /droidcam/i.test(String(label || ""));
  }

  function isIntegratedCameraLabel(label) {
    return /integrated|built-in|webcam|facetime|hd camera|easycamera|laptop/i.test(
      String(label || "")
    );
  }

  function formatCameraOptionLabel(device, index) {
    const raw = (device && device.label ? device.label : "").trim();
    if (isDroidCamLabel(raw)) {
      return `DroidCam (Android Phone) — ${raw}`;
    }
    if (isIntegratedCameraLabel(raw)) {
      return `Laptop Integrated Camera — ${raw}`;
    }
    if (raw) {
      return raw;
    }
    return `Camera ${index + 1} (Grant permission to view name)`;
  }

  function sortCamerasDroidCamFirst(devices) {
    return [...devices].sort((a, b) => {
      const aDroid = isDroidCamLabel(a.label) ? 0 : 1;
      const bDroid = isDroidCamLabel(b.label) ? 0 : 1;
      return aDroid - bDroid;
    });
  }

  function updateInspectCameraStatus(activeTrackLabel = null) {
    const dot = $("inspect-cam-dot");
    const connText = $("inspect-cam-conn-text");
    const nameEl = $("inspect-cam-selected-name");
    const liveBadge = $("inspect-live-badge");

    const isStreaming = Boolean(state.inspect.stream);
    const selectedDev = state.inspect.devices.find(
      (d) => d.deviceId === state.inspect.selectedDeviceId
    );
    const selectedIdx = state.inspect.devices.findIndex(
      (d) => d.deviceId === state.inspect.selectedDeviceId
    );
    const displayLabel = activeTrackLabel
      ? isDroidCamLabel(activeTrackLabel)
        ? `DroidCam (Android Phone) — ${activeTrackLabel}`
        : isIntegratedCameraLabel(activeTrackLabel)
        ? `Laptop Integrated Camera — ${activeTrackLabel}`
        : activeTrackLabel
      : selectedDev
      ? formatCameraOptionLabel(selectedDev, Math.max(0, selectedIdx))
      : "No camera selected";

    nameEl.textContent = displayLabel;

    if (isStreaming) {
      setIndicator(dot, "online");
      connText.textContent = "Connected · Live Streaming";
      setHidden(liveBadge, false);
    } else {
      setIndicator(dot, "offline");
      connText.textContent = selectedDev ? "Disconnected (Ready)" : "Disconnected";
      setHidden(liveBadge, true);
    }
  }

  function renderCameraSelectOptions() {
    const select = $("inspect-camera-select");
    if (!select) return;
    select.innerHTML = "";

    if (state.inspect.devices.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No video cameras detected";
      select.appendChild(opt);
      select.disabled = true;
      return;
    }

    select.disabled = false;
    state.inspect.devices.forEach((dev, idx) => {
      const opt = document.createElement("option");
      opt.value = dev.deviceId;
      opt.textContent = formatCameraOptionLabel(dev, idx);
      if (dev.deviceId === state.inspect.selectedDeviceId) {
        opt.selected = true;
      }
      select.appendChild(opt);
    });
  }

  async function refreshCameraDevices({ requestPermission = false, preferDroidCam = true } = {}) {
    if (
      !navigator.mediaDevices ||
      !navigator.mediaDevices.enumerateDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      state.inspect.devices = [];
      state.inspect.selectedDeviceId = "";
      renderCameraSelectOptions();
      updateInspectCameraStatus();
      showInlineAlert(
        $("inspect-camera-msg"),
        "Browser camera API (getUserMedia/enumerateDevices) is unsupported in this context (requires HTTPS or localhost).",
        "warn"
      );
      return [];
    }

    try {
      let allDevices = await navigator.mediaDevices.enumerateDevices();
      let videoDevices = allDevices.filter((d) => d.kind === "videoinput");
      let hasLabels = videoDevices.some((d) => Boolean(d.label && d.label.trim()));

      if (requestPermission && (!hasLabels || videoDevices.length === 0)) {
        const permStream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
        permStream.getTracks().forEach((t) => t.stop());
        allDevices = await navigator.mediaDevices.enumerateDevices();
        videoDevices = allDevices.filter((d) => d.kind === "videoinput");
        hasLabels = videoDevices.some((d) => Boolean(d.label && d.label.trim()));
      }

      const sorted = sortCamerasDroidCamFirst(videoDevices);
      state.inspect.devices = sorted;

      const droidCam = sorted.find((d) => isDroidCamLabel(d.label));
      const currentStillExists = sorted.some(
        (d) => d.deviceId === state.inspect.selectedDeviceId && d.deviceId !== ""
      );

      if (preferDroidCam && droidCam && (!state.inspect.userManuallySelected || !currentStillExists)) {
        state.inspect.selectedDeviceId = droidCam.deviceId;
      } else if (!currentStillExists) {
        state.inspect.selectedDeviceId = sorted.length > 0 ? sorted[0].deviceId : "";
      }

      renderCameraSelectOptions();
      const activeTrack =
        state.inspect.stream && state.inspect.stream.getVideoTracks
          ? state.inspect.stream.getVideoTracks()[0]
          : null;
      updateInspectCameraStatus(activeTrack ? activeTrack.label : null);

      if (!state.inspect.stream) {
        if (sorted.length === 0) {
          showInlineAlert(
            $("inspect-camera-msg"),
            "DroidCam not detected. Connect your phone using DroidCam Windows Client or upload an image.",
            "warn"
          );
        } else if (hasLabels && !droidCam) {
          showInlineAlert(
            $("inspect-camera-msg"),
            "DroidCam not detected. Connect your phone using DroidCam Windows Client.",
            "warn"
          );
        } else if (droidCam) {
          showInlineAlert(
            $("inspect-camera-msg"),
            `DroidCam detected (${droidCam.label}). Ready to stream from your Android phone.`,
            "info"
          );
        } else {
          showInlineAlert(
            $("inspect-camera-msg"),
            "Camera access permission is required to read camera names and detect DroidCam. Click 'Detect Cameras' or 'Start Camera'.",
            "info"
          );
        }
      }

      return sorted;
    } catch (err) {
      updateInspectCameraStatus();
      showInlineAlert(
        $("inspect-camera-msg"),
        formatCameraErrorMessage(err),
        "error"
      );
      return [];
    }
  }

  function formatCameraErrorMessage(err) {
    const name = (err && err.name) || "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return "Camera permission denied. Allow camera access in Chrome/Edge site settings and try again.";
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return "Selected camera is unavailable or disconnected. Reconnect DroidCam Windows Client or select another camera.";
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      return "Camera is busy or locked by another application. Close other apps using DroidCam/webcam and retry.";
    }
    if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
      return "Selected camera deviceId is no longer available. Refreshing camera list...";
    }
    return `Unable to access camera: ${(err && err.message) || "Unknown camera error."}`;
  }

  async function startInspectCamera(overrideDeviceId = null) {
    hideInlineAlert($("inspect-error-box"));
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showInlineAlert(
        $("inspect-camera-msg"),
        "Browser camera API (getUserMedia) is not supported in this browser or context (requires HTTPS or localhost).",
        "warn"
      );
      return;
    }

    stopInspectCamera({ keepMessage: true });

    try {
      const hasKnownLabels = state.inspect.devices.some((d) => Boolean(d.label && d.label.trim()));
      if (!overrideDeviceId && !hasKnownLabels) {
        await refreshCameraDevices({ requestPermission: true, preferDroidCam: true });
      }

      const targetDeviceId =
        typeof overrideDeviceId === "string" ? overrideDeviceId : state.inspect.selectedDeviceId;

      const videoConstraint = targetDeviceId
        ? { deviceId: { exact: targetDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } };

      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });

      state.inspect.stream = stream;
      const track = stream.getVideoTracks ? stream.getVideoTracks()[0] : null;
      const settings = track && track.getSettings ? track.getSettings() : {};
      if (settings.deviceId) {
        state.inspect.selectedDeviceId = settings.deviceId;
      }

      const video = $("inspect-video");
      video.srcObject = stream;
      if (typeof video.play === "function") {
        video.play().catch(() => {});
      }
      setHidden(video, false);
      setHidden($("inspect-original-canvas"), true);
      setHidden($("inspect-original-empty"), true);
      $("btn-inspect-cam-start").disabled = true;
      $("btn-inspect-cam-stop").disabled = false;
      $("btn-inspect-capture").disabled = false;

      await refreshCameraDevices({ requestPermission: false, preferDroidCam: false });
      updateInspectCameraStatus(track ? track.label : null);

      const activeName = (track && track.label) || "Selected camera";
      if (isDroidCamLabel(activeName)) {
        showInlineAlert(
          $("inspect-camera-msg"),
          `Streaming live from DroidCam (${activeName}). Click 'Capture Frame' to freeze an inspection frame.`,
          "success"
        );
      } else {
        const droidPresent = state.inspect.devices.some((d) => isDroidCamLabel(d.label));
        const suffix = droidPresent
          ? ""
          : " (DroidCam not detected — connect your phone using DroidCam Windows Client.)";
        showInlineAlert(
          $("inspect-camera-msg"),
          `Streaming live from ${activeName}.${suffix}`,
          droidPresent ? "info" : "warn"
        );
      }
    } catch (err) {
      stopInspectCamera({ keepMessage: true });
      showInlineAlert($("inspect-camera-msg"), formatCameraErrorMessage(err), "error");
      if (err && (err.name === "OverconstrainedError" || err.name === "NotFoundError")) {
        refreshCameraDevices({ requestPermission: false, preferDroidCam: true });
      }
    }
  }

  function stopInspectCamera(opts = {}) {
    if (state.inspect.stream) {
      state.inspect.stream.getTracks().forEach((t) => t.stop());
      state.inspect.stream = null;
    }
    const video = $("inspect-video");
    video.srcObject = null;
    setHidden(video, true);
    setHidden($("inspect-original-canvas"), false);
    if (!state.inspect.originalImage) {
      setHidden($("inspect-original-empty"), false);
    }
    $("btn-inspect-cam-start").disabled = false;
    $("btn-inspect-cam-stop").disabled = true;
    $("btn-inspect-capture").disabled = true;
    updateInspectCameraStatus(null);
    if (!opts.keepMessage) {
      showInlineAlert($("inspect-camera-msg"), "Camera disconnected.", "info");
    }
  }

  async function switchInspectCamera(newDeviceId) {
    state.inspect.selectedDeviceId = newDeviceId;
    state.inspect.userManuallySelected = true;
    const wasStreaming = Boolean(state.inspect.stream);
    if (wasStreaming) {
      stopInspectCamera({ keepMessage: true });
      await startInspectCamera(newDeviceId);
    } else {
      updateInspectCameraStatus(null);
    }
  }

  async function captureInspectFrame() {
    const video = $("inspect-video");
    if (!state.inspect.stream || !video.videoWidth) {
      showInlineAlert($("inspect-error-box"), "Camera feed is not ready yet.", "warn");
      return;
    }

    const activeTrack = state.inspect.stream.getVideoTracks
      ? state.inspect.stream.getVideoTracks()[0]
      : null;
    const activeLabel = (activeTrack && activeTrack.label) || "";
    const prefix = isDroidCamLabel(activeLabel) ? "droidcam_capture" : "camera_capture";

    const canvas = $("inspect-original-canvas");
    drawImageToCanvas(canvas, video);
    try {
      const blob = await canvasToPngBlob(canvas);
      const url = URL.createObjectURL(blob);
      const img = await loadImageFromSource(url);
      URL.revokeObjectURL(url);
      stopInspectCamera({ keepMessage: true });
      setInspectFrame(blob, `${prefix}_${Date.now()}.png`, img);
      showInlineAlert(
        $("inspect-camera-msg"),
        `Captured frame from ${activeLabel || "selected camera"}. Click 'Inspect Image' to analyze.`,
        "info"
      );
    } catch (err) {
      showInlineAlert($("inspect-error-box"), err.message || "Failed to capture frame.", "error");
    }
  }

  async function runInspection() {
    if (!state.inspect.selectedBlob || state.inspect.isRunning) return;

    state.inspect.isRunning = true;
    $("btn-run-inspect").disabled = true;
    setHidden($("inspect-loading"), false);
    hideInlineAlert($("inspect-error-box"));

    try {
      const sku = $("inspect-product-input").value;
      const result = await inspectImageRequest(
        state.inspect.selectedBlob,
        state.inspect.selectedName,
        sku
      );

      state.inspect.lastResult = result;
      state.inspect.processedImage = result.processed_image
        ? await loadImageFromSource(result.processed_image).catch(() => null)
        : null;
      state.inspect.heatmapImage = result.heatmap_image
        ? await loadImageFromSource(result.heatmap_image).catch(() => null)
        : null;

      applyInspectionResult(result);
      renderInspectionOverlay();
      refreshAllStatus();
    } catch (err) {
      const isUncalibrated = err && err.status === 409;
      showInlineAlert(
        $("inspect-error-box"),
        isUncalibrated
          ? "System is not calibrated yet. Open the Calibration tab to enroll normal frames first."
          : `Inspection failed: ${err.message}`,
        isUncalibrated ? "warn" : "error"
      );
      const banner = $("inspect-verdict-banner");
      banner.className = isUncalibrated ? "verdict-banner warn" : "verdict-banner reject";
      $("inspect-verdict-text").textContent = isUncalibrated
        ? "CALIBRATION REQUIRED"
        : err && err.status
        ? `ERROR (${err.status})`
        : "BACKEND UNAVAILABLE";
      const vIcon = $("inspect-verdict-icon");
      if (vIcon) {
        vIcon.innerHTML = isUncalibrated
          ? GATING_STATE_ICONS.GLARE
          : GATING_STATE_ICONS.REJECT;
      }
    } finally {
      state.inspect.isRunning = false;
      $("btn-run-inspect").disabled = !state.inspect.selectedBlob;
      setHidden($("inspect-loading"), true);
    }
  }

  const GATING_STATE_ICONS = {
    PASS: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.8-5"/></svg>',
    REJECT: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><path d="M15 9l-6 6M9 9l6 6"/></svg>',
    OOD: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="12 2 22 12 12 22 2 12 12 2"/><path d="M9.5 9.5a2.5 2.5 0 0 1 4.5 1.5c0 1.5-2 2-2 3.2"/><circle cx="12" cy="17.2" r="0.8" fill="currentColor"/></svg>',
    GLARE: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M10.3 3.8L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.8a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>',
    INTRUSION: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M10.3 3.8L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.8a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>',
    SETTLING: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><path d="M10 9v6M14 9v6"/></svg>',
    "NO OBJECT": '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-dasharray="3 3"><circle cx="12" cy="12" r="9"/></svg>',
  };

  function getStateVisualMeta(stateName) {
    const key = String(stateName || "UNKNOWN").toUpperCase();
    const cls =
      key === "PASS"
        ? "pass"
        : key === "REJECT"
        ? "reject"
        : key === "OOD"
        ? "ood"
        : key === "GLARE" || key === "INTRUSION" || key === "SETTLING"
        ? "warn"
        : "neutral";
    return {
      key,
      cls,
      icon: GATING_STATE_ICONS[key] || GATING_STATE_ICONS["NO OBJECT"],
    };
  }

  function applyTheme(themeName) {
    const theme = themeName === "dark" ? "dark" : "light";
    if (theme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    try {
      window.localStorage.setItem("saboteur-theme", theme);
    } catch (_) {
      // Ignore storage errors in private browsing
    }
    const iconEl = $("theme-toggle-icon");
    const labelEl = $("theme-toggle-label");
    if (iconEl) iconEl.textContent = theme === "dark" ? "☀" : "☾";
    if (labelEl) labelEl.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    drawVerdictDistributionChart();
  }

  function initTheme() {
    let saved = "light";
    try {
      saved = window.localStorage.getItem("saboteur-theme") || "light";
    } catch (_) {
      saved = "light";
    }
    applyTheme(saved);
  }

  function applyInspectionResult(res) {
    const verdict = String(res.verdict || "UNKNOWN").toUpperCase();
    const gatingKey = String(res.gating_state || verdict).toUpperCase();
    const meta = getStateVisualMeta(gatingKey);

    const banner = $("inspect-verdict-banner");
    banner.className = `verdict-banner ${meta.cls}`;
    $("inspect-verdict-text").textContent = gatingKey;
    const vIcon = $("inspect-verdict-icon");
    if (vIcon) vIcon.innerHTML = meta.icon;

    const hdrPill = $("hdr-gating-pill");
    const hdrIcon = $("hdr-gating-icon");
    const hdrState = $("hdr-gating-state");
    if (hdrPill) hdrPill.className = `gating-pill ${meta.cls}`;
    if (hdrIcon) hdrIcon.innerHTML = meta.icon;
    if (hdrState) hdrState.textContent = gatingKey;

    const sig = (res.gating && res.gating.signals) || {};
    if ($("hud-score")) $("hud-score").textContent = formatNumber(res.anomaly_score, 4) ?? "—";
    if ($("hud-timg")) $("hud-timg").textContent = formatNumber(sig.t_img ?? (res.thresholds && res.thresholds.reject), 4) ?? "—";
    if ($("hud-cls")) $("hud-cls").textContent = sig.cls_similarity != null ? formatNumber(sig.cls_similarity, 3) : "—";
    if ($("hud-fanom")) $("hud-fanom").textContent = formatNumber(res.anomalous_patch_ratio, 2) ?? "—";
    if ($("hud-glare")) $("hud-glare").textContent = formatNumber(res.glare_percentage, 1) != null ? `${formatNumber(res.glare_percentage, 1)}%` : "—";
    if ($("rail-timg")) $("rail-timg").textContent = formatNumber(sig.t_img ?? (res.thresholds && res.thresholds.reject), 4) ?? "—";

    $("inspect-score").textContent = formatNumber(res.anomaly_score, 4) ?? "—";
    $("inspect-severity").textContent = res.severity || "NONE";

    const glarePct = formatNumber(res.glare_percentage, 2);
    $("inspect-glare-pct").textContent = glarePct !== null ? `${glarePct}%` : "—";
    const glareWarn = Boolean(res.glare_warning);
    $("inspect-glare-warn").textContent = glareWarn ? "WARNING" : "OK";
    setHidden($("inspect-glare-banner"), !glareWarn);

    const totalLat =
      typeof res.latency_ms === "number"
        ? res.latency_ms
        : res.latency_ms && res.latency_ms.total;
    $("inspect-latency").textContent =
      formatNumber(totalLat, 1) !== null ? `${formatNumber(totalLat, 1)} ms` : "—";

    const boxes = Array.isArray(res.bounding_boxes) ? res.bounding_boxes : [];
    $("inspect-box-count").textContent = String(boxes.length);

    const listEl = $("inspect-bbox-list");
    if (boxes.length === 0) {
      listEl.innerHTML = '<li class="muted">No suspicious bounding boxes detected.</li>';
    } else {
      listEl.innerHTML = boxes
        .map((box, i) => {
          const score = formatNumber(box.score, 3) ?? "—";
          return `<li class="bbox-item">
            <span>#${i + 1} ${escapeHtml(box.label || "Region")} (${Math.round(box.x)}, ${Math.round(box.y)}, ${Math.round(box.w)}×${Math.round(box.h)})</span>
            <span class="mono">${escapeHtml(score)}</span>
          </li>`;
        })
        .join("");
    }
  }

  function jetColor(norm) {
    const v = Math.max(0, Math.min(1, norm));
    const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3))));
    const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2))));
    const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1))));
    return [r, g, b];
  }

  function renderInspectionOverlay() {
    const res = state.inspect.lastResult;
    const baseImg = state.inspect.processedImage || state.inspect.originalImage;
    if (!res || !baseImg) return;

    const canvas = $("inspect-result-canvas");
    drawImageToCanvas(canvas, baseImg);
    setHidden($("inspect-result-empty"), true);

    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const showHeatmap = $("toggle-heatmap").checked;
    const showBoxes = $("toggle-boxes").checked;
    const opacity = Number($("heatmap-opacity").value) / 100;

    if (showHeatmap && opacity > 0) {
      if (state.inspect.heatmapImage) {
        ctx.save();
        ctx.globalAlpha = opacity;
        ctx.drawImage(state.inspect.heatmapImage, 0, 0, w, h);
        ctx.restore();
      } else if (Array.isArray(res.heatmap_grid) && res.heatmap_grid.length > 0) {
        const rows = res.heatmap_grid.length;
        const cols = Array.isArray(res.heatmap_grid[0]) ? res.heatmap_grid[0].length : 0;
        if (cols > 0) {
          const off = document.createElement("canvas");
          off.width = cols;
          off.height = rows;
          const offCtx = off.getContext("2d");
          const imgData = offCtx.createImageData(cols, rows);
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const val = Number(res.heatmap_grid[r][c]) || 0;
              const [cr, cg, cb] = jetColor(val);
              const idx = (r * cols + c) * 4;
              imgData.data[idx] = cr;
              imgData.data[idx + 1] = cg;
              imgData.data[idx + 2] = cb;
              imgData.data[idx + 3] = val < 0.15 ? 0 : Math.round(255 * Math.min(1, val));
            }
          }
          offCtx.putImageData(imgData, 0, 0);
          ctx.save();
          ctx.imageSmoothingEnabled = true;
          ctx.globalAlpha = opacity;
          ctx.drawImage(off, 0, 0, w, h);
          ctx.restore();
        }
      }
    }

    if (showBoxes && Array.isArray(res.bounding_boxes)) {
      const refW = res.image_width || w;
      const refH = res.image_height || h;
      const sx = w / refW;
      const sy = h / refH;
      const verdict = String(res.verdict || "").toUpperCase();
      const strokeColor = verdict === "OOD" ? "#f59e0b" : "#ef4444";

      ctx.save();
      ctx.lineWidth = Math.max(2, Math.round(w / 220));
      ctx.font = `600 ${Math.max(12, Math.round(w / 32))}px "JetBrains Mono", monospace`;

      res.bounding_boxes.forEach((box) => {
        const bx = box.x * sx;
        const by = box.y * sy;
        const bw = box.w * sx;
        const bh = box.h * sy;
        ctx.strokeStyle = strokeColor;
        ctx.strokeRect(bx, by, bw, bh);

        const label = `${box.label || "Anomaly"}${
          typeof box.score === "number" ? ` ${box.score.toFixed(2)}` : ""
        }`;
        const textW = ctx.measureText(label).width + 10;
        const labelY = Math.max(18, by);
        ctx.fillStyle = strokeColor;
        ctx.fillRect(bx, labelY - 18, textW, 18);
        ctx.fillStyle = "#0b0f17";
        ctx.fillText(label, bx + 5, labelY - 4);
      });
      ctx.restore();
    }
  }

  // =========================================================================
  // Calibration Section (15s Capture + Backend Confirmation)
  // =========================================================================

  function addCalibrationSample(blob, name) {
    const url = URL.createObjectURL(blob);
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    state.calibrate.samples.push({ id, blob, url, name });
    renderCalibrationSamples();
  }

  function removeCalibrationSample(id) {
    const idx = state.calibrate.samples.findIndex((s) => s.id === id);
    if (idx === -1) return;
    URL.revokeObjectURL(state.calibrate.samples[idx].url);
    state.calibrate.samples.splice(idx, 1);
    renderCalibrationSamples();
  }

  function clearCalibrationSamples() {
    state.calibrate.samples.forEach((s) => URL.revokeObjectURL(s.url));
    state.calibrate.samples = [];
    renderCalibrationSamples();
    updateCalibrationProgress(0, "Ready to collect defect-free frames");
  }

  function renderCalibrationSamples() {
    const count = state.calibrate.samples.length;
    $("cal-frame-count").textContent = String(count);
    $("btn-cal-submit").disabled = count === 0 || state.calibrate.isCapturing15s || state.calibrate.isSubmitting;

    const grid = $("cal-sample-grid");
    if (count === 0) {
      grid.innerHTML =
        '<div class="empty-state">No normal samples queued yet. Upload 2+ defect-free images or start 15s camera capture.</div>';
      return;
    }

    grid.innerHTML = state.calibrate.samples
      .map(
        (s) => `
        <div class="sample-thumb" title="${escapeHtml(s.name)}">
          <img src="${s.url}" alt="${escapeHtml(s.name)}" />
          <button type="button" class="sample-remove" data-remove-sample="${s.id}" aria-label="Remove sample ${escapeHtml(s.name)}">×</button>
        </div>`
      )
      .join("");
  }

  function updateCalibrationProgress(elapsedMs, label) {
    const clamped = Math.min(CALIBRATION_DURATION_MS, Math.max(0, elapsedMs));
    const pct = Math.round((clamped / CALIBRATION_DURATION_MS) * 100);
    $("cal-progress-fill").style.width = `${pct}%`;
    $("cal-progress-bar-wrap").setAttribute("aria-valuenow", String(pct));
    $("cal-timer-label").textContent = `${(clamped / 1000).toFixed(1)}s / 15.0s`;
    if (label) {
      $("cal-progress-label").textContent = label;
    }
  }

  function setCalibrationStatusBadge(text, badgeClass) {
    const badge = $("cal-status-badge");
    badge.className = `badge ${badgeClass}`;
    badge.textContent = text;
  }

  async function startCalCamera() {
    hideInlineAlert($("cal-feedback"));
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showInlineAlert(
        $("cal-feedback"),
        "Browser camera API (getUserMedia) is unavailable. Use 'Upload Normal Samples' instead.",
        "warn"
      );
      return;
    }
    try {
      const calCamConstraint = state.inspect.selectedDeviceId
        ? { deviceId: { exact: state.inspect.selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } };
      const stream = await navigator.mediaDevices.getUserMedia({
        video: calCamConstraint,
        audio: false,
      });
      state.calibrate.stream = stream;
      const video = $("cal-video");
      video.srcObject = stream;
      setHidden(video, false);
      setHidden($("cal-camera-placeholder"), true);
      $("btn-cal-cam-start").disabled = true;
      $("btn-cal-cam-stop").disabled = false;
      $("btn-cal-snap").disabled = false;
      $("btn-cal-15s").disabled = false;
      if ($("btn-cal-empty-mat")) $("btn-cal-empty-mat").disabled = false;
    } catch (err) {
      showInlineAlert(
        $("cal-feedback"),
        `Unable to start calibration camera: ${err.message || "Permission denied."}`,
        "error"
      );
    }
  }

  function stopCalCamera() {
    stop15sCapture(false);
    if (state.calibrate.stream) {
      state.calibrate.stream.getTracks().forEach((t) => t.stop());
      state.calibrate.stream = null;
    }
    const video = $("cal-video");
    video.srcObject = null;
    setHidden(video, true);
    setHidden($("cal-camera-placeholder"), false);
    $("btn-cal-cam-start").disabled = false;
    $("btn-cal-cam-stop").disabled = true;
    $("btn-cal-snap").disabled = true;
    $("btn-cal-15s").disabled = true;
  }

  async function captureSingleCalFrame() {
    const video = $("cal-video");
    if (!state.calibrate.stream || !video.videoWidth) return;
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    tempCanvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await canvasToPngBlob(tempCanvas);
    addCalibrationSample(blob, `cal_cam_${state.calibrate.samples.length + 1}.png`);
  }

  function start15sCapture() {
    if (!state.calibrate.stream || state.calibrate.isCapturing15s) return;

    hideInlineAlert($("cal-feedback"));
    state.calibrate.isCapturing15s = true;
    state.calibrate.captureStartMs = performance.now();
    setCalibrationStatusBadge("CAPTURING", "badge-ood");
    $("btn-cal-15s").disabled = true;
    $("btn-cal-snap").disabled = true;
    $("btn-cal-submit").disabled = true;
    updateCalibrationProgress(0, "Capturing defect-free frames over 15 seconds...");

    captureSingleCalFrame().catch(() => {});

    state.calibrate.captureTimerId = window.setInterval(() => {
      const elapsed = performance.now() - state.calibrate.captureStartMs;
      if (elapsed >= CALIBRATION_DURATION_MS) {
        stop15sCapture(true);
        return;
      }
      captureSingleCalFrame().catch(() => {});
    }, CALIBRATION_CAPTURE_INTERVAL_MS);

    const tick = () => {
      if (!state.calibrate.isCapturing15s) return;
      const elapsed = performance.now() - state.calibrate.captureStartMs;
      if (elapsed >= CALIBRATION_DURATION_MS) {
        stop15sCapture(true);
        return;
      }
      updateCalibrationProgress(elapsed, "Capturing defect-free frames over 15 seconds...");
      state.calibrate.progressRafId = window.requestAnimationFrame(tick);
    };
    state.calibrate.progressRafId = window.requestAnimationFrame(tick);
  }

  function stop15sCapture(completed) {
    if (state.calibrate.captureTimerId) {
      window.clearInterval(state.calibrate.captureTimerId);
      state.calibrate.captureTimerId = null;
    }
    if (state.calibrate.progressRafId) {
      window.cancelAnimationFrame(state.calibrate.progressRafId);
      state.calibrate.progressRafId = null;
    }
    if (!state.calibrate.isCapturing15s) return;

    state.calibrate.isCapturing15s = false;
    $("btn-cal-15s").disabled = !state.calibrate.stream;
    $("btn-cal-snap").disabled = !state.calibrate.stream;
    renderCalibrationSamples();

    if (completed) {
      updateCalibrationProgress(
        CALIBRATION_DURATION_MS,
        "15s capture finished — submit samples to backend to confirm calibration"
      );
      setCalibrationStatusBadge("AWAITING BACKEND", "badge-ood");
    } else {
      updateCalibrationProgress(0, "Capture stopped");
      setCalibrationStatusBadge("IDLE", "badge-neutral");
    }
  }

  async function submitCalibration() {
    const sku = $("cal-sku-input").value.trim();
    if (!sku) {
      showInlineAlert($("cal-feedback"), "Please enter a Product / SKU name before calibrating.", "warn");
      $("cal-sku-input").focus();
      return;
    }
    if (state.calibrate.samples.length === 0) {
      showInlineAlert($("cal-feedback"), "Collect or upload normal frames before calibrating.", "warn");
      return;
    }

    state.calibrate.isSubmitting = true;
    $("btn-cal-submit").disabled = true;
    setCalibrationStatusBadge("CALIBRATING...", "badge-ood");
    showInlineAlert(
      $("cal-feedback"),
      `Uploading ${state.calibrate.samples.length} normal frames for '${sku}' to backend...`,
      "info"
    );

    try {
      const response = await calibrateNormalSamplesRequest(sku, state.calibrate.samples);
      if (!response || response.calibrated !== true) {
        throw new Error("Backend did not confirm calibration success.");
      }
      state.calibrate.confirmedInfo = response;
      renderConfirmedCalibrationDetails(response);
      setCalibrationStatusBadge("CONFIRMED", "badge-pass");
      showInlineAlert(
        $("cal-feedback"),
        `Calibration confirmed by backend for '${response.product_name || sku}' (Generation ${
          response.generation_id || "active"
        }).`,
        "success"
      );
      refreshAllStatus();
    } catch (err) {
      setCalibrationStatusBadge("FAILED", "badge-reject");
      $("cal-detail-state").textContent = "Failed / Unconfirmed";
      showInlineAlert(
        $("cal-feedback"),
        `Calibration not confirmed: ${err.message}`,
        "error"
      );
    } finally {
      state.calibrate.isSubmitting = false;
      renderCalibrationSamples();
    }
  }

  function renderConfirmedCalibrationDetails(cal) {
    $("cal-gen-badge").textContent = cal.generation_id || "Confirmed";
    $("cal-detail-state").textContent = "Confirmed by backend";
    $("cal-detail-sku").textContent = cal.product_name || "—";
    $("cal-detail-gen").textContent = cal.generation_id || "—";

    if (cal.num_training_frames != null || cal.num_holdout_frames != null) {
      $("cal-detail-frames").textContent = `${cal.num_training_frames ?? "—"} train / ${
        cal.num_holdout_frames ?? "—"
      } holdout`;
    } else {
      $("cal-detail-frames").textContent = "—";
    }

    if (cal.vectors_per_layer) {
      const b8 = cal.vectors_per_layer["8"] ?? cal.vectors_per_layer[8] ?? "—";
      const b11 = cal.vectors_per_layer["11"] ?? cal.vectors_per_layer[11] ?? "—";
      $("cal-detail-vectors").textContent = `${b8} / ${b11}`;
    } else {
      $("cal-detail-vectors").textContent = "—";
    }

    const mem = formatNumber(cal.memory_megabytes, 2);
    $("cal-detail-mem").textContent = mem !== null ? `${mem} MB` : "—";

    if ($("rail-cal-badge")) {
      $("rail-cal-badge").textContent = cal.product_name || "Calibrated";
    }
    if ($("rail-timg") && cal.thresholds && cal.thresholds.reject != null) {
      $("rail-timg").textContent = formatNumber(cal.thresholds.reject, 4) ?? "—";
    }
    if ($("cal-profile-select") && cal.product_name) {
      $("cal-profile-select").value = cal.product_name;
    }
    if ($("inspect-profile-select") && cal.product_name) {
      const sel = $("inspect-profile-select");
      const hasOpt = Array.from(sel.options).some((o) => o.value === cal.product_name);
      if (!hasOpt) {
        const opt = document.createElement("option");
        opt.value = cal.product_name;
        opt.textContent = `${cal.product_name} (active)`;
        sel.appendChild(opt);
      }
      sel.value = cal.product_name;
    }
  }

  // =========================================================================
  // Inspection History Section
  // =========================================================================

  async function refreshHistory(opts = {}) {
    try {
      const data = await fetchInspectionHistory();
      const items = Array.isArray(data) ? data : Array.isArray(data && data.items) ? data.items : [];
      state.historyItems = items;
      hideInlineAlert($("history-status-msg"));
      if (!state.statsCounts) {
        updateOverviewCounts(items);
      }
      renderRecentActivity(items);
      renderHistoryTable();
    } catch (err) {
      state.historyItems = [];
      updateOverviewCounts([]);
      renderRecentActivity([]);
      renderHistoryTable(err.message);
      if (!opts.silent) {
        showInlineAlert($("history-status-msg"), `Unable to load history: ${err.message}`, "error");
      }
    }
  }

  function getFilteredHistory() {
    const query = state.historySearch.trim().toLowerCase();
    return state.historyItems.filter((item) => {
      const verdict = String(item.verdict || "").toUpperCase();
      if (state.historyFilter !== "ALL" && verdict !== state.historyFilter) {
        return false;
      }
      if (!query) return true;
      const haystack = [
        item.timestamp,
        item.product_name,
        item.verdict,
        item.severity,
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(query);
    });
  }

  function renderHistoryTable(errorMsg = null) {
    const tbody = $("history-tbody");
    const filtered = getFilteredHistory();

    if (errorMsg) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">${escapeHtml(errorMsg)}</td></tr>`;
      return;
    }

    if (filtered.length === 0) {
      const title =
        state.historyItems.length === 0
          ? state.backendOnline
            ? "No inspection records in SQLite"
            : "Backend unavailable"
          : "No matching records";
      const desc =
        state.historyItems.length === 0
          ? state.backendOnline
            ? "The audit database is empty (no synthetic rows are pre-populated). Calibrate a SKU and inspect a frame to record PASS, REJECT, or OOD results."
            : "Start the FastAPI server to inspect and query persisted SQLite records."
          : "Adjust your search query or verdict filter above.";
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">
        <div class="empty-state-box compact">
          <strong>${escapeHtml(title)}</strong>
          <p>${escapeHtml(desc)}</p>
        </div>
      </td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((row) => {
        const verdict = String(row.verdict || "UNKNOWN").toUpperCase();
        const badgeCls =
          verdict === "PASS"
            ? "badge-pass"
            : verdict === "REJECT"
            ? "badge-reject"
            : verdict === "OOD"
            ? "badge-ood"
            : "badge-neutral";
        const score = formatNumber(row.anomaly_score, 4) ?? "—";
        const glare = formatNumber(row.glare_percentage, 2);
        const lat =
          typeof row.latency_ms === "number"
            ? row.latency_ms
            : row.latency_ms && row.latency_ms.total;
        return `
          <tr>
            <td class="mono">${escapeHtml(formatTimestamp(row.timestamp))}</td>
            <td>${escapeHtml(row.product_name || "—")}</td>
            <td><span class="badge ${badgeCls}">${escapeHtml(verdict)}</span></td>
            <td class="mono">${escapeHtml(score)}</td>
            <td>${escapeHtml(row.severity || "NONE")}</td>
            <td class="mono">${glare !== null ? `${escapeHtml(glare)}%` : "—"}</td>
            <td class="mono">${formatNumber(lat, 1) ?? "—"}</td>
          </tr>`;
      })
      .join("");
  }

  async function exportHistoryCsv() {
    const rows = getFilteredHistory();
    if (rows.length === 0) {
      showInlineAlert(
        $("history-status-msg"),
        "No inspection records available to export.",
        "warn"
      );
      return;
    }

    if (state.backendOnline) {
      const params = new URLSearchParams();
      if (state.historyFilter && state.historyFilter !== "ALL") {
        params.set("verdict", state.historyFilter);
      }
      if (state.historySearch && state.historySearch.trim()) {
        params.set("search", state.historySearch.trim());
      }
      const query = params.toString();
      const exportUrl = `${API_BASE}/api/history/export${query ? `?${query}` : ""}`;
      const link = document.createElement("a");
      link.href = exportUrl;
      link.download = `toy_factory_saboteur_audit_${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      return;
    }

    const csvEscape = (v) => {
      const str = v == null ? "" : String(v);
      return /[",\n\r]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
    };

    const headers = [
      "timestamp",
      "product_name",
      "verdict",
      "anomaly_score",
      "severity",
      "glare_percentage",
      "latency_ms",
    ];
    const lines = [headers.join(",")];
    rows.forEach((r) => {
      const lat = typeof r.latency_ms === "number" ? r.latency_ms : r.latency_ms && r.latency_ms.total;
      lines.push(
        [
          r.timestamp || "",
          r.product_name || "",
          r.verdict || "",
          r.anomaly_score ?? "",
          r.severity || "",
          r.glare_percentage ?? "",
          lat ?? "",
        ]
          .map(csvEscape)
          .join(",")
      );
    });

    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `toy_factory_saboteur_audit_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // Analytics & Benchmarks Section
  // =========================================================================

  async function refreshBenchmarks(opts = {}) {
    try {
      const data = await fetchBenchmarks();
      state.benchmarks = data;
      renderBenchmarks(data);
    } catch (err) {
      state.benchmarks = null;
      renderBenchmarks(null);
      if (!opts.silent) {
        $("an-trend-meta").textContent = "Backend unavailable";
      }
    }
  }

  function renderBenchmarks(data) {
    const inf = data && formatNumber(data.avg_inference_latency_ms, 1);
    const pre = data && formatNumber(data.avg_preprocess_latency_ms, 1);
    const fps = data && formatNumber(data.throughput_fps, 2);
    const mem = data && formatNumber(data.memory_bank_mb, 2);
    const vecs = data && typeof data.memory_bank_vectors === "number" ? data.memory_bank_vectors : null;
    const device = data && data.device ? String(data.device).toUpperCase() : null;

    $("an-inf-latency").textContent = inf !== null ? `${inf} ms` : "Not measured yet";
    $("an-pre-latency").textContent = pre !== null ? `${pre} ms` : "Not measured yet";
    $("an-throughput").textContent = fps !== null ? `${fps} FPS` : "Not measured yet";
    $("an-bank-size").textContent = mem !== null ? `${mem} MB` : "Not measured yet";
    $("an-bank-vectors").textContent =
      vecs !== null ? `${vecs.toLocaleString()} stored vectors` : "Blocks 8 & 11 L2-normalized";
    $("an-device").textContent = device || "Not measured yet";
    const sampleCount = data && typeof data.sample_count === "number" ? data.sample_count : 0;
    setHidden($("an-empty-notice"), sampleCount > 0);

    drawLatencyBreakdownChart(data);
    const trendSeries = data && Array.isArray(data.score_trend) ? data.score_trend : [];
    $("an-trend-meta").textContent =
      trendSeries.length > 0 ? `${trendSeries.length} recent samples` : "Not measured yet";
    drawScoreTrendChart(trendSeries);
  }

  // =========================================================================
  // Event Wiring & Bootstrap
  // =========================================================================

  function bindEvents() {
    $("api-origin-label").textContent = API_BASE || "Same Origin";

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.dataset.section));
    });

    document.addEventListener("click", (e) => {
      const jumpBtn = e.target.closest("[data-jump]");
      if (jumpBtn) switchSection(jumpBtn.dataset.jump);
    });

    $("mobile-menu-btn").addEventListener("click", () => {
      if ($("sidebar").classList.contains("open")) closeMobileSidebar();
      else openMobileSidebar();
    });
    $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

    $("btn-refresh-status").addEventListener("click", refreshAllStatus);
    $("global-alert-dismiss").addEventListener("click", hideGlobalAlert);

    // Live Inspection events
    $("inspect-camera-select").addEventListener("change", (e) => {
      switchInspectCamera(e.target.value);
    });
    $("btn-inspect-cam-refresh").addEventListener("click", () => {
      state.inspect.userManuallySelected = false;
      refreshCameraDevices({ requestPermission: true, preferDroidCam: true });
    });
    $("btn-inspect-cam-start").addEventListener("click", () => startInspectCamera());
    $("btn-inspect-cam-stop").addEventListener("click", () => stopInspectCamera());
    $("btn-inspect-capture").addEventListener("click", captureInspectFrame);
    $("btn-run-inspect").addEventListener("click", runInspection);

    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", () => {
        refreshCameraDevices({ requestPermission: false, preferDroidCam: true });
      });
    }

    $("inspect-file-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleInspectFileSelection(e.target.files[0]);
      }
      e.target.value = "";
    });

    const dropzone = $("inspect-dropzone");
    dropzone.addEventListener("click", () => $("inspect-file-input").click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        $("inspect-file-input").click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleInspectFileSelection(e.dataTransfer.files[0]);
      }
    });

    $("toggle-heatmap").addEventListener("change", renderInspectionOverlay);
    $("toggle-boxes").addEventListener("change", renderInspectionOverlay);
    $("heatmap-opacity").addEventListener("input", renderInspectionOverlay);

    // Calibration events
    $("cal-file-input").addEventListener("change", (e) => {
      const files = Array.from(e.target.files || []);
      files.forEach((f) => {
        if (f.type.startsWith("image/")) addCalibrationSample(f, f.name);
      });
      e.target.value = "";
    });
    $("btn-cal-cam-start").addEventListener("click", startCalCamera);
    $("btn-cal-cam-stop").addEventListener("click", stopCalCamera);
    $("btn-cal-snap").addEventListener("click", () => {
      captureSingleCalFrame().catch((err) =>
        showInlineAlert($("cal-feedback"), err.message || "Capture failed.", "error")
      );
    });
    $("btn-cal-15s").addEventListener("click", start15sCapture);
    $("btn-cal-clear").addEventListener("click", clearCalibrationSamples);
    $("btn-cal-submit").addEventListener("click", submitCalibration);

    $("cal-sample-grid").addEventListener("click", (e) => {
      const target = e.target.closest("[data-remove-sample]");
      if (target) removeCalibrationSample(target.dataset.removeSample);
    });

    // History events
    $("history-search").addEventListener("input", (e) => {
      state.historySearch = e.target.value;
      renderHistoryTable();
    });
    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.historyFilter = btn.dataset.verdict;
        renderHistoryTable();
      });
    });
    $("btn-history-refresh").addEventListener("click", () => refreshHistory());
    $("btn-export-csv").addEventListener("click", exportHistoryCsv);

    // Theme toggle & threshold scale slider
    const btnTheme = $("btn-theme-toggle");
    if (btnTheme) {
      btnTheme.addEventListener("click", () => {
        const isDark = document.documentElement.getAttribute("data-theme") === "dark";
        applyTheme(isDark ? "light" : "dark");
      });
    }
    const threshSlider = $("threshold-scale-slider");
    if (threshSlider) {
      threshSlider.addEventListener("input", (e) => {
        const val = Number(e.target.value || 1).toFixed(2);
        if ($("threshold-scale-val")) $("threshold-scale-val").textContent = `${val}×`;
      });
    }

    // Analytics events
    $("btn-refresh-benchmarks").addEventListener("click", () => refreshBenchmarks());

    // Saved / Pre-Trained Profile Loaders
    const handleLoadProfile = async (selectEl) => {
      const val = selectEl && selectEl.value;
      if (!val || val === "auto") {
        showToast("Auto-Detect mode active: category will be chosen automatically during inspection.", "info");
        return;
      }
      try {
        const cal = await loadCalibrationProfileRequest(val);
        renderConfirmedCalibrationDetails(cal);
        $("hdr-cal-status").textContent = cal.product_name || val;
        if ($("cal-status-badge")) {
          $("cal-status-badge").textContent = "CONFIRMED";
          $("cal-status-badge").className = "badge badge-pass";
        }
        if ($("inspect-profile-select") && selectEl === $("inspect-profile-select")) {
          $("inspect-profile-select").value = val;
        }
        showToast(`Loaded calibration profile '${val}'.`, "success");
        await refreshAllStatus();
      } catch (err) {
        showToast(err.message || "Failed to load calibration profile.", "error");
      }
    };
    if ($("btn-inspect-load-profile")) {
      $("btn-inspect-load-profile").addEventListener("click", () => handleLoadProfile($("inspect-profile-select")));
    }
    if ($("inspect-profile-select")) {
      $("inspect-profile-select").addEventListener("change", (e) => {
        if (e.target.value && e.target.value !== "auto") {
          handleLoadProfile(e.target);
        }
      });
    }
    if ($("btn-cal-load-profile")) {
      $("btn-cal-load-profile").addEventListener("click", () => handleLoadProfile($("cal-profile-select")));
    }
    if ($("cal-profile-select")) {
      $("cal-profile-select").addEventListener("change", (e) => {
        if (e.target.value) {
          handleLoadProfile(e.target);
        }
      });
    }

    // Validate (5 s) & operator T_img confirmation
    const btnValidate = $("btn-validate-5s");
    const btnConfirmTimg = $("btn-confirm-timg");
    if (btnValidate && btnConfirmTimg) {
      btnValidate.addEventListener("click", async () => {
        if (!state.calSamples || state.calSamples.length === 0) {
          showToast("Queue normal samples or capture frames before running Validate (5 s).", "warning");
          return;
        }
        btnValidate.disabled = true;
        btnConfirmTimg.disabled = true;
        try {
          const res = await validateCalibrationRequest(state.calSamples);
          $("cal-val-frames").textContent = `${res.frames_kept} kept / ${res.frames_dropped} dropped`;
          $("cal-val-timg").textContent = `${res.current_t_img} -> ${res.proposed_t_img}`;
          $("cal-val-margin").textContent = String(res.margin);
          $("cal-val-taucls").textContent = String(res.tau_CLS);
          $("cal-val-frr").textContent = `${(res.false_reject_rate * 100).toFixed(1)}%`;
          btnConfirmTimg.disabled = false;
          showToast("Validation complete. Review metrics and click Confirm T_img Update to apply.", "info");
        } catch (err) {
          showToast(err.message || "Validation failed.", "error");
        } finally {
          btnValidate.disabled = false;
        }
      });

      btnConfirmTimg.addEventListener("click", async () => {
        btnConfirmTimg.disabled = true;
        try {
          const res = await confirmValidationRequest();
          $("cal-val-timg").textContent = `${res.t_img} (confirmed)`;
          showToast(`Updated T_img to ${res.t_img}.`, "success");
          refreshAllStatus();
        } catch (err) {
          showToast(err.message || "Failed to confirm T_img update.", "error");
        }
      });
    }

    // Hash routing & responsive chart redraw
    window.addEventListener("hashchange", () => {
      const key = window.location.hash.replace(/^#/, "");
      if (SECTION_META[key]) switchSection(key, false);
    });
    window.addEventListener("resize", () => {
      if (state.activeSection === "overview") drawVerdictDistributionChart();
      if (state.activeSection === "analytics") renderBenchmarks(state.benchmarks);
    });
  }

  async function refreshSavedProfiles() {
    try {
      const data = await fetchCalibrationProfiles();
      const profiles = Array.isArray(data.profiles) ? data.profiles : [];
      const active = data.active_product || "";
      const inspectSel = $("inspect-profile-select");
      const calSel = $("cal-profile-select");
      if (inspectSel) {
        const prev = inspectSel.value || "auto";
        inspectSel.innerHTML = '<option value="auto">Auto-Detect Category (15 MVTec)</option>';
        profiles.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p.product_name;
          opt.textContent = p.product_name === active ? `${p.product_name} (active)` : p.product_name;
          inspectSel.appendChild(opt);
        });
        inspectSel.value = prev;
      }
      if (calSel) {
        const prevCal = calSel.value;
        calSel.innerHTML = '<option value="">Select a saved category...</option>';
        profiles.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p.product_name;
          opt.textContent = p.product_name === active ? `${p.product_name} (active)` : p.product_name;
          calSel.appendChild(opt);
        });
        if (prevCal) calSel.value = prevCal;
        else if (active) calSel.value = active;
      }
    } catch (_) {
      // Ignore profile list errors when offline
    }
  }

  function init() {
    initTheme();
    bindEvents();
    const initialHash = window.location.hash.replace(/^#/, "");
    if (SECTION_META[initialHash]) {
      switchSection(initialHash, false);
    } else {
      drawVerdictDistributionChart();
      refreshCameraDevices({ requestPermission: false, preferDroidCam: true });
    }
    refreshAllStatus();
    refreshSavedProfiles();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
