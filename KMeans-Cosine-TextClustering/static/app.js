(() => {
  "use strict";

  const CLUSTER_COLORS = [
    "#38bdf8",
    "#a78bfa",
    "#34d399",
    "#fbbf24",
    "#f87171",
    "#f472b6",
    "#2dd4bf",
    "#fb923c",
    "#818cf8",
    "#a3e635",
  ];

  let lastResult = null;
  let scatterChart = null;
  let elbowChart = null;
  let convergenceChart = null;

  const $ = (id) => document.getElementById(id);

  // Elements
  const themeToggle = $("themeToggle");
  const themeIcon = $("themeIcon");
  const themeLabel = $("themeLabel");
  const manualTexts = $("manualTexts");
  const docCounter = $("docCounter");
  const loadSampleBtn = $("loadSampleBtn");
  const scrapePlatform = $("scrapePlatform");
  const channelId = $("channelId");
  const scrapeLimit = $("scrapeLimit");
  const scrapeBtn = $("scrapeBtn");
  const fileInput = $("fileInput");
  const uploadBtn = $("uploadBtn");
  const uploadStatus = $("uploadStatus");
  const removeStopwords = $("removeStopwords");
  const useStemming = $("useStemming");
  const kSlider = $("kSlider");
  const kValue = $("kValue");
  const sublinearTf = $("sublinearTf");
  const runElbow = $("runElbow");
  const randomSeed = $("randomSeed");
  const runClusterBtn = $("runClusterBtn");
  const runBtnSpinner = $("runBtnSpinner");
  const statusToast = $("statusToast");
  const downloadCsvBtn = $("downloadCsvBtn");
  const inspectorSearch = $("inspectorSearch");

  function getClusterColor(id) {
    return CLUSTER_COLORS[id % CLUSTER_COLORS.length];
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "success") {
    statusToast.textContent = message;
    statusToast.className = `toast ${type}`;
    statusToast.classList.remove("hidden");
  }

  function getInputTexts() {
    return manualTexts.value
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
  }

  function updateDocCounter() {
    const count = getInputTexts().length;
    docCounter.textContent = `${count} متن`;
  }

  // Theme Toggle
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (theme === "light") {
      themeIcon.textContent = "🌙";
      themeLabel.textContent = "حالت تاریک";
    } else {
      themeIcon.textContent = "☀️";
      themeLabel.textContent = "حالت روشن";
    }
    localStorage.setItem("skm_theme", theme);
    if (lastResult) {
      renderCharts(lastResult);
    }
  }

  const savedTheme = localStorage.getItem("skm_theme") || "dark";
  applyTheme(savedTheme);

  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // Input source switcher
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".source-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-source");
      $(`source-${target}`).classList.add("active");
    });
  });

  // Main navigation tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.getAttribute("data-tab");
      $(`tab-${tab}`).classList.add("active");
      if (tab === "analytics" && lastResult) {
        setTimeout(() => renderCharts(lastResult), 30);
      }
    });
  });

  manualTexts.addEventListener("input", updateDocCounter);

  kSlider.addEventListener("input", () => {
    kValue.textContent = kSlider.value;
  });

  // Load built-in 24-document Persian sample dataset
  async function loadSampleDataset(autoRun = false) {
    try {
      const res = await fetch("/api/sample");
      if (!res.ok) throw new Error("خطا در دریافت دیتاست نمونه");
      const data = await res.json();
      manualTexts.value = data.texts.join("\n");
      updateDocCounter();
      kSlider.value = "4";
      kValue.textContent = "4";
      showToast(`دیتاست نمونه (${data.count} خبر در ۴ موضوع) بارگذاری شد.`, "success");
      if (autoRun) {
        await runClustering();
      }
    } catch (err) {
      showToast(err.message || "خطا در بارگذاری دیتاست نمونه", "error");
    }
  }

  loadSampleBtn.addEventListener("click", () => loadSampleDataset(false));

  // Scrape Eitaa / Bale
  scrapeBtn.addEventListener("click", async () => {
    const channel = channelId.value.trim();
    if (!channel) {
      showToast("لطفاً شناسه کانال عمومی را وارد کنید.", "error");
      return;
    }
    scrapeBtn.disabled = true;
    scrapeBtn.textContent = "در حال واکشی...";
    try {
      const res = await fetch("/api/scrape", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          platform: scrapePlatform.value,
          channel_id: channel,
          limit: parseInt(scrapeLimit.value, 10) || 24,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "خطا در واکشی پست‌ها");
      manualTexts.value = data.texts.join("\n");
      updateDocCounter();
      // Switch to manual pane so user can inspect fetched posts
      document.querySelector('.seg-btn[data-source="manual"]').click();
      showToast(`${data.count} پست از ${data.platform} (${data.channel_id}) واکشی شد.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      scrapeBtn.disabled = false;
      scrapeBtn.textContent = "واکشی اخبار کانال";
    }
  });

  // Upload TXT/CSV
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      uploadStatus.textContent = `فایل انتخاب‌شده: ${fileInput.files[0].name}`;
    } else {
      uploadStatus.textContent = "";
    }
  });

  uploadBtn.addEventListener("click", async () => {
    if (!fileInput.files.length) {
      showToast("ابتدا یک فایل TXT یا CSV انتخاب کنید.", "error");
      return;
    }
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    uploadBtn.disabled = true;
    uploadBtn.textContent = "در حال پردازش فایل...";
    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "خطا در خواندن فایل");
      manualTexts.value = data.texts.join("\n");
      updateDocCounter();
      uploadStatus.textContent = `${data.count} متن با موفقیت استخراج شد.`;
      document.querySelector('.seg-btn[data-source="manual"]').click();
      showToast(`${data.count} سند از فایل ${data.filename} بارگذاری شد.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      uploadBtn.disabled = false;
      uploadBtn.textContent = "آپلود و استخراج متون";
    }
  });

  // Run Spherical K-Means
  async function runClustering() {
    const texts = getInputTexts();
    if (texts.length < 2) {
      showToast("لطفاً حداقل ۲ متن وارد کنید یا دیتاست نمونه را بارگذاری نمایید.", "error");
      return;
    }

    const nClusters = parseInt(kSlider.value, 10);
    runClusterBtn.disabled = true;
    runBtnSpinner.classList.remove("hidden");

    try {
      const res = await fetch("/api/cluster", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          texts,
          n_clusters: nClusters,
          use_stemming: useStemming.checked,
          remove_stopwords: removeStopwords.checked,
          sublinear_tf: sublinearTf.checked,
          random_seed: parseInt(randomSeed.value, 10) || 42,
          run_elbow: runElbow.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "خطا در اجرای خوشه‌بندی");

      lastResult = data;
      renderKPIs(data.metrics);
      renderClusters(data.clusters, data.metrics);
      renderInspector(data.preprocessing, "");
      renderCharts(data);
      downloadCsvBtn.disabled = false;
      showToast(
        `خوشه‌بندی با موفقیت در ${data.metrics.iterations} تکرار انجام شد (سیلوئت: ${data.metrics.silhouette_score.toFixed(4)}).`,
        "success"
      );
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      runClusterBtn.disabled = false;
      runBtnSpinner.classList.add("hidden");
    }
  }

  runClusterBtn.addEventListener("click", runClustering);

  // KPIs
  function renderKPIs(m) {
    $("kpiDocs").textContent = m.n_documents;
    $("kpiVocab").textContent = m.vocab_size;
    $("kpiSilhouette").textContent = m.silhouette_score.toFixed(4);
    $("kpiSimilarity").textContent = m.avg_intra_similarity.toFixed(4);
    $("kpiTime").textContent = `${m.execution_time_ms.toFixed(1)}`;
  }

  // Clusters tab
  function renderClusters(clusters, metrics) {
    $("clustersMeta").textContent = `${metrics.n_clusters} خوشه استخراج شده از ${metrics.n_documents} سند در ${metrics.iterations} تکرار`;
    const container = $("clustersContainer");
    container.innerHTML = clusters
      .map((cluster) => {
        const color = getClusterColor(cluster.cluster_id);
        const kwHtml = cluster.top_keywords
          .map(
            (kw) =>
              `<span class="kw-badge">${escapeHtml(kw.term)}<small>${kw.weight.toFixed(2)}</small></span>`
          )
          .join("");
        const docsHtml = cluster.documents
          .map((doc) => {
            const pct = Math.max(2, Math.min(100, Math.round(doc.similarity * 100)));
            return `
              <div class="doc-item">
                <div>${escapeHtml(doc.text)}</div>
                <div class="doc-item-footer">
                  <div class="sim-track">
                    <div class="sim-fill" style="width:${pct}%"></div>
                  </div>
                  <span class="sim-label">cos: ${doc.similarity.toFixed(3)}</span>
                </div>
              </div>`;
          })
          .join("");

        return `
          <article class="cluster-card" style="--cluster-color:${color}">
            <div class="cluster-header">
              <div class="cluster-title">
                <span class="cluster-dot"></span>
                <span>خوشه ${cluster.cluster_id + 1}: ${escapeHtml(cluster.label)}</span>
              </div>
              <div class="cluster-stats">
                <span class="stat-pill">${cluster.size} سند</span>
                <span class="stat-pill mono-inline">μ=${cluster.avg_cohesion.toFixed(2)}</span>
              </div>
            </div>
            <div class="keywords-row">${kwHtml || '<span class="muted-text">بدون کلیدواژه</span>'}</div>
            <div class="docs-list">${docsHtml}</div>
          </article>`;
      })
      .join("");
  }

  // Preprocessing Inspector tab
  function renderInspector(preproc, query) {
    const s = preproc.stats;
    $("insRawTokens").textContent = s.total_raw_tokens;
    $("insFinalTokens").textContent = s.total_final_tokens;
    $("insRemovedTokens").textContent = s.total_removed_tokens;
    $("insReductionPct").textContent = `${s.overall_reduction_pct.toFixed(1)}%`;

    const q = (query || "").trim().toLowerCase();
    const filtered = preproc.traces.filter((t) => {
      if (!q) return true;
      return (
        t.raw.toLowerCase().includes(q) ||
        t.cleaned.toLowerCase().includes(q) ||
        t.final_tokens.some((tok) => tok.toLowerCase().includes(q))
      );
    });

    const container = $("inspectorContainer");
    if (!filtered.length) {
      container.innerHTML = `<div class="empty-state"><h4>موردی یافت نشد</h4><p>عبارت جستجو را تغییر دهید.</p></div>`;
      return;
    }

    container.innerHTML = filtered
      .map((t) => {
        const color = getClusterColor(t.cluster_id);
        const tokenChips = t.final_tokens
          .map((tok) => `<span class="tok-chip">${escapeHtml(tok)}</span>`)
          .join("");
        return `
          <article class="trace-card" style="--cluster-color:${color}">
            <div class="trace-head">
              <span class="trace-id">سند #${t.doc_index + 1} · خوشه ${t.cluster_id + 1}</span>
              <span class="stat-pill mono-inline">${t.raw_token_count} → ${t.final_token_count} توکن (کاهش ${t.reduction_pct.toFixed(1)}%)</span>
            </div>
            <div class="trace-stages">
              <div class="stage-box full">
                <span class="stage-tag">۱. متن خام (Raw)</span>
                <div class="stage-text">${escapeHtml(t.raw)}</div>
              </div>
              <div class="stage-box">
                <span class="stage-tag">۲. نرمال‌سازی (Normalized)</span>
                <div class="stage-text">${escapeHtml(t.normalized)}</div>
              </div>
              <div class="stage-box">
                <span class="stage-tag">۳. پاک‌سازی نویز (Cleaned)</span>
                <div class="stage-text">${escapeHtml(t.cleaned)}</div>
              </div>
              <div class="stage-box full">
                <span class="stage-tag">۴. توکن‌های نهایی پس از ریشه‌یابی و حذف ایست‌واژه‌ها (${t.final_token_count})</span>
                <div class="token-chips">${tokenChips || '<span class="muted-text">خالی</span>'}</div>
              </div>
            </div>
          </article>`;
      })
      .join("");
  }

  inspectorSearch.addEventListener("input", () => {
    if (lastResult) {
      renderInspector(lastResult.preprocessing, inspectorSearch.value);
    }
  });

  // Download CSV
  downloadCsvBtn.addEventListener("click", () => {
    if (!lastResult) return;
    const rows = [["cluster_id", "cluster_label", "doc_index", "cosine_similarity", "text", "final_tokens"]];
    lastResult.clusters.forEach((cluster) => {
      cluster.documents.forEach((doc) => {
        rows.push([
          cluster.cluster_id + 1,
          cluster.label,
          doc.doc_index + 1,
          doc.similarity,
          doc.text,
          doc.tokens.join(" "),
        ]);
      });
    });
    const csvContent =
      "\uFEFF" +
      rows
        .map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(","))
        .join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "spherical_kmeans_clusters.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  });

  // Charts rendering
  function getThemeColors() {
    const styles = getComputedStyle(document.documentElement);
    return {
      grid: styles.getPropertyValue("--chart-grid").trim() || "rgba(148,163,184,0.15)",
      tick: styles.getPropertyValue("--chart-tick").trim() || "#94a3b8",
      text: styles.getPropertyValue("--text").trim() || "#e2e8f0",
    };
  }

  function renderCharts(data) {
    if (typeof Chart === "undefined") return;
    const colors = getThemeColors();
    const fontFamily = "Vazirmatn, sans-serif";

    // 1. 2D SVD Scatter Chart
    if (scatterChart) scatterChart.destroy();
    const docDatasets = data.clusters.map((cluster) => ({
      label: `خوشه ${cluster.cluster_id + 1}: ${cluster.top_keywords.slice(0, 2).map((k) => k.term).join("، ") || ""}`,
      data: cluster.documents.map((doc) => ({
        x: doc.x,
        y: doc.y,
        snippet: doc.text.slice(0, 95) + (doc.text.length > 95 ? "…" : ""),
        sim: doc.similarity,
      })),
      backgroundColor: getClusterColor(cluster.cluster_id) + "cc",
      borderColor: getClusterColor(cluster.cluster_id),
      pointRadius: 7,
      pointHoverRadius: 10,
    }));

    const centroidDataset = {
      label: "مراکز خوشه‌ها (Centroids)",
      data: data.scatter_2d.centroids.map((c) => ({
        x: c.x,
        y: c.y,
        snippet: `مرکز خوشه ${c.cluster_id + 1} (${c.label})`,
        sim: 1.0,
      })),
      pointStyle: "star",
      pointRadius: 13,
      pointHoverRadius: 16,
      backgroundColor: "#facc15",
      borderColor: "#0f172a",
      borderWidth: 1.5,
    };

    scatterChart = new Chart($("scatterChart"), {
      type: "scatter",
      data: { datasets: [...docDatasets, centroidDataset] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: { color: colors.text, font: { family: fontFamily, size: 12 } },
          },
          tooltip: {
            rtl: true,
            titleFont: { family: fontFamily },
            bodyFont: { family: fontFamily },
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                return `${raw.snippet} (cos: ${raw.sim.toFixed(3)})`;
              },
            },
          },
        },
        scales: {
          x: {
            title: { display: true, text: "SVD Component 1", color: colors.tick },
            grid: { color: colors.grid },
            ticks: { color: colors.tick },
          },
          y: {
            title: { display: true, text: "SVD Component 2", color: colors.tick },
            grid: { color: colors.grid },
            ticks: { color: colors.tick },
          },
        },
      },
    });

    // 2. Elbow & Silhouette Dual-Axis Chart
    if (elbowChart) elbowChart.destroy();
    const elbowPoints = data.elbow || [];
    elbowChart = new Chart($("elbowChart"), {
      type: "line",
      data: {
        labels: elbowPoints.map((p) => `K=${p.k}`),
        datasets: [
          {
            label: "میانگین شباهت درون‌خوشه‌ای",
            data: elbowPoints.map((p) => p.avg_intra_similarity),
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56,189,248,0.18)",
            tension: 0.3,
            yAxisID: "y",
            pointRadius: 5,
          },
          {
            label: "ضریب سیلوئت کسینوسی",
            data: elbowPoints.map((p) => p.silhouette_score),
            borderColor: "#34d399",
            backgroundColor: "rgba(52,211,153,0.18)",
            tension: 0.3,
            yAxisID: "y1",
            pointRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: { color: colors.text, font: { family: fontFamily, size: 12 } },
          },
        },
        scales: {
          x: { grid: { color: colors.grid }, ticks: { color: colors.tick } },
          y: {
            position: "left",
            title: { display: true, text: "Avg Similarity", color: "#38bdf8" },
            grid: { color: colors.grid },
            ticks: { color: colors.tick },
          },
          y1: {
            position: "right",
            title: { display: true, text: "Silhouette", color: "#34d399" },
            grid: { drawOnChartArea: false },
            ticks: { color: colors.tick },
          },
        },
      },
    });

    // 3. Convergence Curve
    if (convergenceChart) convergenceChart.destroy();
    const conv = data.convergence_history || [];
    convergenceChart = new Chart($("convergenceChart"), {
      type: "line",
      data: {
        labels: conv.map((_, i) => `تکرار ${i + 1}`),
        datasets: [
          {
            label: "میانگین شباهت کسینوسی",
            data: conv,
            borderColor: "#a78bfa",
            backgroundColor: "rgba(167,139,250,0.2)",
            fill: true,
            tension: 0.28,
            pointRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: { color: colors.text, font: { family: fontFamily, size: 12 } },
          },
        },
        scales: {
          x: { grid: { color: colors.grid }, ticks: { color: colors.tick } },
          y: { grid: { color: colors.grid }, ticks: { color: colors.tick } },
        },
      },
    });
  }

  // Initial load: populate demo dataset for instant 1-click testing
  loadSampleDataset(false);
})();
