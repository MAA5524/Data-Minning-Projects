(() => {
  "use strict";

  const state = {
    datasets: [],
    activeDatasetMeta: null,
    trainResult: null,
    selectedStumpId: null,
    stumpSort: "id",
    stumpFilter: "",
    showMiniGrid: false,
    groundTruth: null,
    lastVoteResult: null,
    voteFilterClass: "ALL",
    importanceChart: null,
  };

  const CLASS_COLORS = ["#10b981", "#6366f1", "#f59e0b", "#f43f5e", "#06b6d4", "#a855f7"];

  const el = (id) => document.getElementById(id);

  function getClassColor(label, classes) {
    const idx = Math.max(0, (classes || []).indexOf(String(label)));
    return CLASS_COLORS[idx % CLASS_COLORS.length];
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showStatus(msg, type = "success") {
    const banner = el("status-banner");
    banner.textContent = msg;
    banner.className = `status-banner ${type}`;
    banner.classList.remove("hidden");
  }

  function hideStatus() {
    el("status-banner").classList.add("hidden");
  }

  // Theme Toggle
  function initTheme() {
    const btn = el("theme-toggle");
    btn.addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      el("theme-icon").textContent = next === "dark" ? "☀️" : "🌙";
      el("theme-label").textContent = next === "dark" ? "Light Mode" : "Dark Mode";
      if (state.trainResult) {
        renderImportanceChart(state.trainResult.metrics.feature_importances);
      }
    });
  }

  // Tabs
  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
  }

  function activateTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  // Datasets
  async function loadDatasets(preferredId = null) {
    const res = await fetch("/api/datasets");
    if (!res.ok) throw new Error("Failed to load datasets");
    const data = await res.json();
    state.datasets = data.datasets || [];

    const select = el("dataset-select");
    select.innerHTML = "";
    state.datasets.forEach((ds) => {
      const opt = document.createElement("option");
      opt.value = ds.dataset_id;
      opt.textContent = `${ds.dataset_id} (${ds.row_count} rows, ${ds.feature_columns.length} features)`;
      select.appendChild(opt);
    });

    const targetId =
      preferredId ||
      (state.datasets.find((d) => d.dataset_id === "breast_cancer")?.dataset_id ??
        state.datasets[0]?.dataset_id);
    if (targetId) {
      select.value = targetId;
      onDatasetSelected(targetId);
    }
  }

  function onDatasetSelected(datasetId) {
    const meta = state.datasets.find((d) => d.dataset_id === datasetId);
    if (!meta) return;
    state.activeDatasetMeta = meta;
    el("dataset-meta-pill").textContent = `${meta.row_count} rows`;

    const targetSel = el("target-select");
    targetSel.innerHTML = "";
    meta.columns.forEach((col) => {
      const opt = document.createElement("option");
      opt.value = col;
      opt.textContent = col;
      if (col === meta.default_target) opt.selected = true;
      targetSel.appendChild(opt);
    });
  }

  async function handleCsvUpload(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    showStatus("Uploading CSV...", "success");
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showStatus(data.detail || "CSV upload failed", "error");
      return;
    }
    await loadDatasets(data.dataset.dataset_id);
    showStatus(`Uploaded '${data.dataset.filename}' (${data.dataset.row_count} rows).`, "success");
    await trainForest();
  }

  // Training
  async function trainForest() {
    const btn = el("train-btn");
    const spinner = btn.querySelector(".btn-spinner");
    const btnText = btn.querySelector(".btn-text");
    btn.disabled = true;
    spinner.classList.remove("hidden");
    btnText.textContent = "Training Forest...";
    hideStatus();

    const payload = {
      dataset_id: el("dataset-select").value,
      target_column: el("target-select").value,
      n_estimators: parseInt(el("n-estimators").value, 10),
      max_features: el("max-features").value,
      criterion: el("criterion").value,
      test_size: parseFloat(el("test-size").value),
      random_seed: parseInt(el("random-seed").value, 10),
    };

    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Training failed");
      }

      state.trainResult = data;
      state.selectedStumpId = data.stumps[0]?.stump_id ?? null;
      state.groundTruth = null;
      state.lastVoteResult = null;
      el("ground-truth-banner").classList.add("hidden");
      el("voting-summary").innerHTML =
        '<div class="empty-state">Click <strong>Predict with Forest</strong> to trace every stump\'s vote.</div>';
      el("voting-filter-bar").classList.add("hidden");
      el("stump-votes-list").innerHTML = "";

      renderKPIs(data);
      renderStumpExplorer();
      renderPredictForm(data);
      renderEvaluation(data);
      showStatus(
        `Trained ${data.metrics.n_estimators} stumps on '${data.dataset_id}' in ${data.metrics.training_time_ms} ms.`,
        "success"
      );
    } catch (err) {
      showStatus(err.message, "error");
    } finally {
      btn.disabled = false;
      spinner.classList.add("hidden");
      btnText.textContent = "Train Random Forest";
    }
  }

  function renderKPIs(data) {
    const m = data.metrics;
    el("kpi-test-acc").textContent = `${(m.test_accuracy * 100).toFixed(2)}%`;
    el("kpi-test-sub").textContent = `${m.test_samples} hold-out test samples`;

    el("kpi-oob-acc").textContent =
      m.oob_accuracy !== null && m.oob_accuracy !== undefined
        ? `${(m.oob_accuracy * 100).toFixed(2)}%`
        : "N/A";
    el("kpi-oob-sub").textContent = `${m.oob_sample_count} OOB-evaluated samples`;

    el("kpi-train-acc").textContent = `${(m.train_accuracy * 100).toFixed(2)}%`;
    el("kpi-train-sub").textContent = `${m.train_samples} training samples`;

    el("kpi-stumps").textContent = `${m.n_estimators}`;
    el("kpi-stumps-sub").textContent = `Subspace m = ${m.max_features_count} features`;

    el("kpi-time").textContent = `${m.training_time_ms.toFixed(1)} ms`;
    el("kpi-time-sub").textContent = `${el("criterion").value.toUpperCase()} impurity`;
  }

  // Stump Explorer & SVG Renderer
  function getFilteredSortedStumps() {
    if (!state.trainResult) return [];
    let list = [...state.trainResult.stumps];
    const q = state.stumpFilter.trim().toLowerCase();
    if (q) {
      list = list.filter((s) => s.feature_name.toLowerCase().includes(q));
    }
    if (state.stumpSort === "gain") {
      list.sort((a, b) => b.impurity_gain - a.impurity_gain || a.stump_id - b.stump_id);
    } else {
      list.sort((a, b) => a.stump_id - b.stump_id);
    }
    return list;
  }

  function renderStumpExplorer() {
    const stumps = getFilteredSortedStumps();
    const strip = el("stump-strip");
    strip.innerHTML = "";

    if (!stumps.length) {
      strip.innerHTML = '<div class="meta-pill">No stumps match your filter.</div>';
      el("svg-tree-container").innerHTML = "";
      return;
    }

    if (!stumps.some((s) => s.stump_id === state.selectedStumpId)) {
      state.selectedStumpId = stumps[0].stump_id;
    }

    stumps.forEach((stump) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `stump-chip ${stump.stump_id === state.selectedStumpId ? "active" : ""}`;
      const condText =
        stump.split_type === "numeric" && stump.threshold !== null
          ? `θ = ${Number(stump.threshold).toFixed(3)}`
          : `${stump.branches.length} branches`;
      card.innerHTML = `
        <div class="stump-chip-top">
          <span>Stump #${stump.stump_id}</span>
          <span>Δ ${stump.impurity_gain.toFixed(4)}</span>
        </div>
        <div class="stump-chip-feat" title="${escapeHtml(stump.feature_name)}">${escapeHtml(stump.feature_name)}</div>
        <div class="stump-chip-cond">${escapeHtml(condText)}</div>
      `;
      card.addEventListener("click", () => {
        state.selectedStumpId = stump.stump_id;
        renderStumpExplorer();
      });
      strip.appendChild(card);
    });

    const selected = stumps.find((s) => s.stump_id === state.selectedStumpId) || stumps[0];
    renderSelectedStumpSVG(selected);

    if (state.showMiniGrid) {
      renderMiniGrid();
    }
  }

  function buildStumpSVG(stump, classes, compact = false) {
    const branches = stump.branches || [];
    const nBranches = Math.max(1, branches.length);
    const leafW = compact ? 155 : 220;
    const leafGap = compact ? 20 : 36;
    const totalLeafRowW = nBranches * leafW + (nBranches - 1) * leafGap;
    const svgW = Math.max(compact ? 360 : 620, totalLeafRowW + 60);
    const svgH = compact ? 235 : 330;

    const rootW = compact ? 220 : 300;
    const rootH = compact ? 66 : 86;
    const rootX = (svgW - rootW) / 2;
    const rootY = 18;
    const rootCenterX = svgW / 2;
    const rootBottomY = rootY + rootH;

    const leafH = compact ? 84 : 112;
    const leafY = compact ? 132 : 192;
    const startX = (svgW - totalLeafRowW) / 2;

    const critLabel = stump.criterion === "entropy" ? "Entropy" : "Gini";

    let edgesSvg = "";
    let leavesSvg = "";

    branches.forEach((br, idx) => {
      const lx = startX + idx * (leafW + leafGap);
      const leafCenterX = lx + leafW / 2;
      const color = getClassColor(br.predicted_class, classes);

      const midY = (rootBottomY + leafY) / 2;
      edgesSvg += `
        <path d="M ${rootCenterX} ${rootBottomY} C ${rootCenterX} ${midY}, ${leafCenterX} ${midY}, ${leafCenterX} ${leafY}"
              fill="none" stroke="${color}" stroke-width="2.4" stroke-opacity="0.75" />
        <rect x="${(rootCenterX + leafCenterX) / 2 - (compact ? 42 : 56)}" y="${midY - 12}"
              width="${compact ? 84 : 112}" height="22" rx="11"
              fill="var(--surface)" stroke="${color}" stroke-width="1.2" />
        <text x="${(rootCenterX + leafCenterX) / 2}" y="${midY + 3}"
              text-anchor="middle" fill="var(--text)"
              font-family="JetBrains Mono, monospace" font-size="${compact ? 10 : 11.5}" font-weight="600">
          ${escapeHtml(br.condition)}
        </text>
      `;

      const countsEntries = Object.entries(br.class_counts || {}).sort((a, b) => b[1] - a[1]);
      const distText = countsEntries.map(([k, v]) => `${k}:${v}`).join(" | ");

      // Mini purity bar inside leaf
      const barW = leafW - 24;
      let barSvg = "";
      let curX = lx + 12;
      const barY = leafY + leafH - 18;
      if (br.samples > 0) {
        countsEntries.forEach(([cls, cnt]) => {
          const segW = (cnt / br.samples) * barW;
          const segColor = getClassColor(cls, classes);
          barSvg += `<rect x="${curX}" y="${barY}" width="${segW}" height="7" fill="${segColor}" />`;
          curX += segW;
        });
      }

      leavesSvg += `
        <rect x="${lx}" y="${leafY}" width="${leafW}" height="${leafH}" rx="12"
              fill="var(--surface-2)" stroke="${color}" stroke-width="2" />
        <text x="${leafCenterX}" y="${leafY + (compact ? 24 : 28)}" text-anchor="middle"
              fill="${color}" font-family="JetBrains Mono, monospace"
              font-size="${compact ? 13 : 15}" font-weight="700">
          Predict: ${escapeHtml(br.predicted_class)}
        </text>
        <text x="${leafCenterX}" y="${leafY + (compact ? 42 : 50)}" text-anchor="middle"
              fill="var(--text-muted)" font-family="Inter, sans-serif" font-size="${compact ? 10.5 : 12}">
          Purity: ${br.purity_pct}% (${br.samples} samples)
        </text>
        <text x="${leafCenterX}" y="${leafY + (compact ? 58 : 70)}" text-anchor="middle"
              fill="var(--text)" font-family="JetBrains Mono, monospace" font-size="${compact ? 10 : 11}">
          ${escapeHtml(distText)}
        </text>
        <rect x="${lx + 12}" y="${barY}" width="${barW}" height="7" rx="3" fill="var(--surface)" />
        ${barSvg}
      `;
    });

    return `
      <svg viewBox="0 0 ${svgW} ${svgH}" width="100%" style="max-width:${svgW}px; height:auto;">
        ${edgesSvg}
        <rect x="${rootX}" y="${rootY}" width="${rootW}" height="${rootH}" rx="13"
              fill="var(--surface-2)" stroke="#6366f1" stroke-width="2.2" />
        <text x="${rootCenterX}" y="${rootY + (compact ? 22 : 28)}" text-anchor="middle"
              fill="var(--text)" font-family="Inter, sans-serif"
              font-size="${compact ? 12.5 : 14.5}" font-weight="700">
          ${escapeHtml(stump.feature_name)}
        </text>
        <text x="${rootCenterX}" y="${rootY + (compact ? 40 : 49)}" text-anchor="middle"
              fill="#10b981" font-family="JetBrains Mono, monospace" font-size="${compact ? 10.5 : 12}" font-weight="600">
          ${critLabel}: ${stump.impurity_before.toFixed(4)} → Gain Δ: ${stump.impurity_gain.toFixed(4)}
        </text>
        <text x="${rootCenterX}" y="${rootY + (compact ? 56 : 69)}" text-anchor="middle"
              fill="var(--text-muted)" font-family="JetBrains Mono, monospace" font-size="${compact ? 10 : 11.5}">
          N = ${stump.root_samples} (${escapeHtml(
            Object.entries(stump.root_class_counts || {})
              .map(([k, v]) => `${k}:${v}`)
              .join(", ")
          )})
        </text>
        ${leavesSvg}
      </svg>
    `;
  }

  function renderSelectedStumpSVG(stump) {
    const classes = state.trainResult?.classes || [];
    el("svg-stump-title").textContent = `Decision Stump #${stump.stump_id} — ${stump.feature_name}`;
    el("svg-stump-subtitle").textContent =
      stump.split_type === "numeric"
        ? `Numeric threshold split at θ = ${stump.threshold}`
        : `Categorical multiway split (${stump.branches.length} categories)`;

    el("svg-stump-badges").innerHTML = `
      <span class="info-badge">Criterion: ${stump.criterion.toUpperCase()}</span>
      <span class="info-badge">Impurity Before: ${stump.impurity_before.toFixed(4)}</span>
      <span class="info-badge">Impurity After: ${stump.impurity_after.toFixed(4)}</span>
      <span class="info-badge" style="color:var(--accent-emerald)">Gain Δ: ${stump.impurity_gain.toFixed(4)}</span>
    `;

    el("svg-tree-container").innerHTML = buildStumpSVG(stump, classes, false);
  }

  function renderMiniGrid() {
    const card = el("mini-grid-card");
    const container = el("mini-grid-container");
    if (!state.showMiniGrid || !state.trainResult) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    const top6 = [...state.trainResult.stumps]
      .sort((a, b) => b.impurity_gain - a.impurity_gain)
      .slice(0, 6);
    container.innerHTML = "";
    top6.forEach((stump) => {
      const div = document.createElement("div");
      div.className = "mini-tree-card";
      div.innerHTML = `
        <div class="stump-chip-top">
          <span>Stump #${stump.stump_id}</span>
          <span>Gain Δ ${stump.impurity_gain.toFixed(4)}</span>
        </div>
        ${buildStumpSVG(stump, state.trainResult.classes, true)}
      `;
      div.addEventListener("click", () => {
        state.selectedStumpId = stump.stump_id;
        renderStumpExplorer();
        el("svg-stump-title").scrollIntoView({ behavior: "smooth", block: "center" });
      });
      container.appendChild(div);
    });
  }

  // Live Predictor & Voting
  function renderPredictForm(data) {
    const form = el("predict-form");
    form.innerHTML = "";
    const stats = data.feature_stats || {};

    data.feature_names.forEach((fname, idx) => {
      const ftype = data.feature_types[idx];
      const st = stats[fname] || {};
      const wrapper = document.createElement("div");
      wrapper.className = "feature-field";

      const label = document.createElement("label");
      label.htmlFor = `feat-input-${idx}`;
      label.title = fname;
      label.textContent = fname;
      wrapper.appendChild(label);

      if (ftype === "numeric") {
        const input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        input.className = "input-control";
        input.id = `feat-input-${idx}`;
        input.dataset.feature = fname;
        input.value = st.median !== undefined ? st.median : 0;
        wrapper.appendChild(input);
      } else {
        const sel = document.createElement("select");
        sel.className = "input-control";
        sel.id = `feat-input-${idx}`;
        sel.dataset.feature = fname;
        (st.unique_values || []).forEach((val) => {
          const opt = document.createElement("option");
          opt.value = val;
          opt.textContent = val;
          if (val === st.mode) opt.selected = true;
          sel.appendChild(opt);
        });
        wrapper.appendChild(sel);
      }

      form.appendChild(wrapper);
    });
  }

  async function loadRandomTestSample() {
    if (!state.trainResult) return;
    const res = await fetch("/api/sample/-1");
    if (!res.ok) return;
    const data = await res.json();
    state.groundTruth = data.ground_truth;

    const inputs = el("predict-form").querySelectorAll("[data-feature]");
    inputs.forEach((inp) => {
      const fname = inp.dataset.feature;
      if (data.sample[fname] !== undefined) {
        inp.value = data.sample[fname];
      }
    });

    const gtBanner = el("ground-truth-banner");
    gtBanner.innerHTML = `Loaded Test Sample <strong>#${data.index + 1}</strong> of ${data.total_test_samples} — Ground Truth Class: <span class="mono"><strong>${escapeHtml(data.ground_truth)}</strong></span>`;
    gtBanner.classList.remove("hidden");
    await predictWithForest();
  }

  async function predictWithForest() {
    if (!state.trainResult) return;
    const sample = {};
    el("predict-form")
      .querySelectorAll("[data-feature]")
      .forEach((inp) => {
        sample[inp.dataset.feature] = inp.value;
      });

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample }),
    });
    const data = await res.json();
    if (!res.ok) {
      showStatus(data.detail || "Prediction failed", "error");
      return;
    }

    state.lastVoteResult = data;
    state.voteFilterClass = "ALL";
    renderVotingResult(data);
  }

  function renderVotingResult(data) {
    const classes = state.trainResult?.classes || Object.keys(data.vote_counts);
    const predColor = getClassColor(data.predicted_class, classes);

    let gtMatchHtml = "";
    if (state.groundTruth !== null) {
      const correct = String(state.groundTruth) === String(data.predicted_class);
      gtMatchHtml = correct
        ? `<span class="info-badge" style="color:var(--accent-emerald); border-color:var(--accent-emerald)">✓ Matches Ground Truth (${escapeHtml(state.groundTruth)})</span>`
        : `<span class="info-badge" style="color:var(--accent-rose); border-color:var(--accent-rose)">✗ Ground Truth: ${escapeHtml(state.groundTruth)}</span>`;
    }

    const segmentsHtml = classes
      .map((cls) => {
        const pct = data.vote_percentages[cls] || 0;
        const cnt = data.vote_counts[cls] || 0;
        const col = getClassColor(cls, classes);
        if (pct <= 0) return "";
        return `<div class="vote-bar-seg" style="width:${pct}%; background:${col}">${pct >= 12 ? `${escapeHtml(cls)} (${pct}%)` : ""}</div>`;
      })
      .join("");

    const legendHtml = classes
      .map((cls) => {
        const pct = data.vote_percentages[cls] || 0;
        const cnt = data.vote_counts[cls] || 0;
        const col = getClassColor(cls, classes);
        return `<span><strong style="color:${col}">● ${escapeHtml(cls)}:</strong> ${cnt} votes (${pct}%)</span>`;
      })
      .join("");

    el("voting-summary").innerHTML = `
      <div class="prediction-hero">
        <div>
          <div class="field-label">Ensemble Majority Prediction</div>
          <div style="display:flex; align-items:center; gap:10px; margin-top:4px; flex-wrap:wrap;">
            <span class="pred-badge" style="color:${predColor}; border-color:${predColor}">${escapeHtml(data.predicted_class)}</span>
            <span class="mono-badge">${data.confidence_pct}% Confidence (${data.total_stumps} Stumps)</span>
            ${gtMatchHtml}
          </div>
        </div>
      </div>
      <div class="vote-bar-wrap">
        <div class="vote-bar-track">${segmentsHtml}</div>
        <div class="vote-legend">${legendHtml}</div>
      </div>
    `;

    // Filter pills
    const filterBar = el("voting-filter-bar");
    const pills = el("vote-filter-pills");
    filterBar.classList.remove("hidden");
    pills.innerHTML = "";

    ["ALL", ...classes].forEach((cls) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `filter-pill ${state.voteFilterClass === cls ? "active" : ""}`;
      btn.textContent = cls === "ALL" ? `All (${data.total_stumps})` : `Voted ${cls} (${data.vote_counts[cls] || 0})`;
      btn.addEventListener("click", () => {
        state.voteFilterClass = cls;
        renderVotingResult(data);
      });
      pills.appendChild(btn);
    });

    // Stump trace rows
    const list = el("stump-votes-list");
    list.innerHTML = "";
    const filtered =
      state.voteFilterClass === "ALL"
        ? data.stump_votes
        : data.stump_votes.filter((sv) => sv.predicted_class === state.voteFilterClass);

    filtered.forEach((sv) => {
      const col = getClassColor(sv.predicted_class, classes);
      const row = document.createElement("div");
      row.className = "vote-trace-row";
      row.title = "Click to inspect this stump in the Tree Explorer";
      row.innerHTML = `
        <div>
          <span class="mono" style="color:var(--text-muted)">#${sv.stump_id}</span>
          <span class="vote-trace-text">${escapeHtml(sv.trace_text)}</span>
        </div>
        <span class="vote-class-pill" style="color:${col}; border:1px solid ${col}">${escapeHtml(sv.predicted_class)}</span>
      `;
      row.addEventListener("click", () => {
        state.selectedStumpId = sv.stump_id;
        renderStumpExplorer();
        activateTab("explorer");
      });
      list.appendChild(row);
    });
  }

  // Evaluation & Feature Importance
  function renderEvaluation(data) {
    renderImportanceChart(data.metrics.feature_importances);
    renderConfusionMatrix(data.metrics.confusion_matrix);
    renderClassificationReport(data.metrics.per_class_metrics, data.metrics.macro_avg);
  }

  function renderImportanceChart(importances) {
    const top15 = (importances || []).slice(0, 15).reverse();
    const ctx = el("importance-chart").getContext("2d");
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const textColor = isLight ? "#334155" : "#cbd5e1";
    const gridColor = isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.12)";

    if (state.importanceChart) {
      state.importanceChart.destroy();
    }

    state.importanceChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: top15.map((d) => d.feature),
        datasets: [
          {
            label: "Importance (%)",
            data: top15.map((d) => d.importance),
            backgroundColor: "rgba(16, 185, 129, 0.78)",
            borderColor: "#10b981",
            borderWidth: 1,
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (item) => ` ${item.raw.toFixed(2)}%`,
            },
          },
        },
        scales: {
          x: {
            grid: { color: gridColor },
            ticks: { color: textColor },
          },
          y: {
            grid: { display: false },
            ticks: { color: textColor, font: { family: "JetBrains Mono, monospace", size: 11 } },
          },
        },
      },
    });
  }

  function renderConfusionMatrix(cm) {
    const labels = cm.labels || [];
    const mat = cm.matrix || [];
    const maxVal = Math.max(1, ...mat.flat());

    let html = '<table class="data-table"><thead><tr><th>Actual \\ Pred</th>';
    labels.forEach((l) => {
      html += `<th>${escapeHtml(l)}</th>`;
    });
    html += "</tr></thead><tbody>";

    mat.forEach((row, rIdx) => {
      html += `<tr><th>${escapeHtml(labels[rIdx])}</th>`;
      row.forEach((val, cIdx) => {
        const alpha = (0.12 + 0.55 * (val / maxVal)).toFixed(2);
        const bg =
          rIdx === cIdx
            ? `rgba(16, 185, 129, ${alpha})`
            : val > 0
            ? `rgba(244, 63, 94, ${alpha})`
            : "transparent";
        html += `<td class="cm-cell" style="background:${bg}">${val}</td>`;
      });
      html += "</tr>";
    });
    html += "</tbody></table>";
    el("confusion-matrix-container").innerHTML = html;
  }

  function renderClassificationReport(perClass, macro) {
    let html = `
      <table class="data-table">
        <thead>
          <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>
        </thead>
        <tbody>
    `;
    (perClass || []).forEach((row) => {
      html += `
        <tr>
          <td class="mono"><strong>${escapeHtml(row.label)}</strong></td>
          <td class="mono">${(row.precision * 100).toFixed(2)}%</td>
          <td class="mono">${(row.recall * 100).toFixed(2)}%</td>
          <td class="mono">${(row.f1_score * 100).toFixed(2)}%</td>
          <td class="mono">${row.support}</td>
        </tr>
      `;
    });
    html += `
        <tr style="background:var(--surface-2); font-weight:700;">
          <td>Macro Avg</td>
          <td class="mono">${(macro.precision * 100).toFixed(2)}%</td>
          <td class="mono">${(macro.recall * 100).toFixed(2)}%</td>
          <td class="mono">${(macro.f1_score * 100).toFixed(2)}%</td>
          <td>—</td>
        </tr>
      </tbody></table>
    `;
    el("classification-report-container").innerHTML = html;
  }

  // Event wiring
  function initEvents() {
    el("dataset-select").addEventListener("change", (e) => onDatasetSelected(e.target.value));
    el("csv-upload").addEventListener("change", (e) => handleCsvUpload(e.target.files[0]));
    el("n-estimators").addEventListener("input", (e) => {
      el("n-estimators-val").textContent = e.target.value;
    });
    el("train-btn").addEventListener("click", trainForest);

    el("stump-search").addEventListener("input", (e) => {
      state.stumpFilter = e.target.value;
      renderStumpExplorer();
    });
    el("stump-sort").addEventListener("change", (e) => {
      state.stumpSort = e.target.value;
      renderStumpExplorer();
    });
    el("toggle-grid-preview").addEventListener("click", () => {
      state.showMiniGrid = !state.showMiniGrid;
      el("toggle-grid-preview").textContent = state.showMiniGrid
        ? "Hide Top 6 Stumps Grid"
        : "Show Top 6 Stumps Grid";
      renderMiniGrid();
    });

    el("load-sample-btn").addEventListener("click", loadRandomTestSample);
    el("predict-btn").addEventListener("click", predictWithForest);
  }

  async function boot() {
    initTheme();
    initTabs();
    initEvents();
    try {
      await loadDatasets();
      await trainForest();
    } catch (err) {
      showStatus(err.message, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
