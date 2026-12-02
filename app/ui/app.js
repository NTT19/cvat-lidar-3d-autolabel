(() => {
  const state = {
    task: null,
    capabilities: null,
    selectedDomain: "exterior",
    selectedBranch: "exterior_3d",
    modelsById: {},
    activeJobId: null,
    pollTimer: null,
    dlTimer: null,
  };

  const el = (id) => document.getElementById(id);

  const BASE_PATH = (() => {
    const p = window.location.pathname || "/";
    return p.endsWith("/") ? p : p.replace(/\/[^/]*$/, "/");
  })();
  const apiUrl = (path) => `${BASE_PATH}${String(path).replace(/^\/+/, "")}`;

  async function api(path, options = {}) {
    const resp = await fetch(apiUrl(path), {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    return data;
  }

  function showAlert(targetEl, msg, kind = "info") {
    targetEl.textContent = msg;
    targetEl.className = `alert ${kind === "warn" ? "alert-warn" : kind === "err" ? "alert-err" : kind === "ok" ? "alert-ok" : ""}`;
    targetEl.classList.remove("hidden");
  }

  function hideAlert(targetEl) {
    targetEl.classList.add("hidden");
  }

  async function loadSettings() {
    const cfg = await api("/api/settings");
    el("cfgCvatHost").value = cfg.cvat_host || "";
    el("cfgCvatUser").value = cfg.cvat_username || "";
    el("cfgCvatOrg").value = cfg.cvat_org || "";
    el("cfgDevice").value = cfg.device || "auto";
    el("cfgPassMask").textContent = cfg.has_cvat_password ? `(saved: ${cfg.cvat_password_masked})` : "";
    el("cfgTokenMask").textContent = cfg.has_cvat_token ? `(saved: ${cfg.cvat_token_masked})` : "";
  }

  async function refreshModels() {
    const res = await api("/api/models");
    state.modelsById = {};
    for (const m of res.models || []) {
      state.modelsById[m.id] = m;
    }
    el("tiDevice").textContent = res.storage?.selected_device || "auto";
  }

  async function inspectTask() {
    const taskVal = el("inputTaskId").value.trim();
    const jobVal = el("inputJobId").value.trim();
    if (!taskVal && !jobVal) {
      alert("Enter a CVAT Task ID or Job ID.");
      return;
    }
    const body = {};
    if (taskVal) body.task_id = parseInt(taskVal, 10);
    if (jobVal) body.job_id = parseInt(jobVal, 10);

    try {
      await refreshModels();
      const data = await api("/api/cvat/inspect", {
        method: "POST",
        body: JSON.stringify(body),
      });
      state.task = data.task;
      state.capabilities = data.capabilities;
      renderTaskInfo();
      renderConfigSelectors();
    } catch (err) {
      el("taskWarnings").innerHTML = `<div class="alert alert-err">Failed to load CVAT task: ${err.message}</div>`;
    }
  }

  function renderTaskInfo() {
    const t = state.task;
    if (!t) return;
    el("tiName").textContent = t.task_name;
    el("tiIds").textContent = t.job_id ? `Task #${t.task_id} (Job #${t.job_id})` : `Task #${t.task_id}`;
    el("tiFrames").textContent = `${t.active_frames.length} active / ${t.total_frames} total`;
    el("tiDataTypes").textContent = t.available_data_types.join(", ");
    const ex = t.existing_annotations;
    el("tiExisting").textContent = `${ex.total_count} (${ex.manual_count} manual, ${ex.auto_count} auto)`;

    const labelsEl = el("tiLabels");
    if (!t.labels.length) {
      labelsEl.innerHTML = `<span class="muted">No labels defined in task.</span>`;
    } else {
      labelsEl.innerHTML = t.labels
        .map((l) => {
          const sub = l.sublabels && l.sublabels.length ? ` [${l.sublabels.length} keypoints]` : "";
          return `<span class="badge">${l.name} (${l.type || "any"})${sub}</span>`;
        })
        .join("");
    }

    const warnEl = el("taskWarnings");
    warnEl.innerHTML = (t.warnings || [])
      .map((w) => `<div class="alert alert-warn">${w}</div>`)
      .join("");
  }

  function getTaxonomy() {
    return (state.capabilities && state.capabilities.taxonomy) || [
      {
        id: "exterior",
        label: "Ngoài xe (Exterior 3D)",
        branches: [
          { id: "exterior_3d", label: "3D (LiDAR / Point Cloud)", description: "Gán nhãn 3D Cuboid ngoài xe (Pose-Frustum-3D / LiDAR).", allowed_methods: ["detection_3d", "segmentation_3d"] },
        ],
      },
    ];
  }

  function findBranchInfo(domainId, branchId) {
    const tax = getTaxonomy();
    const dom = tax.find((d) => d.id === domainId) || tax[0];
    const br = (dom.branches || []).find((b) => b.id === branchId) || (dom.branches || [])[0];
    return { dom, br };
  }

  function renderTaxonomyTabs() {
    const tax = getTaxonomy();
    const domainWrap = el("domainTabs");
    const branchWrap = el("branchTabs");
    if (!domainWrap || !branchWrap) return;

    const { dom, br } = findBranchInfo(state.selectedDomain, state.selectedBranch);
    state.selectedDomain = dom.id;
    state.selectedBranch = br.id;

    domainWrap.innerHTML = tax
      .map(
        (d) =>
          `<button type="button" class="tab-btn ${d.id === state.selectedDomain ? "active" : ""}" data-domain="${d.id}">${d.label}</button>`
      )
      .join("");

    branchWrap.innerHTML = (dom.branches || [])
      .map(
        (b) =>
          `<button type="button" class="tab-btn ${b.id === state.selectedBranch ? "active" : ""}" data-branch="${b.id}">${b.label}</button>`
      )
      .join("");

    const descEl = el("branchDescription");
    if (descEl) {
      descEl.textContent = `${dom.label} → ${br.label}: ${br.description || ""}`;
    }

    domainWrap.querySelectorAll("[data-domain]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextDomain = btn.getAttribute("data-domain");
        const targetDom = tax.find((d) => d.id === nextDomain);
        if (!targetDom) return;
        state.selectedDomain = targetDom.id;
        // Pick matching branch for current task data type when switching to Exterior
        const effDt = state.capabilities?.effective_data_type;
        if (targetDom.id === "exterior" && effDt === "3d_pointcloud") {
          state.selectedBranch = "exterior_3d";
        } else {
          state.selectedBranch = targetDom.branches[0].id;
        }
        renderTaxonomyTabs();
        updateMethodOptions();
      });
    });

    branchWrap.querySelectorAll("[data-branch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedBranch = btn.getAttribute("data-branch");
        renderTaxonomyTabs();
        updateMethodOptions();
      });
    });
  }

  function renderConfigSelectors() {
    if (!state.task || !state.capabilities) return;
    const dtSel = el("cfgDataType");
    dtSel.innerHTML = state.task.available_data_types
      .map((dt) => `<option value="${dt}">${dt}</option>`)
      .join("");
    dtSel.value = state.capabilities.effective_data_type;
    if (state.capabilities.recommended_domain) {
      state.selectedDomain = state.capabilities.recommended_domain;
    }
    if (state.capabilities.recommended_branch) {
      state.selectedBranch = state.capabilities.recommended_branch;
    }
    renderTaxonomyTabs();
    updateMethodOptions();
  }

  async function onDataTypeChange() {
    if (!state.task) return;
    const dt = el("cfgDataType").value;
    state.capabilities = await api(`/api/capabilities?task_id=${state.task.task_id}&data_type=${encodeURIComponent(dt)}`);
    if (state.capabilities.recommended_domain) {
      state.selectedDomain = state.capabilities.recommended_domain;
    }
    if (state.capabilities.recommended_branch) {
      state.selectedBranch = state.capabilities.recommended_branch;
    }
    renderTaxonomyTabs();
    updateMethodOptions();
  }

  function getSelectedOption() {
    if (!state.capabilities) return null;
    const mVal = el("cfgMethod").value;
    const bVal = el("cfgBackend").value;
    return (state.capabilities.options || []).find(
      (o) => o.method === mVal && o.backend === bVal
    );
  }

  function updateMethodOptions() {
    const allOpts = state.capabilities?.options || [];
    const { br } = findBranchInfo(state.selectedDomain, state.selectedBranch);
    const allowed = new Set(br?.allowed_methods || []);
    const opts = allowed.size
      ? allOpts.filter((o) => allowed.has(o.method))
      : allOpts;
    const seen = new Map();
    for (const o of opts) {
      if (!seen.has(o.method)) {
        seen.set(o.method, { label: o.method_label, anyEnabled: o.enabled });
      } else if (o.enabled) {
        seen.get(o.method).anyEnabled = true;
      }
    }
    const methodSel = el("cfgMethod");
    const prev = methodSel.value;
    methodSel.innerHTML = "";
    for (const [m, info] of seen.entries()) {
      const optEl = document.createElement("option");
      optEl.value = m;
      optEl.textContent = info.anyEnabled ? info.label : `${info.label} [Disabled]`;
      methodSel.appendChild(optEl);
    }
    if (prev && seen.has(prev)) {
      methodSel.value = prev;
    } else {
      const recMethods = br?.recommended_methods || [];
      const firstRecEnabled = recMethods.find((m) => seen.has(m) && seen.get(m).anyEnabled);
      if (firstRecEnabled) {
        methodSel.value = firstRecEnabled;
      } else {
        const firstEnabled = [...seen.entries()].find(([, v]) => v.anyEnabled);
        if (firstEnabled) methodSel.value = firstEnabled[0];
      }
    }
    updateCapabilityView();
  }

  function updateCapabilityView() {
    const opt = getSelectedOption();
    const notice = el("capabilityNotice");
    const startBtn = el("startJobBtn");

    if (!opt) {
      showAlert(notice, "No matching capability found for this combination.", "warn");
      startBtn.disabled = true;
      return;
    }

    el("methodDescription").textContent = `${opt.description} — ${opt.when_to_use}`;

    if (!opt.enabled) {
      showAlert(notice, opt.disabled_reason || "This combination is disabled.", "warn");
      startBtn.disabled = true;
    } else if (opt.disabled_reason) {
      showAlert(notice, opt.disabled_reason, "warn");
      startBtn.disabled = true;
    } else {
      hideAlert(notice);
      startBtn.disabled = false;
    }

    const modelSel = el("cfgModel");
    modelSel.innerHTML = (opt.models || [])
      .map((m) => {
        const tag = m.installed ? " [Installed]" : " [Not Downloaded]";
        return `<option value="${m.id}">${m.name || m.id}${tag}</option>`;
      })
      .join("");
    renderModelMeta();
    renderParameters(opt.parameters || []);
  }

  function renderModelMeta() {
    const opt = getSelectedOption();
    const modelId = el("cfgModel").value;
    const dlBox = el("modelDownloadBox");
    const metaBox = el("modelMetaBox");
    const delBtn = el("deleteModelBtn");
    const dlBtn = el("downloadModelBtn");
    const startBtn = el("startJobBtn");

    if (!opt || opt.backend !== "local" || !modelId || !state.modelsById[modelId]) {
      metaBox.textContent = "";
      dlBox.classList.add("hidden");
      el("modelNotes").textContent = "";
      return;
    }

    const m = state.modelsById[modelId];
    el("modelNotes").textContent = m.notes || "";
    metaBox.textContent = `Size: ${m.size_mb} MB | Est. VRAM: ${m.min_vram_gb} GB | License: ${m.license} | Status: ${m.installed ? "Installed" : "Missing on disk"}`;

    if (!m.installed && m.can_download) {
      dlBox.classList.remove("hidden");
      dlBtn.classList.remove("hidden");
      delBtn.classList.add("hidden");
      startBtn.disabled = true;
    } else if (m.deletable) {
      dlBox.classList.remove("hidden");
      dlBtn.classList.add("hidden");
      delBtn.classList.remove("hidden");
      if (opt.enabled) startBtn.disabled = false;
    } else {
      dlBox.classList.add("hidden");
      if (opt.enabled) startBtn.disabled = false;
    }
  }

  function renderParameters(params) {
    const container = el("paramsContainer");
    if (!params.length) {
      container.innerHTML = `<p class="muted">No additional parameters required.</p>`;
      return;
    }
    container.innerHTML = params
      .map((p) => {
        const id = `param_${p.name}`;
        let inputHtml = "";
        if (p.type === "select") {
          inputHtml = `<select id="${id}" data-param="${p.name}" data-ptype="${p.type}">${(p.options || [])
            .map((v) => `<option value="${v}" ${v === p.default ? "selected" : ""}>${v}</option>`)
            .join("")}</select>`;
        } else if (p.type === "bool") {
          inputHtml = `<input id="${id}" data-param="${p.name}" data-ptype="${p.type}" type="checkbox" ${p.default ? "checked" : ""} />`;
        } else if (p.type === "int" || p.type === "float") {
          inputHtml = `<input id="${id}" data-param="${p.name}" data-ptype="${p.type}" type="number" value="${p.default}" ${p.min != null ? `min="${p.min}"` : ""} ${p.max != null ? `max="${p.max}"` : ""} ${p.step != null ? `step="${p.step}"` : ""} />`;
        } else {
          inputHtml = `<input id="${id}" data-param="${p.name}" data-ptype="${p.type}" type="text" value="${p.default || ""}" />`;
        }
        return `
          <label class="field">
            <span>${p.label}</span>
            ${inputHtml}
            <small class="help-text">${p.description} <em>When to use: ${p.when_to_use}</em></small>
          </label>
        `;
      })
      .join("");
  }

  function collectParams() {
    const out = {};
    const modelId = el("cfgModel").value;
    if (modelId) out.model_id = modelId;
    document.querySelectorAll("[data-param]").forEach((node) => {
      const name = node.getAttribute("data-param");
      const ptype = node.getAttribute("data-ptype");
      if (ptype === "bool") out[name] = node.checked;
      else if (ptype === "int") out[name] = parseInt(node.value, 10);
      else if (ptype === "float") out[name] = parseFloat(node.value);
      else out[name] = node.value;
    });
    return out;
  }

  function parseFrameSubset(raw) {
    if (!raw.trim()) return null;
    const out = [];
    for (const part of raw.split(",")) {
      const p = part.trim();
      if (!p) continue;
      if (p.includes("-")) {
        const [a, b] = p.split("-").map((x) => parseInt(x.trim(), 10));
        if (!isNaN(a) && !isNaN(b) && b >= a) {
          for (let i = a; i <= b; i++) out.push(i);
        }
      } else {
        const v = parseInt(p, 10);
        if (!isNaN(v)) out.push(v);
      }
    }
    return out.length ? out : null;
  }

  async function downloadSelectedModel() {
    const modelId = el("cfgModel").value;
    const m = state.modelsById[modelId];
    if (!m) return;
    const ok = window.confirm(`Confirm downloading ${m.name} (~${m.size_mb} MB) to local weights/ folder?`);
    if (!ok) return;

    await api(`/api/models/${encodeURIComponent(modelId)}/download`, {
      method: "POST",
      body: JSON.stringify({ confirmed: true, async_download: true }),
    });
    if (state.dlTimer) clearInterval(state.dlTimer);
    state.dlTimer = setInterval(async () => {
      const prog = await api(`/api/models/${encodeURIComponent(modelId)}/download`);
      el("downloadProgressText").textContent = `${prog.status}: ${prog.percent}% ${prog.error || ""}`;
      if (prog.status === "completed" || prog.status === "failed") {
        clearInterval(state.dlTimer);
        await refreshModels();
        updateCapabilityView();
      }
    }, 1000);
  }

  async function runPreflight() {
    if (!state.task) return;
    const opt = getSelectedOption();
    if (!opt) return;
    try {
      const rep = await api("/api/jobs/preflight", {
        method: "POST",
        body: JSON.stringify({
          task_id: state.task.task_id,
          module_id: opt.module_id,
          backend_type: opt.backend,
          params: collectParams(),
        }),
      });
      const msg = `${rep.summary} Matched: [${rep.matched_labels.join(", ")}]${rep.warnings.length ? " | Warnings: " + rep.warnings.join(" ; ") : ""}`;
      showAlert(el("preflightResult"), msg, rep.compatible ? "ok" : "warn");
    } catch (err) {
      showAlert(el("preflightResult"), err.message, "err");
    }
  }

  async function startJob() {
    if (!state.task) return;
    const opt = getSelectedOption();
    if (!opt) return;
    hideAlert(el("uploadFeedback"));
    try {
      const res = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({
          task_id: state.task.task_id,
          module_id: opt.module_id,
          backend_type: opt.backend,
          params: collectParams(),
          frame_subset: parseFrameSubset(el("cfgFrameSubset").value),
        }),
      });
      state.activeJobId = res.job_id;
      el("stopJobBtn").disabled = false;
      el("startJobBtn").disabled = true;
      renderJobStatus(res);
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(pollJob, 800);
    } catch (err) {
      showAlert(el("validationBox"), err.message, "err");
    }
  }

  async function pollJob() {
    if (!state.activeJobId) return;
    const st = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
    renderJobStatus(st);
    if (["completed", "cancelled", "failed"].includes(st.state)) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      el("stopJobBtn").disabled = true;
      el("startJobBtn").disabled = false;
    }
  }

  async function stopJob() {
    if (!state.activeJobId) return;
    const st = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/stop`, { method: "POST" });
    renderJobStatus(st);
  }

  function renderJobStatus(st) {
    el("procJobId").textContent = st.job_id;
    el("procState").textContent = st.state;
    el("procCurrent").textContent = st.current_frame != null ? String(st.current_frame) : "—";
    el("procSuccess").textContent = String(st.succeeded_frames);
    el("procFailed").textContent = String(st.failed_frames);
    el("procGenerated").textContent = String(st.generated_count);

    const pct = st.total_frames > 0 ? Math.round((st.processed_frames / st.total_frames) * 100) : 0;
    el("jobProgressBar").value = pct;
    el("jobProgressPct").textContent = `${pct}%`;

    if (st.error || (st.frame_errors && st.frame_errors.length)) {
      el("procErrorDetails").classList.remove("hidden");
      el("procErrorLog").textContent = JSON.stringify(
        { error: st.error, frame_errors: st.frame_errors },
        null,
        2
      );
    } else {
      el("procErrorDetails").classList.add("hidden");
    }

    if (st.validation_report) {
      const vr = st.validation_report;
      el("resSummaryBadge").textContent = `${vr.total_shapes} shapes, ${vr.total_tracks} tracks, ${vr.total_tags} tags`;
      const warnCount = vr.warnings.length;
      const errCount = vr.errors.length;
      if (!vr.valid) {
        showAlert(el("validationBox"), `Validation failed (${errCount} errors): ${vr.errors.map((e) => e.message).join("; ")}`, "err");
        el("uploadBtn").disabled = true;
      } else if (warnCount > 0) {
        showAlert(el("validationBox"), `Validation passed with ${warnCount} warnings: ${vr.warnings.slice(0, 5).map((w) => w.message).join("; ")}`, "warn");
        el("uploadBtn").disabled = st.state !== "completed" && st.state !== "uploaded";
      } else {
        showAlert(el("validationBox"), `Validated cleanly (${vr.total_shapes + vr.total_tracks + vr.total_tags} predictions ready).`, "ok");
        el("uploadBtn").disabled = st.state !== "completed" && st.state !== "uploaded";
      }
    }

    if (st.preview_frames && st.preview_frames.length) {
      const sel = el("previewFrameSelect");
      const current = sel.value;
      sel.innerHTML = st.preview_frames.map((f) => `<option value="${f}">Frame #${f}</option>`).join("");
      if (current && st.preview_frames.includes(Number(current))) {
        sel.value = current;
      }
      loadPreviewFrame();
    }

    if (st.upload_receipt && !st.upload_receipt.rolled_back) {
      el("rollbackBtn").disabled = false;
    }
  }

  function loadPreviewFrame() {
    if (!state.activeJobId) return;
    const f = el("previewFrameSelect").value;
    if (f === "") return;
    el("previewImage").src = apiUrl(`/api/jobs/${encodeURIComponent(state.activeJobId)}/preview/${f}?t=${Date.now()}`);
    el("previewImageWrap").classList.remove("hidden");
  }

  async function uploadResults() {
    if (!state.activeJobId) return;
    const mergeMode = el("cfgMergeMode").value;
    if (mergeMode === "replace_auto_only") {
      const ok = window.confirm('Replace Auto-Only will delete previous source="auto" annotations in processed frames before uploading. Human annotations are preserved. Continue?');
      if (!ok) return;
    }
    try {
      const res = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/upload`, {
        method: "POST",
        body: JSON.stringify({ merge_mode: mergeMode }),
      });
      const rc = res.receipt;
      showAlert(
        el("uploadFeedback"),
        `Uploaded cleanly to ORIGINAL Task #${rc.task_id} (${rc.created_shape_ids.length} shapes, ${rc.created_track_ids.length} tracks, ${rc.created_tag_ids.length} tags created; ${res.validation_report.duplicate_skipped} duplicates skipped). Reload the CVAT tab to inspect!`,
        "ok"
      );
      if (window.parent && window.parent !== window) {
        try {
          window.parent.postMessage(
            {
              type: "sual:upload_complete",
              taskId: rc.task_id,
              createdShapes: rc.created_shape_ids.length,
              createdTracks: rc.created_track_ids.length,
              createdTags: rc.created_tag_ids.length,
            },
            window.location.origin
          );
        } catch (_) {}
      }
      el("rollbackBtn").disabled = false;
      await inspectTask();
    } catch (err) {
      showAlert(el("uploadFeedback"), `Upload failed: ${err.message}`, "err");
    }
  }

  async function rollbackResults() {
    if (!state.activeJobId) return;
    if (!window.confirm("Remove all annotations created by this auto-label upload? Existing human annotations will not be touched.")) {
      return;
    }
    try {
      const res = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/rollback`, { method: "POST" });
      showAlert(
        el("uploadFeedback"),
        `Surgical Undo complete for Receipt ${res.receipt.receipt_id}. Only auto-created IDs were deleted.`,
        "warn"
      );
      el("rollbackBtn").disabled = true;
      await inspectTask();
    } catch (err) {
      showAlert(el("uploadFeedback"), `Rollback failed: ${err.message}`, "err");
    }
  }

  // Event bindings
  el("toggleSettingsBtn").addEventListener("click", () => {
    el("settingsPanel").classList.toggle("hidden");
  });

  el("saveSettingsBtn").addEventListener("click", async () => {
    const body = {
      cvat_host: el("cfgCvatHost").value.trim(),
      cvat_username: el("cfgCvatUser").value.trim(),
      cvat_org: el("cfgCvatOrg").value.trim(),
      device: el("cfgDevice").value,
    };
    if (el("cfgCvatPass").value) body.cvat_password = el("cfgCvatPass").value;
    if (el("cfgCvatToken").value) body.cvat_token = el("cfgCvatToken").value;
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify(body) });
      el("settingsFeedback").textContent = "Saved to .env cleanly.";
      el("cfgCvatPass").value = "";
      el("cfgCvatToken").value = "";
      await loadSettings();
      if (state.task) await onDataTypeChange();
    } catch (err) {
      el("settingsFeedback").textContent = `Save error: ${err.message}`;
    }
  });

  // ---------------------------------------------------------------- Auto QC
  const QC_RULE_NAMES = {
    size_abnormal: "Abnormal size",
    floating_or_sunk: "Floating / sunk",
    duplicate: "Duplicate box",
    track_flip: "180° flip in track",
    track_size: "Size jump in track",
    prelabel_hint: "Check first",
  };

  function qcJobId() {
    const fromInput = parseInt(el("inputJobId").value.trim(), 10);
    if (Number.isFinite(fromInput)) return fromInput;
    const fromTask = state.task && state.task.job_id;
    return Number.isFinite(fromTask) ? fromTask : null;
  }

  function jumpToIssue(issue) {
    if (!(window.parent && window.parent !== window)) {
      showAlert(el("qcFeedback"), `Frame ${issue.frame}: open this panel from the CVAT job to jump there.`, "info");
      return;
    }
    try {
      window.parent.postMessage(
        {
          type: "sual:goto",
          frame: issue.frame,
          serverId: issue.shape_id ?? null,
          trackId: issue.track_id ?? null,
        },
        window.location.origin
      );
    } catch (_) {}
  }

  function renderQcReport(report) {
    el("qcStats").classList.remove("hidden");
    el("qcBoxes").textContent = report.box_count;
    el("qcOk").textContent = report.flags.OK;
    el("qcReview").textContent = report.flags.REVIEW;
    el("qcPoor").textContent = report.flags.POOR;

    const n = report.issues.length;
    const badge = el("qcSummaryBadge");
    badge.textContent = n ? `${n} issue${n > 1 ? "s" : ""}` : "No issues";
    badge.className = `badge ${report.flags.POOR ? "badge-err" : n ? "badge-warn" : "badge-ok"}`;

    const list = el("qcIssueList");
    list.innerHTML = "";
    for (const issue of report.issues) {
      const li = document.createElement("li");
      li.className = `qc-issue qc-${issue.severity.toLowerCase()}`;
      li.tabIndex = 0;
      li.setAttribute("role", "button");
      const sev = document.createElement("span");
      sev.className = "qc-sev";
      sev.textContent = issue.severity;
      const where = document.createElement("span");
      where.className = "qc-where";
      where.textContent = `Frame ${issue.frame} · ${issue.label}${issue.track_id != null ? ` · track #${issue.track_id}` : issue.shape_id != null ? ` · #${issue.shape_id}` : ""}`;
      const what = document.createElement("span");
      what.className = "qc-what";
      what.textContent = `${QC_RULE_NAMES[issue.rule] || issue.rule}: ${issue.message}`;
      li.append(sev, where, what);
      li.addEventListener("click", () => jumpToIssue(issue));
      li.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          jumpToIssue(issue);
        }
      });
      list.appendChild(li);
    }

    const ground = report.ground_checked
      ? `Ground checked on ${report.ground_frames_checked}/${report.ground_frames_total} annotated frames.`
      : "Ground rule skipped.";
    showAlert(el("qcFeedback"), `${report.box_count} boxes checked. ${ground}`, n ? "warn" : "ok");
  }

  async function runQc() {
    const jobId = qcJobId();
    if (jobId == null) {
      showAlert(el("qcFeedback"), "Enter a CVAT Job ID in section 1 first.", "warn");
      return;
    }
    const btn = el("runQcBtn");
    btn.disabled = true;
    showAlert(el("qcFeedback"), `Running Auto QC on Job #${jobId}…`, "info");
    try {
      const report = await api("/api/qc/run", {
        method: "POST",
        body: JSON.stringify({ job_id: jobId, check_ground: el("qcCheckGround").checked }),
      });
      renderQcReport(report);
    } catch (err) {
      showAlert(el("qcFeedback"), `Auto QC failed: ${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  }

  el("runQcBtn").addEventListener("click", runQc);

  // ---------------------------------------------------------------- Review timing
  function fmt(v, digits = 1) {
    return v == null ? "—" : Number(v).toFixed(digits);
  }

  function timingRow(name, g) {
    const tr = document.createElement("tr");
    const cells = [
      name,
      g.boxes,
      fmt(g.median_s),
      fmt(g.mean_s),
      fmt(g.edits_per_box, 2),
      g.accepted_without_edit == null ? "—" : `${(100 * g.accepted_without_edit).toFixed(0)}%`,
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = String(c);
      tr.appendChild(td);
    }
    return tr;
  }

  async function refreshTiming() {
    const jobId = qcJobId();
    if (jobId == null) {
      showAlert(el("timingFeedback"), "Enter a CVAT Job ID in section 1 first.", "warn");
      return;
    }
    el("timingCsvLink").href = apiUrl(`/api/review-log/${jobId}.csv`);
    try {
      const s = await api(`/api/review-log/${jobId}/summary`);
      const table = el("timingTable");
      const body = table.querySelector("tbody");
      body.innerHTML = "";
      if (!s.boxes) {
        table.classList.add("hidden");
        showAlert(el("timingFeedback"), `No review activity recorded for Job #${jobId} yet.`, "info");
        return;
      }
      body.appendChild(timingRow("All boxes", s));
      for (const [k, g] of Object.entries(s.by_source)) body.appendChild(timingRow(`Source: ${k}`, g));
      for (const [k, g] of Object.entries(s.by_label)) body.appendChild(timingRow(`Label: ${k}`, g));
      for (const [k, g] of Object.entries(s.by_user)) body.appendChild(timingRow(`User: ${k}`, g));
      table.classList.remove("hidden");
      showAlert(
        el("timingFeedback"),
        `${s.boxes} boxes reviewed, ${fmt(s.total_s, 0)} s in total (${s.visits} visits; ${s.glanced_boxes} boxes only glanced at, under ${s.min_reviewed_s} s, are left out).`,
        "ok"
      );
    } catch (err) {
      showAlert(el("timingFeedback"), `Could not load timing: ${err.message}`, "err");
    }
  }

  el("refreshTimingBtn").addEventListener("click", refreshTiming);

  el("inspectTaskBtn").addEventListener("click", inspectTask);
  el("cfgDataType").addEventListener("change", onDataTypeChange);
  el("cfgMethod").addEventListener("change", updateCapabilityView);
  el("cfgBackend").addEventListener("change", updateCapabilityView);
  el("cfgModel").addEventListener("change", renderModelMeta);
  el("downloadModelBtn").addEventListener("click", downloadSelectedModel);
  el("preflightBtn").addEventListener("click", runPreflight);
  el("startJobBtn").addEventListener("click", startJob);
  el("stopJobBtn").addEventListener("click", stopJob);
  el("previewFrameSelect").addEventListener("change", loadPreviewFrame);
  el("uploadBtn").addEventListener("click", uploadResults);
  el("rollbackBtn").addEventListener("click", rollbackResults);

  // Boot sequence: load settings, render taxonomy tabs, auto-inspect URL ?task_id= / ?job_id=
  (async () => {
    renderTaxonomyTabs();
    await loadSettings();
    await refreshModels();
    const qs = new URLSearchParams(window.location.search);
    const qTask = qs.get("task_id");
    const qJob = qs.get("job_id");
    if (qTask) el("inputTaskId").value = qTask;
    if (qJob) el("inputJobId").value = qJob;
    if (qTask || qJob) {
      await inspectTask();
    }
  })();
})();
