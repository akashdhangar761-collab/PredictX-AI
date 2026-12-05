// If the page is opened as a file, talk to the local server; otherwise use same origin.
const API = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

const state = {
  fileId: null,
  dtypes: {},
  modelId: null,
  features: [],
  taskType: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setStatus(el, message, type = "") {
  el.textContent = message;
  el.className = "status" + (type ? " " + type : "");
}

function unlock(id) {
  $(id).classList.remove("disabled");
}

function lock(id) {
  $(id).classList.add("disabled");
}

async function apiRequest(path, options = {}) {
  let res;
  try {
    res = await fetch(API + path, options);
  } catch (err) {
    throw new Error("Cannot reach the server. Is uvicorn running?");
  }

  let data = null;
  try {
    data = await res.json();
  } catch (err) {
    /* response had no JSON body */
  }

  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) {
      detail = detail.map((d) => d.msg).join("; ");
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

/* ---------- Step 1: Upload ---------- */

function renderPreview(columns, rows) {
  const head = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const body = rows
    .map(
      (row) =>
        "<tr>" +
        columns.map((c) => `<td>${escapeHtml(row[c])}</td>`).join("") +
        "</tr>"
    )
    .join("");
  const wrap = $("previewWrap");
  wrap.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  wrap.classList.remove("hidden");
}

function fillTargetOptions(columns) {
  const select = $("targetColumn");
  select.innerHTML = "";
  columns.forEach((col, i) => {
    const opt = document.createElement("option");
    opt.value = col;
    opt.textContent = col;
    // Default to the last column, which is usually the target
    if (i === columns.length - 1) opt.selected = true;
    select.appendChild(opt);
  });
}

async function handleUpload() {
  const input = $("csvFile");
  const status = $("uploadStatus");

  if (!input.files.length) {
    setStatus(status, "Please choose a CSV file first.", "err");
    return;
  }

  const formData = new FormData();
  formData.append("file", input.files[0]);

  $("uploadBtn").disabled = true;
  setStatus(status, "Uploading...", "loading");

  try {
    const data = await apiRequest("/api/upload", { method: "POST", body: formData });

    state.fileId = data.file_id;
    state.dtypes = data.dtypes;

    setStatus(
      status,
      `Uploaded ${data.filename}: ${data.rows} rows, ${data.columns.length} columns.`,
      "ok"
    );
    renderPreview(data.columns, data.preview);
    fillTargetOptions(data.columns);

    // Reset anything from a previous run
    state.modelId = null;
    $("resultsWrap").classList.add("hidden");
    setStatus($("trainStatus"), "");
    lock("step-predict");
    unlock("step-train");
  } catch (err) {
    setStatus(status, err.message, "err");
  } finally {
    $("uploadBtn").disabled = false;
  }
}

/* ---------- Step 2: Train ---------- */

function renderMetrics(metrics) {
  $("metrics").innerHTML = Object.entries(metrics)
    .map(
      ([name, value]) => `
        <div class="metric">
          <div class="value">${escapeHtml(typeof value === "number" ? Number(value.toFixed(3)) : value)}</div>
          <div class="name">${escapeHtml(name)}</div>
        </div>`
    )
    .join("");
}

function renderImportance(importance) {
  const entries = Object.entries(importance);
  if (!entries.length) {
    $("importance").innerHTML = '<div class="hint">Not available for this model.</div>';
    return;
  }
  const max = Math.max(...entries.map(([, v]) => v)) || 1;
  $("importance").innerHTML = entries
    .map(([name, value]) => {
      const width = Math.round((value / max) * 100);
      return `
        <div class="bar-row">
          <span>${escapeHtml(name)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
          <span>${(value * 100).toFixed(1)}%</span>
        </div>`;
    })
    .join("");
}

async function handleTrain() {
  if (!state.fileId) return;

  const status = $("trainStatus");
  const payload = {
    file_id: state.fileId,
    target_column: $("targetColumn").value,
    model_name: $("modelName").value,
  };
  if ($("taskType").value) payload.task_type = $("taskType").value;

  $("trainBtn").disabled = true;
  setStatus(status, "Training... this can take a few seconds.", "loading");

  try {
    const data = await apiRequest("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    state.modelId = data.model_id;
    state.features = data.features;
    state.taskType = data.task_type;

    setStatus(
      status,
      `Model trained (${data.task_type}, ${data.model_name}). ID: ${data.model_id}`,
      "ok"
    );
    renderMetrics(data.metrics);
    renderImportance(data.feature_importance);
    $("resultsWrap").classList.remove("hidden");

    buildPredictForm(data.features);
    $("predictResult").classList.add("hidden");
    setStatus($("predictStatus"), "");
    unlock("step-predict");
  } catch (err) {
    setStatus(status, err.message, "err");
  } finally {
    $("trainBtn").disabled = false;
  }
}

/* ---------- Step 3: Predict ---------- */

function isNumericColumn(name) {
  const dtype = state.dtypes[name] || "";
  return dtype.startsWith("int") || dtype.startsWith("float");
}

function buildPredictForm(features) {
  const form = $("predictForm");
  form.innerHTML = "";

  features.forEach((name) => {
    const label = document.createElement("label");
    label.textContent = name;

    const input = document.createElement("input");
    input.type = isNumericColumn(name) ? "number" : "text";
    if (input.type === "number") input.step = "any";
    input.dataset.feature = name;
    input.placeholder = isNumericColumn(name) ? "number" : "text";

    label.appendChild(input);
    form.appendChild(label);
  });
}

function collectInputs() {
  const inputs = {};
  document.querySelectorAll("#predictForm input").forEach((el) => {
    const value = el.value.trim();
    if (value === "") return; // leave empty: the model fills missing values
    inputs[el.dataset.feature] = el.type === "number" ? Number(value) : value;
  });
  return inputs;
}

function renderPrediction(data) {
  const box = $("predictResult");
  let value = data.prediction;
  if (typeof value === "number" && !Number.isInteger(value)) {
    value = Number(value.toFixed(4));
  }

  let html = `
    <div class="label">Predicted ${escapeHtml($("targetColumn").value)}</div>
    <div class="big">${escapeHtml(value)}</div>`;

  if (data.probabilities) {
    const rows = Object.entries(data.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([cls, p]) => {
        const pct = Math.round(p * 100);
        return `
          <div class="bar-row">
            <span>${escapeHtml(cls)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
            <span>${(p * 100).toFixed(1)}%</span>
          </div>`;
      })
      .join("");
    html += `<div class="prob-list">${rows}</div>`;
  }

  box.innerHTML = html;
  box.classList.remove("hidden");
}

async function handlePredict() {
  if (!state.modelId) return;

  const status = $("predictStatus");
  const inputs = collectInputs();

  if (!Object.keys(inputs).length) {
    setStatus(status, "Enter at least one value.", "err");
    return;
  }

  $("predictBtn").disabled = true;
  setStatus(status, "Predicting...", "loading");

  try {
    const data = await apiRequest("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: state.modelId, inputs }),
    });
    setStatus(status, "Done.", "ok");
    renderPrediction(data);
  } catch (err) {
    setStatus(status, err.message, "err");
  } finally {
    $("predictBtn").disabled = false;
  }
}

/* ---------- Init ---------- */

$("uploadBtn").addEventListener("click", handleUpload);
$("trainBtn").addEventListener("click", handleTrain);
$("predictBtn").addEventListener("click", handlePredict);

/* ---------- Page switcher ---------- */

(function () {
  var DEFAULT_PAGE = "home";
  var pgs = Array.prototype.slice.call(document.querySelectorAll("section.page"));
  var links = Array.prototype.slice.call(document.querySelectorAll("nav a"));

  function route() {
    var h = (location.hash || "#" + DEFAULT_PAGE).slice(1);
    var id = pgs.some(function (p) { return p.id === h; }) ? h : DEFAULT_PAGE;
    pgs.forEach(function (p) { p.classList.toggle("on", p.id === id); });
    links.forEach(function (a) { a.classList.toggle("on", a.getAttribute("href") === "#" + id); });
    window.scrollTo(0, 0);
  }

  window.addEventListener("hashchange", route);
  route();
})();