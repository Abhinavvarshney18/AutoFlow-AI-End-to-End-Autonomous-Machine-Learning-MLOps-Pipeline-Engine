const paths = {
  flow: '<path d="M10.8 13.2c-3.7-4.6-7.1-4.8-7.1-.9 0 3.8 3.4 3.8 7.1-.8l2.4-3c3.7-4.6 7.1-4.6 7.1-.8 0 3.9-3.4 3.7-7.1-.9" transform="translate(0 2)"/><path d="M8.4 17.3 15.6 6.7"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12v7c0 1.7 3.6 3 8 3s8-1.3 8-3v-7"/>',
  flask: '<path d="M9 3h6m-5 0v7l-6 9a1.4 1.4 0 0 0 1.2 2h13.6a1.4 1.4 0 0 0 1.2-2l-6-9V3M7 15h10"/>',
  box: '<path d="m12 3 9 5v8l-9 5-9-5V8l9-5Zm0 9 9-4M12 12 3 8m9 4v9M7.5 5.5l9 5"/>',
  activity: '<path d="M2 12h4l3-8 4 16 3-8h6"/>',
  book: '<path d="M3 5c3-1 6-.5 9 2 3-2.5 6-3 9-2v14c-3-1-6-.5-9 2-3-2.5-6-3-9-2V5Zm9 2v14"/>',
  external: '<path d="M13 5h6v6m0-6-8 8m6 0v6H5V7h6"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M10 10h4v4h-4zm0-7v3m4-3v3m-4 12v3m4-3v3M3 10h3m-3 4h3m12-4h3m-3 4h3"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  back: '<path d="M20 12H5m6-6-6 6 6 6"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  upload: '<path d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/>',
  download: '<path d="M12 4v12m-5-5 5 5 5-5M4 17v3h16v-3"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  play: '<path d="m8 5 12 7-12 7V5Z"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 5V4H4v12h1"/>',
  bolt: '<path d="m13 2-9 12h7l-1 8 10-12h-7l1-8Z"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  route: '<circle cx="6" cy="5" r="2"/><circle cx="18" cy="19" r="2"/><path d="M6 7v5a7 7 0 0 0 7 7h3m-10-7a7 7 0 0 1 7-7h6m-3-3 3 3-3 3"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 1 1 8 0v3m-4 4v3"/>',
  check: '<path d="m5 12 5 5L20 7"/>',
  rotate: '<path d="M3 12a9 9 0 1 0 3-7L3 8m0-5v5h5"/>',
};
const content = document.querySelector("#content");
const dialog = document.querySelector("#dialog");
const upload = document.querySelector("#upload");
const number = new Intl.NumberFormat();
const shortDate = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });
const fullDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const pageNames = { overview: "Overview", datasets: "Datasets", experiments: "Experiments",
  registry: "Model registry", releases: "Releases", deployments: "Deployments", monitor: "Monitoring" };
const labels = { completed: "Completed", running: "Training", queued: "Queued", failed: "Failed",
  active: "Live", paused: "Paused", stable: "Stable", collecting: "Collecting", drift: "Drift detected",
  classification: "Classification", regression: "Regression", auto: "Auto-detect", canceled: "Canceled",
  review: "Ready for rollout", shadow: "Shadow traffic", canary: "Canary live", rejected: "Gate failed",
  promoted: "Promoted", rolled_back: "Rolled back" };
let generation = 0;
let refreshTimer;
let toastTimer;
let runFilter = "all";
let predictionInputs = new Map();
const releaseDrafts = new Map();
const releaseResults = new Map();
const replaying = new Set();
let workspaceKey = sessionStorage.getItem("autoflow-workspace-key") || "";

function escape(value) {
  return String(value ?? "").replace(/[&<>"']/g, character =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
}

function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || ""}</svg>`;
}

function glyph(name, color = "") {
  return `<span class="glyph ${color}">${icon(name)}</span>`;
}

function badge(status) {
  return `<span class="tag ${status}"><span class="dot"></span>${labels[status] || escape(status)}</span>`;
}

function action(label, name, options = {}) {
  const { icon: symbol, type = "primary", id, disabled = false } = options;
  return `<button type="button" class="button ${type}" data-action="${escape(name)}"
    ${id ? `data-id="${escape(id)}"` : ""} ${disabled ? "disabled" : ""}>${symbol ? icon(symbol) : ""}${escape(label)}</button>`;
}

function link(label, location, options = {}) {
  const { icon: symbol, type = "secondary", download = false } = options;
  return `<a class="button ${type}" href="${escape(location)}"${download ? " download" : ""}>${symbol ? icon(symbol) : ""}${escape(label)}</a>`;
}

function heading(title, summary, side = "") {
  return `<div class="page-heading"><div><h1>${escape(title)}</h1><p>${escape(summary)}</p></div>${side}</div>`;
}

function panel(title, summary, body, side = "", wrap = true) {
  return `<section class="panel"><div class="panel-head"><div><h2>${escape(title)}</h2>
    ${summary ? `<p>${escape(summary)}</p>` : ""}</div>${side}</div>
    ${wrap ? `<div class="panel-body">${body}</div>` : body}</section>`;
}

function empty(title, message, side = "") {
  return `<div class="empty"><b>${escape(title)}</b><span>${escape(message)}</span>${side}</div>`;
}

function metric(label, value, foot = "") {
  return `<div class="metric"><span>${escape(label)}</span><b>${escape(value)}</b>
    ${foot ? `<span>${escape(foot)}</span>` : ""}</div>`;
}

function score(value) {
  return value === null || value === undefined ? "—" : Number(value).toFixed(3);
}

function table(headers, rows, compact = false) {
  return `<div class="table-wrap"><table${compact ? ' class="compact-table"' : ""}><thead><tr>${headers.map(name =>
    `<th scope="col">${escape(name)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function shortTime(date) {
  return date ? shortDate.format(new Date(date)) : "—";
}

function toast(message) {
  const target = document.querySelector("#toast");
  target.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { target.textContent = ""; }, 3900);
}

function errorBlock(error) {
  return `<p class="alert" role="alert">${escape(error.message || error)}</p>`;
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers);
  if (workspaceKey) headers.set("Authorization", `Bearer ${workspaceKey}`);
  const response = await fetch(path, { cache: "no-store", ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(" ") : data.detail;
    const error = new Error(detail || `Request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function send(path, body, method = "POST") {
  return api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

function setDialog(title, description, body) {
  dialog.innerHTML = `<div class="dialog-head"><div><h2 id="dialog-title">${escape(title)}</h2>
    <p>${escape(description)}</p></div><button type="button" class="icon-button" data-action="close"
    aria-label="Close">${icon("close")}</button></div>${body}`;
  if (!dialog.open) dialog.showModal();
}

function statsCard(title, value, foot, symbol, path) {
  return `<a class="stat" href="${path}"><span class="stat-top">${escape(title)}${icon(symbol)}</span>
    <strong class="stat-value">${number.format(value)}</strong><small>${escape(foot)}</small></a>`;
}

function runTable(runs, compact = false) {
  if (!runs.length) return empty("No experiments found", "Choose a dataset to start training.",
    action("New experiment", "new", { icon: "plus" }));
  const headers = compact ? ["Experiment", "Status", "CV score", ""] : ["Experiment", "Task", "Best model", "CV score", "Status", "Created", ""];
  return table(headers, runs.map(run => {
    const path = `#/runs/${run.id}`;
    const name = `<td><a href="${path}" class="row-link"><b>${escape(run.name)}</b></a>
      <small>${escape(run.dataset_name)}</small></td>`;
    const status = `<td>${badge(run.status)}</td>`;
    const grade = `<td><b>${score(run.score)}</b>${run.metric ? `<small>${escape(run.metric)}</small>` : ""}</td>`;
    const next = `<td><a href="${path}" class="icon-button" aria-label="Open ${escape(run.name)}">${icon("chevron")}</a></td>`;
    return `<tr data-target="${path}">${compact ? name + status + grade :
      name + `<td>${escape(labels[run.task])}</td><td class="table-model">${escape(run.model || "—")}</td>` +
      grade + status + `<td>${shortTime(run.created)}</td>`}${next}</tr>`;
  }).join(""), compact);
}

function chart(history) {
  const peak = Math.max(1, ...history.map(item => item.count));
  return `<div class="chart" aria-label="Prediction activity for the last seven days">${history.map(item => {
    const date = new Date(`${item.date}T12:00:00Z`);
    const label = new Intl.DateTimeFormat(undefined, { weekday: "short", timeZone: "UTC" }).format(date);
    const level = item.count ? Math.max(4, Math.round(100 * item.count / peak)) : 0;
    const volume = `${number.format(item.count)} prediction${item.count === 1 ? "" : "s"}`;
    return `<div class="chart-slot" role="img" title="${escape(item.date)} · ${volume}"
      aria-label="${escape(label)}, ${volume}">
      <div class="chart-track"><div class="chart-bar" style="--level:${level}%"></div></div><span>${escape(label)}</span></div>`;
  }).join("")}</div>`;
}

function releaseBoard(release, total) {
  if (!release) {
    return `<section class="release-board"><div class="release-board-copy">
      <div class="release-board-label">${icon("route")} Release routing</div>
      <h2>Release your first model</h2>
      <p>Choose a trained model to start serving predictions.</p>
      ${link("Open release center", "#/releases", { icon: "arrow", type: "console" })}
    </div></section>`;
  }
  const attempt = release.attempt;
  const candidateWeight = attempt?.phase === "canary" ? attempt.traffic : 0;
  const slug = encodeURIComponent(release.id);
  const node = (title, run, weight, candidate = false) => `
    <div class="routing-node ${candidate ? "routing-candidate" : ""} ${weight ? "with-traffic" : ""}">
      <div><span>${title}</span><code>${escape(run || "Unassigned")}</code></div>
      <strong>${weight}%</strong>
    </div>`;
  return `<section class="release-board" aria-label="Release routing">
    <div class="release-board-copy">
      <div class="release-board-label">${icon("route")} Release routing</div>
      <h2>${escape(release.name)}</h2>
      <code class="release-board-url"><b>POST</b> /api/releases/${escape(release.id)}/predict</code>
      <div class="actions">
        ${link("Open release", `#/releases/${slug}`, { icon: "arrow", type: "console" })}
        ${total > 1 ? link(`View all ${total} endpoints`, "#/releases", { type: "console-text" }) : ""}
      </div>
    </div>
    <div class="routing-diagram" aria-label="Traffic allocation">
      <div class="routing-heading"><span>TRAFFIC ALLOCATION</span>${badge(attempt?.phase || "active")}</div>
      <div class="routing-grid">
        <div class="routing-source">${icon("activity")}<span>Requests</span></div>
        <div class="routing-destinations">
          ${node("Champion", release.champion, 100 - candidateWeight)}
          ${node(attempt?.phase === "shadow" ? "Shadow candidate" : "Candidate", attempt?.candidate, candidateWeight, true)}
        </div>
      </div>
      <div class="routing-meter" role="img" aria-label="${100 - candidateWeight}% champion, ${candidateWeight}% candidate">
        <span style="width:${100 - candidateWeight}%"></span>
      </div>
    </div>
  </section>`;
}

async function overview() {
  const [data, health] = await Promise.all([
    api("/api/overview"), api("/health").catch(() => ({ training_worker: false })),
  ]);
  const { counts, traffic } = data;
  const status = health.training_worker
    ? '<span class="engine"><span class="dot"></span> Engine online</span>'
    : '<span class="engine offline"><span class="dot"></span> Worker unavailable</span>';
  const release = data.releases.find(item => item.attempt) || data.releases[0];
  const weeklyPredictions = traffic.history.reduce((sum, day) => sum + day.count, 0);
  return {
    poll: counts.training ? 2500 : 10000,
    html: heading("Workspace overview", "Track training, model releases, and prediction traffic.",
      `<div class="actions overview-actions">${status}${action("New experiment", "new", { icon: "plus" })}</div>`) + `
      <section class="stats" aria-label="Workspace totals">
        ${statsCard("Datasets", counts.datasets, "Available for training", "database", "#/datasets")}
        ${statsCard("Experiments", counts.experiments, `${counts.completed} completed · ${counts.training} in progress`, "flask", "#/experiments")}
        ${statsCard("Release endpoints", counts.releases, `${counts.active} direct deployment${counts.active === 1 ? "" : "s"}`, "route", "#/releases")}
        ${statsCard("Predictions", traffic.predictions, `Across ${number.format(traffic.requests)} API request${traffic.requests === 1 ? "" : "s"}`, "activity", "#/monitor")}
      </section>
      ${releaseBoard(release, counts.releases)}
      <div class="dashboard-grid">
        ${panel("Recent experiments", "Track training runs and cross-validation scores.",
          runTable(data.runs.slice(0, 4), true), link("All experiments", "#/experiments", { type: "text", icon: "arrow" }), false)}
        ${panel("Prediction activity", "Last 7 days", `<div class="traffic-volume">
          <strong>${number.format(weeklyPredictions)}</strong><span>prediction${weeklyPredictions === 1 ? "" : "s"}</span></div>${chart(traffic.history)}`,
          link("Monitoring", "#/monitor", { type: "text", icon: "arrow" }))}
      </div>`,
  };
}

async function datasets(id) {
  if (id) {
    const item = await api(`/api/datasets/${encodeURIComponent(id)}`);
    const { profile } = item;
    const columns = profile.columns.map(column => column.name);
    const preview = table(columns, profile.preview.map(row =>
      `<tr>${columns.map(name => `<td>${escape(row[name] === null ? "—" : row[name])}</td>`).join("")}</tr>`).join(""));
    return { html: `<a class="back" href="#/datasets">${icon("back")} Datasets</a>` +
      heading(item.name, item.sample ? "Built-in example dataset" : item.file_name, `<div class="actions">
        ${link("Download CSV", `/api/datasets/${id}/download`, { icon: "download", download: true })}
        ${action("New experiment", "new", { id, icon: "plus" })}</div>`) +
      `<div class="stack">
        ${panel("Dataset profile", "Counts are calculated before training cleanup.", `<div class="metrics">
          ${metric("Rows", number.format(profile.rows))}
          ${metric("Columns", columns.length)}
          ${metric("Missing values", number.format(profile.missing))}
          ${metric("Duplicate rows", number.format(profile.duplicates))}</div>`)}
        ${panel("Data preview", "First eight rows from the source file.", preview, "", false)}
        ${panel("Columns", "", table(["Column", "Type", "Missing", "Task if used as target"],
          profile.columns.map(column => `<tr><td><b>${escape(column.name)}</b></td>
            <td>${escape(column.kind)}</td><td>${number.format(column.missing)}</td>
            <td>${escape(labels[column.suggested_task])}</td></tr>`).join("")), "", false)}
      </div>` };
  }
  const items = await api("/api/datasets");
  const cards = items.map(item => `<a class="dataset-card" href="#/datasets/${item.id}">
    <div class="card-top">${glyph("database", "blue")}${item.sample ? '<span class="tag">Sample</span>' : ""}</div>
    <h2>${escape(item.name)}</h2><p>${escape(item.file_name)}</p>
    <div class="card-foot"><span>${number.format(item.profile.rows)} rows · ${item.profile.columns.length} columns</span>${icon("arrow")}</div>
    </a>`).join("");
  return { html: heading("Datasets", "Upload a tabular CSV or explore a built-in example.",
    action("Upload CSV", "upload", { icon: "upload" })) +
    (cards ? `<section class="cards">${cards}</section>` : `<section class="panel">${empty(
      "No datasets yet", "Start with a UTF-8 CSV containing 20 or more rows.",
      action("Upload CSV", "upload", { icon: "upload" }))}</section>`) };
}

async function experiments() {
  const runs = await api("/api/runs");
  const filtered = runFilter === "all" ? runs : runs.filter(run => run.status === runFilter);
  const select = `<select id="run-filter" class="filter" aria-label="Experiment status">
    ${["all", "completed", "running", "queued", "failed", "canceled"].map(status =>
      `<option value="${status}" ${status === runFilter ? "selected" : ""}>${labels[status] || "All statuses"}</option>`).join("")}</select>`;
  return { poll: runs.some(run => ["queued", "running"].includes(run.status)) ? 2300 : 0,
    html: heading("Experiments", "Compare model families, optimization trials, and validation results.",
      action("New experiment", "new", { icon: "plus" })) +
      panel("Training runs", `${filtered.length} of ${runs.length} experiments`, runTable(filtered), select, false) };
}

function plot(values) {
  const max = Math.max(.00001, ...values.map(value => Math.abs(value.importance)));
  return `<div class="plot">${values.slice(0, 12).map(value => {
    const width = 100 * Math.abs(value.importance) / max;
    return `<div class="plot-row"><span class="plot-label">${escape(value.feature)}</span>
      <div class="plot-track"><div class="plot-bar ${value.importance < 0 ? "negative" : ""}" style="width:${width}%"></div></div>
      <b class="plot-value">${score(value.importance)}</b></div>`;
  }).join("")}</div>`;
}

function trialTable(trials) {
  return table(["Trial", "Model family", "CV score", "Duration", "Configuration"],
    trials.slice().reverse().map(trial => `<tr><td>${trial.number}</td><td>${escape(trial.model)}</td>
      <td>${score(trial.score)}</td><td>${trial.seconds === undefined ? "—" : `${trial.seconds}s`}</td>
      <td>${trial.params ? `<details><summary>Parameters</summary>
        <pre class="code">${escape(JSON.stringify(trial.params, null, 2))}</pre></details>` : "Failed"}</td></tr>`).join(""));
}

async function runDetail(id) {
  const run = await api(`/api/runs/${encodeURIComponent(id)}`);
  const active = ["running", "queued"].includes(run.status);
  const completed = run.status === "completed";
  const result = run.result;
  const controls = completed ? `<div class="actions">
    ${link("Model bundle", `/api/runs/${id}/bundle`, { icon: "download", download: true })}
    ${run.deployed ? link("Test endpoint", `#/deployments/${id}`, { icon: "play", type: "primary" }) :
      action("Deploy model", "deploy", { id, icon: "box" })}</div>` :
      `<div class="actions">${badge(run.status)}${active ?
        action("Cancel run", "cancel-run", { id, type: "secondary" }) :
        action("Retry as new run", "retry-run", { id, icon: "rotate" })}</div>`;
  const top = `<a class="back" href="#/experiments">${icon("back")} Experiments</a>` +
    heading(run.name, `${run.dataset_name} · Target: ${run.config.target} · ${labels[result?.task || run.config.task]}`, controls);
  if (!completed) {
    const stage = run.status === "canceled" ? '<p class="quiet">The experiment was canceled.</p>' :
      run.error ? errorBlock(run.error) : `<div class="row between"><span>${escape(run.stage)}</span>
      <b>${run.progress}%</b></div><div class="progress-track" role="progressbar" aria-label="Training progress"
      aria-valuenow="${run.progress}" aria-valuemin="0" aria-valuemax="100">
      <div class="progress-bar" style="width:${run.progress}%"></div></div>`;
    const trials = run.live.trials || [];
    return { poll: active ? 1800 : 0, html: top + `<div class="stack">
      ${panel("Pipeline progress", `${run.config.budget} trial budget`, stage)}
      ${trials.length ? panel("Optimization trials", "", trialTable(trials), "", false) : ""}</div>` };
  }
  const leaderboard = table(["Rank", "Model family", "Mean CV", "Fold σ"], result.leaderboard.map((trial, index) =>
    `<tr><td>${index + 1}</td><td><b>${escape(trial.model)}</b> ${trial.family === result.winner.family ?
      `<span class="tag completed">${result.selection && result.selection !== "auto" ? "Selected" : "Winner"}</span>` : ""}</td>
      <td>${score(trial.score)}</td><td>${score(trial.std)}</td></tr>`).join(""));
  const measurements = Object.entries(result.metrics).map(([key, value]) => metric(
    { macro_f1: "Macro F1", accuracy: "Accuracy", r2: "R²", mae: "MAE", rmse: "RMSE" }[key] || key,
    score(value), "Holdout"
  )).join("");
  const detail = result.details;
  const meta = result.meta_learning.matched_runs;
  const confusion = result.confusion ? panel("Confusion matrix", "Rows are actual classes. Columns are predictions.",
    table(["Actual / Predicted", ...result.confusion.labels], result.confusion.matrix.map((row, index) =>
      `<tr><td><b>${escape(result.confusion.labels[index])}</b></td>${row.map(value => `<td>${value}</td>`).join("")}</tr>`).join("")),
    "", false) : "";
  return { html: top + `<div class="stack">
    ${panel(result.winner.model, `${detail.training_rows} training rows · ${detail.holdout_rows} holdout rows · ${detail.folds} CV folds`,
      `<div class="metrics">${metric(result.metric, score(result.winner.score), "Mean cross-validation")}${measurements}</div>
      <p class="notice mt">${meta ? `Meta-learning used ${meta} similar prior run${meta === 1 ? "" : "s"} to warm-start tuning.` :
        "The search used default starting configurations for this dataset profile."}
        ${detail.removed_rows ? ` Cleanup removed ${detail.removed_rows} duplicate or missing-target rows.` : ""}
        ${detail.dropped_features.length ? ` Constant features dropped: ${escape(detail.dropped_features.join(", "))}.` : ""}</p>`)}
    <div class="two-col">
      ${panel("Model leaderboard", `Best trial from each family by ${result.metric}.`, leaderboard, "", false)}
      ${panel("Feature importance", "Holdout score change after shuffling one input feature.", plot(result.importance))}
    </div>
    ${confusion}
    ${result.lineage ? panel("Training manifest", "Inspect the training data fingerprint, artifact digest, and pinned search inputs.",
      `<dl class="lineage">
        <div><dt>Dataset SHA-256</dt><dd><code>${escape(result.lineage.dataset_sha256)}</code></dd></div>
        <div><dt>Artifact SHA-256</dt><dd><code>${escape(result.lineage.artifact_sha256)}</code></dd></div>
        <div><dt>Engine SHA-256</dt><dd><code>${escape(result.lineage.engine_sha256)}</code></dd></div>
        <div><dt>Seed and runtime</dt><dd>${result.seed} · Python ${escape(result.lineage.python)}</dd></div>
        ${result.lineage.replayed_from ? `<div><dt>Replayed from</dt><dd><a href="#/runs/${escape(result.lineage.replayed_from)}">${escape(result.lineage.replayed_from)}</a></dd></div>` : ""}
      </dl>`, action("Replay training", "replay-run", { id, icon: "rotate", type: "secondary" })) : ""}
    ${panel("Optimization trials", "Cross-validation scores and parameters for each Bayesian search trial.",
      trialTable(result.trials), "", false)}</div>` };
}

async function registry() {
  const [runs, endpoints] = await Promise.all([api("/api/runs"), api("/api/releases")]);
  const versions = runs.filter(run => run.status === "completed");
  const installed = new Map(endpoints.map(endpoint => [endpoint.champion, endpoint.name]));
  const rows = versions.map(run => `<tr data-target="#/runs/${run.id}">
    <td><a class="row-link" href="#/runs/${run.id}"><b>${escape(run.name)}</b></a><small><code>${escape(run.id)}</code></small></td>
    <td>${escape(run.model)}<small>${escape(labels[run.task])}</small></td>
    <td>${escape(run.dataset_name)}</td><td><b>${score(run.score)}</b><small>${escape(run.metric)}</small></td>
    <td>${installed.has(run.id) ? `<span class="tag active">Champion</span><small>${escape(installed.get(run.id))}</small>` :
      '<span class="tag">Registered</span>'}</td><td>${link("Inspect model", `#/runs/${run.id}`, { type: "text" })}</td>
    </tr>`).join("");
  return { html: heading("Model registry", "Inspect trained versions, evaluation results, and their training manifests.",
    link("Open releases", "#/releases", { icon: "route", type: "primary" })) +
    panel("Registered models", `${versions.length} completed versions`, versions.length ?
      table(["Version", "Algorithm", "Dataset", "CV score", "Release role", ""], rows) :
      empty("No versions yet", "Complete a training run to register a model artifact.",
        action("New experiment", "new", { icon: "plus" })), "", false) };
}

function releasePath(id) {
  return `/api/releases/${encodeURIComponent(id)}`;
}

function versionLink(id, label = id) {
  return `<a class="inline-link" href="#/runs/${encodeURIComponent(id)}">${escape(label)}</a>`;
}

function rate(value) {
  return `${(100 * value).toFixed(1)}%`;
}

function releaseHistory(events) {
  const labels = { gate_passed: "Evaluation passed", gate_failed: "Evaluation failed", created: "Endpoint created",
    shadow: "Shadow started", canary: "Canary started", promote: "Promoted", abort: "Rollout stopped",
    rollback: "Champion restored", automatic_rollback: "Automatic rollback", retraining: "Retraining queued" };
  return `<ol class="event-list">${events.map(item => `<li>
    <span class="event-marker ${item.action.includes("rollback") ? "warn" : ""}"></span>
    <div><b>${escape(labels[item.action] || item.action)}</b><p>${escape(item.message)}</p>
    <time datetime="${escape(item.created)}">${escape(fullDate.format(new Date(item.created)))}</time></div></li>`).join("")}</ol>`;
}

function releaseResult(result) {
  return result ? `<b>Served by ${escape(result.route)} · ${escape(result.model)}</b>
    <pre class="code">${escape(JSON.stringify(result, null, 2))}</pre>` : "";
}

function gatePanel(attempt) {
  if (!attempt) return "";
  const gate = attempt.quality_gate;
  const checks = gate.data_checks;
  const sample = attempt.phase === "shadow" ? attempt.shadow : attempt.canary;
  const warning = !gate.passed || attempt.phase === "rolled_back";
  return panel("Release checks", `${number.format(gate.rows)} scored rows · ${gate.split === "external" ? "External evaluation dataset" : "Shared holdout"}`,
    `<div class="score-grid">
      ${metric(`Champion · ${gate.metric}`, score(gate.champion_score))}
      ${metric(`Candidate · ${gate.metric}`, score(gate.candidate_score))}
      ${metric("Allowed score drop", score(gate.max_drop))}
    </div><div class="gate-message ${warning ? "warning" : ""}">${icon(gate.passed ? "check" : "activity")}
     <span>${gate.passed ? "Candidate cleared the offline evaluation." : "The score fell below the release threshold."}</span></div>
    ${checks ? `<p class="section-label mt">From ${number.format(checks.uploaded_rows)} uploaded rows, excluded
      ${number.format(checks.training_overlap_rows)} training overlap${checks.training_overlap_rows === 1 ? "" : "s"},
      ${number.format(checks.duplicate_input_rows)} repeated input${checks.duplicate_input_rows === 1 ? "" : "s"}, and
      ${number.format(checks.missing_target_rows)} unlabeled row${checks.missing_target_rows === 1 ? "" : "s"}.</p>` : ""}
    ${sample?.requests ? `<div class="score-grid mt">
      ${metric("Observed requests", `${sample.requests} / ${attempt.min_requests}`)}
      ${metric("p95 inference latency", sample.p95_ms == null ? "—" : `${sample.p95_ms} ms`, `Budget ${attempt.max_p95_ms} ms`)}
      ${metric("Candidate errors", rate(sample.error_rate), `Budget ${rate(attempt.max_error_rate)}`)}
    </div>` : ""}`, badge(attempt.phase));
}

async function releases(id) {
  if (!id) {
    const items = await api("/api/releases");
    return { html: heading("Release center", "Manage champion models, release candidates, and stable prediction endpoints.",
      action("Create endpoint", "new-release", { icon: "plus" })) +
      (items.length ? `<section class="cards release-cards">${items.map(item => `<a class="dataset-card release-card" href="#/releases/${item.id}">
        <div class="card-top">${glyph("route")}${badge(item.attempt?.phase || "active")}</div>
        <h2>${escape(item.name)}</h2><p>Champion · <code>${escape(item.champion)}</code></p>
        <div class="card-foot"><span>${item.attempt ? "Rollout in progress" : "Stable endpoint"}</span>${icon("arrow")}</div>
      </a>`).join("")}</section>` : `<section class="panel">${empty("No release endpoints", "Choose a trained model to serve as the first champion.",
        action("Create endpoint", "new-release", { icon: "plus" }))}</section>`) };
  }
  const path = releasePath(id);
  const [item, monitor] = await Promise.all([api(path), api(`${path}/monitor`)]);
  const attempt = item.attempt;
  const phase = attempt?.phase;
  const share = phase === "canary" ? attempt.traffic : 0;
  const drift = monitor.features.filter(feature => feature.status === "drift");
  const start = !attempt ? action("Evaluate candidate", "stage-release", { id, icon: "plus" }) : "";
  const rollback = item.previous && !attempt ? action("Restore previous", "restore-release",
    { id, icon: "rotate", type: "secondary" }) : "";
  const phaseIndex = { review: 0, shadow: 1, canary: 2 }[phase] ?? -1;
  const rail = `<ol class="release-steps" aria-label="Rollout stages">${["Evaluate", "Shadow", "Canary", "Promote"].map((label, index) =>
    `<li class="${phaseIndex === index ? "current" : phaseIndex > index ? "done" : ""}">
      <span>${phaseIndex > index ? icon("check") : index + 1}</span><b>${label}</b></li>`).join("")}</ol>`;
  const actions = attempt ? `<div class="actions release-actions">
    ${phase === "review" ? action("Start shadow", "shadow-release", { id, type: "secondary" }) : ""}
    ${["review", "shadow"].includes(phase) ? action("Start canary", "canary-release", { id, icon: "route" }) : ""}
    ${phase === "canary" ? action("Promote candidate", "promote-release", {
      id, icon: "check", disabled: attempt.canary.requests < attempt.min_requests,
    }) : ""}
    ${action("Abort rollout", "abort-release", { id, type: "secondary" })}
    </div>` : "";
  const runtime = `<div id="release-state" hidden data-attempt="${attempt?.id || ""}" data-champion="${item.champion}"></div>
    <div class="traffic-split"><div class="split-model"><small>Champion</small>
    <b>${versionLink(item.champion, item.champion_name)}</b><strong>${100 - share}%</strong></div>
    <div class="split-model candidate-model"><small>Candidate</small>
    <b>${attempt ? versionLink(attempt.candidate) : "—"}</b><strong>${share}%</strong></div></div>
    <div class="split-track" role="img" aria-label="${100 - share}% champion, ${share}% candidate"><span style="width:${100 - share}%"></span></div>
    ${phase === "shadow" ? '<p class="section-label mt">Candidate receives mirrored requests. The champion serves every response.</p>' : ""}${actions}`;
  const sample = releaseDrafts.get(id) ?? JSON.stringify({ records: item.sample, explain: false }, null, 2);
  const tester = `<form data-id="${id}" id="release-predict">
    <label class="field" for="release-payload">Request body</label><textarea id="release-payload" class="json-editor mt"
      spellcheck="false" required>${escape(sample)}</textarea>
    <div class="actions mt"><button class="button primary" type="submit">${icon("play")} Send request</button>
      ${action(replaying.has(id) ? "Replaying requests…" : "Replay 40 sample requests", "release-traffic",
      { id, type: "secondary", disabled: replaying.has(id) })}</div>
    <div id="release-response" class="mt" aria-live="polite">${releaseResult(releaseResults.get(id))}</div></form>`;
  const notice = drift.length ? `<p class="notice">${drift.length} of ${monitor.features.length} champion features crossed the drift threshold.</p>` :
    `<p class="section-label">${monitor.window_rows < monitor.minimum_rows ? `Collecting data · ${monitor.window_rows} of ${monitor.minimum_rows} rows` :
      "All monitored input features are below the drift threshold."}</p>`;
  return { poll: 5000, html: `<a class="back" href="#/releases">${icon("back")} Release center</a>` +
    heading(item.name, "Route traffic and validate candidate versions at one stable URL.",
      `<div class="actions">${rollback}${start}</div>`) +
    `<div class="release-layout"><div class="stack">
      ${panel("Traffic control", "", rail + runtime, badge(phase || "active"))}
      ${gatePanel(attempt || item.latest_attempt)}
      ${panel("Endpoint tester", `POST ${path}/predict`, tester)}
      </div><aside class="stack">
      ${panel("Champion monitoring", "Drift is measured against the live model’s training baseline.",
        notice + `<div class="metrics mt">${metric("Predictions", number.format(monitor.predictions))}
          ${metric("Drifting inputs", drift.length)}</div>` +
        (drift.length ? `<div class="actions mt">${action("Queue retraining", "retrain-release", { id, icon: "bolt", type: "secondary" })}</div>` : ""))}
      ${panel("Release timeline", "Evaluation, routing, and rollback events.", releaseHistory(item.events))}
      </aside></div>` };
}

async function releaseDialog(command, id) {
  const creation = command === "new-release";
  const [runs, item, datasets] = await Promise.all([api("/api/runs"),
    creation ? null : api(releasePath(id)), creation ? [] : api("/api/datasets")]);
  const options = runs.filter(run => run.status === "completed" && (creation || run.id !== item.champion));
  const models = options.map(run => `<option value="${run.id}">${escape(run.name)} · ${escape(labels[run.task])}</option>`).join("");
  if (command !== "retrain-release" && !options.length) {
    setDialog("No eligible models", "Complete a training experiment to make a model available.",
      `<div class="form">${link("View experiments", "#/experiments")}</div>`);
    return;
  }
  const datasetsOptions = datasets.map(dataset => `<option value="${dataset.id}">${escape(dataset.name)}</option>`).join("");
  const fields = creation ? `<label class="field">Endpoint name<input name="name" required maxlength="100" placeholder="Customer churn"></label>
    <label class="field">URL slug<input name="slug" required pattern="[a-z0-9](?:[a-z0-9\\-]{0,47}[a-z0-9])?" placeholder="customer-churn"></label>
    <label class="field">Champion model<select name="run_id" required>${models}</select></label>` :
    command === "retrain-release" ? `<label class="field">Fresh labeled dataset<select name="dataset_id" required>
      <option value="">Choose an uploaded dataset</option>${datasetsOptions}</select></label>` :
    `<label class="field">Candidate model<select name="run_id" required>${models}</select></label>
      <label class="field">Evaluation data<select name="evaluation_dataset_id">
        <option value="">Shared holdout for the same training dataset</option>${datasetsOptions}</select>
        <small class="quiet">An external dataset needs 20 distinct labeled inputs after training overlaps are removed.</small></label>
      <div class="two-col"><label class="field">Max score drop<input name="max_drop" type="number" min="0" max=".5" step=".01" value=".03" required></label>
      <label class="field">Minimum canary requests<input name="min_requests" type="number" min="3" max="100" value="5" required></label></div>
      <div class="two-col"><label class="field">Max p95 latency (ms)<input name="max_p95_ms" type="number" min=".01" max="5000" step=".01" value="500" required></label>
      <label class="field">Max candidate errors (%)<input name="max_error_rate" type="number" min="0" max="50" step="1" value="5" required></label></div>`;
  const title = creation ? "Create release endpoint" : command === "retrain-release" ? "Queue drift retraining" : "Evaluate candidate";
  const summary = creation ? "The champion will receive all traffic until a rollout starts." : command === "retrain-release" ?
    "Upload recent labeled data from Datasets before starting." : "Both models must pass the same input and output contract.";
  setDialog(title, summary, `<form class="form" id="release-form" data-id="${id || ""}" data-command="${command}">
    ${fields}<div class="form-message" role="status"></div>
    <div class="form-foot">${action("Cancel", "close", { type: "secondary" })}
    <button class="button primary" type="submit">${title}</button></div></form>`);
  if (creation) {
    const name = dialog.querySelector('[name="name"]');
    const slug = dialog.querySelector('[name="slug"]');
    name.addEventListener("input", () => {
      if (!slug.dataset.edited) slug.value = name.value.toLowerCase().trim().replace(/[^a-z0-9]+/g, "-").slice(0, 49).replace(/-$/, "");
    });
    slug.addEventListener("input", () => { slug.dataset.edited = "true"; });
  } else if (id === "customer-churn" && command === "stage-release" && options.some(run => run.id === "demo-churn-neural")) {
    dialog.querySelector('[name="run_id"]').value = "demo-churn-neural";
    dialog.querySelector('[name="max_drop"]').value = ".06";
  }
}

function openAccess() {
  setDialog("Workspace access", "Enter your operator or read-only access key.", `
    <form class="form" id="access-form"><label class="field">Access key<input name="key" type="password" autocomplete="off" required></label>
    <div class="form-message" role="status"></div><div class="form-foot">
    <button class="button primary" type="submit">Unlock workspace</button></div></form>`);
}

function endpointPath(id) {
  return `/api/deployments/${encodeURIComponent(id)}/predict`;
}

async function deployments(id) {
  const items = await api("/api/deployments");
  if (id) {
    const item = items.find(entry => entry.id === id);
    if (!item) throw new Error("Deployment not found.");
    const path = endpointPath(id);
    const sample = JSON.stringify({ records: item.sample, explain: true }, null, 2);
    const editor = predictionInputs.get(id) ?? sample;
    return { html: `<a class="back" href="#/deployments">${icon("back")} Deployments</a>` +
      heading(item.name, `${item.model} · ${labels[item.task]} · ${item.dataset_name}`,
        `<div class="actions">${badge(item.active ? "active" : "paused")}
          ${action(item.active ? "Pause endpoint" : "Resume endpoint", item.active ? "pause" : "deploy",
            { id, type: "secondary" })}</div>`) +
      `<div class="stack">
        ${panel("Prediction endpoint", "Send JSON records to the endpoint.",
          `<div class="row between"><code class="code">POST ${escape(path)}</code>
            ${action("Copy URL", "copy", { icon: "copy", id, type: "secondary" })}</div>
            <div class="actions mt">${link("Monitor endpoint", `#/monitor/${id}`, { icon: "activity" })}
            ${link("Model bundle", `/api/runs/${id}/bundle`, { icon: "download", download: true })}
            ${link("View experiment", `#/runs/${id}`)}</div>`)}
        <div class="two-col">
          ${panel("Test a prediction", "Edit the sample payload or paste your own records.",
            `<form id="predict-form" data-id="${escape(id)}">
              <label class="field" for="prediction-json">Request body</label>
              <textarea class="json-editor mt" spellcheck="false" required id="prediction-json">${escape(editor)}</textarea>
              <div class="actions mt"><button type="submit" class="button primary" ${item.active ? "" : "disabled"}>
              ${icon("play")} Send request</button>${action("Reset sample", "sample", { id, type: "secondary" })}</div>
              <div id="prediction-response" class="mt" role="region" aria-live="polite"></div>
            </form>`)}
          ${panel("Input schema", "Omitted values and nulls use the trained missing-value handling.",
            table(["Field", "Type"], item.schema.map(column =>
              `<tr><td><b>${escape(column.name)}</b></td><td>${escape(column.kind)}</td></tr>`).join("")), "", false)}
        </div>
      </div>` };
  }
  const rows = items.map(item => `<tr data-target="#/deployments/${item.id}">
    <td><a class="row-link" href="#/deployments/${item.id}"><b>${escape(item.name)}</b></a>
    <small>${escape(item.dataset_name)}</small></td><td>${escape(item.model)}</td><td>${badge(item.active ? "active" : "paused")}</td>
    <td>${shortTime(item.created)}</td><td>${link("Test endpoint", `#/deployments/${item.id}`, { type: "text" })}</td></tr>`).join("");
  return { html: heading("Deployments", "Manage prediction endpoints and download standalone Docker bundles.") +
    panel("Model endpoints", "", rows ? table(["Deployment", "Model", "Status", "Created", ""], rows) :
      empty("No deployments yet", "Deploy a completed experiment to create its prediction endpoint.",
        link("View experiments", "#/experiments")), "", false) };
}

async function monitor(id) {
  const items = await api("/api/deployments");
  if (!items.length) return { html: heading("Monitoring", "Inspect serving traffic and distribution drift.") +
    `<section class="panel">${empty("No endpoints to monitor", "Deploy an experiment and send prediction requests.",
      link("View experiments", "#/experiments"))}</section>` };
  const item = items.find(entry => entry.id === id) || items[0];
  const report = await api(`/api/deployments/${item.id}/monitor`);
  const count = report.features.filter(feature => feature.status === "drift").length;
  const selector = `<select id="monitor-select" class="filter" aria-label="Monitored deployment">
    ${items.map(entry => `<option value="${entry.id}" ${entry.id === item.id ? "selected" : ""}>
      ${escape(entry.name)}</option>`).join("")}</select>`;
  const features = report.features.map(feature => `<tr><td><b>${escape(feature.feature)}</b></td>
    <td>${escape(feature.kind)}</td><td>${score(feature.psi)}</td><td>${badge(feature.status)}</td></tr>`).join("");
  const readiness = report.window_rows < report.minimum_rows
    ? `Collecting rows for drift checks · ${report.window_rows} of ${report.minimum_rows} needed.`
    : `${count} of ${report.features.length} features above the PSI threshold of ${report.threshold}.`;
  return { poll: 5000, html: heading("Monitoring", "Compare live prediction inputs with the model’s training baseline.", selector) +
    `<div class="stack">
      ${panel(item.name, report.recent.length ? `Last request ${fullDate.format(new Date(report.recent[0]))}` :
        "Waiting for prediction traffic.", `<div class="metrics">
          ${metric("Predictions", number.format(report.predictions))}
          ${metric("API requests", number.format(report.requests))}
          ${metric("Median inference latency", report.latency_ms == null ? "—" : `${report.latency_ms} ms`)}
          ${metric("Rows in drift window", number.format(report.window_rows), "Up to 500 rows")}
        </div><p class="notice mt">${escape(readiness)}</p>`,
        link("Test endpoint", `#/deployments/${item.id}`, { type: "text", icon: "play" }))}
      ${panel("Feature drift", "Population Stability Index for each input feature.",
        table(["Feature", "Type", "PSI", "Status"], features), "", false)}
      ${panel("Prediction activity", "Predictions per day in the workspace time zone.", chart(report.history))}
    </div>` };
}

async function openNew(preselected) {
  const items = await api("/api/datasets");
  if (!items.length) {
    setDialog("New experiment", "Upload a dataset to configure a training run.",
      `<div class="form">${action("Upload CSV", "upload", { icon: "upload" })}</div>`);
    return;
  }
  setDialog("New experiment", "Choose a dataset, target column, and search budget.", `
    <form id="run-form" class="form">
      <label class="field">Dataset<select id="run-dataset" name="dataset_id" required>
        ${items.map(item => `<option value="${item.id}" ${item.id === preselected ? "selected" : ""}>${escape(item.name)}</option>`).join("")}
      </select></label>
      <label class="field">Experiment name<input name="name" id="run-name" maxlength="100" required></label>
      <div class="two-col">
        <label class="field">Target column<select id="run-target" name="target" required></select></label>
        <label class="field">Task<select id="run-task" name="task">
          <option value="auto">Auto-detect</option><option value="classification">Classification</option>
          <option value="regression">Regression</option></select></label>
      </div>
      <label class="field">Model selection<select name="model_family">
        <option value="auto">Best cross-validation score</option><option value="linear">Linear model</option>
        <option value="forest">Random forest</option><option value="boosting">Gradient boosting</option>
        <option value="neural">Neural network</option>
      </select></label>
      <label class="field">Search budget<select name="budget">
        <option value="10">Quick · 10 trials</option><option value="16" selected>Balanced · 16 trials</option>
        <option value="28">Thorough · 28 trials</option><option value="40">Extended · 40 trials</option>
      </select></label>
      <label class="checkbox"><input type="checkbox" name="auto_deploy" checked> Automatically deploy the winning model</label>
      <div id="form-message" role="status"></div>
      <div class="form-foot">${action("Cancel", "close", { type: "secondary" })}
        <button class="button primary" type="submit">${icon("play")} Start training</button></div>
    </form>`);
  const dataset = document.querySelector("#run-dataset");
  const target = document.querySelector("#run-target");
  const name = document.querySelector("#run-name");
  const task = document.querySelector("#run-task");
  const selectedDataset = () => items.find(item => item.id === dataset.value);
  function updateSuggestion() {
    const column = selectedDataset().profile.columns.find(column => column.name === target.value);
    task.options[0].textContent = `Auto · ${labels[column.suggested_task]}`;
  }
  function updateFields() {
    const item = selectedDataset();
    const columns = item.profile.columns;
    const suggested = item.target || columns.at(-1).name;
    target.innerHTML = columns.map(column =>
      `<option value="${escape(column.name)}" ${column.name === suggested ? "selected" : ""}>${escape(column.name)}</option>`).join("");
    name.value = `${item.name} experiment`.slice(0, 100);
    updateSuggestion();
  }
  dataset.addEventListener("change", updateFields);
  target.addEventListener("change", updateSuggestion);
  updateFields();
}

async function openSearch() {
  setDialog("Search workspace", "Find datasets, experiments, deployments, and pages.", `
    <div class="form"><label class="field">Search<input id="search-term" type="search" placeholder="Search by name" autofocus></label>
    <div class="search-results" id="search-results">${icon("clock")} Loading workspace…</div></div>`);
  const input = document.querySelector("#search-term");
  const destination = document.querySelector("#search-results");
  const pages = Object.entries(pageNames).map(([key, title]) => [title, `#/${key}`, "Page"]);
  const [ds, runs, deployed, releaseItems] = await Promise.all([
    api("/api/datasets"), api("/api/runs"), api("/api/deployments"), api("/api/releases"),
  ]);
  const all = [...pages, ...ds.map(item => [item.name, `#/datasets/${item.id}`, "Dataset"]),
    ...runs.map(run => [run.name, `#/runs/${run.id}`, "Experiment"]),
    ...deployed.map(item => [item.name, `#/deployments/${item.id}`, "Deployment"]),
    ...releaseItems.map(item => [item.name, `#/releases/${item.id}`, "Release endpoint"])];
  function filter() {
    const query = input.value.toLowerCase().trim();
    const matches = all.filter(item => `${item[0]} ${item[2]}`.toLowerCase().includes(query)).slice(0, 30);
    destination.innerHTML = matches.map(([title, href, type]) =>
      `<a class="search-result" href="${href}" data-action="search-result"><span>${escape(title)}</span><small>${type}</small></a>`).join("") ||
      '<p class="quiet">No results.</p>';
  }
  input.addEventListener("input", filter);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") destination.querySelector("a")?.click();
  });
  filter();
}

function matchRoute() {
  const [page, id] = location.hash.replace(/^#\/?/, "").split("/");
  const activePage = page === "runs" ? "experiments" : (Object.hasOwn(pageNames, page) ? page : "overview");
  return { page: page === "runs" && id ? "runs" : activePage, activePage, id };
}

async function render(silent = false) {
  clearTimeout(refreshTimer);
  const version = ++generation;
  const { page, activePage, id } = matchRoute();
  document.querySelector("#crumb").textContent = pageNames[activePage];
  document.title = `${pageNames[activePage]} · AutoFlow AI`;
  document.querySelectorAll(".nav a").forEach(anchor => {
    if (anchor.dataset.page === activePage) anchor.setAttribute("aria-current", "page");
    else anchor.removeAttribute("aria-current");
  });
  if (!silent) {
    content.setAttribute("aria-busy", "true");
    content.innerHTML = '<div class="loading"><span class="spinner"></span> Loading workspace</div>';
  }
  try {
    const views = { overview, datasets, experiments, runs: runDetail, registry, releases, deployments, monitor };
    const result = await views[page](id);
    if (version !== generation) return;
    if (content.dataset.lastHtml !== result.html || !silent) {
      const currentFocus = document.activeElement;
      const focusId = currentFocus && content.contains(currentFocus) ? currentFocus.id : "";
      const cursor = currentFocus instanceof HTMLTextAreaElement
        ? [currentFocus.selectionStart, currentFocus.selectionEnd] : null;
      content.innerHTML = result.html;
      content.dataset.lastHtml = result.html;
      if (focusId) {
        const restored = document.getElementById(focusId);
        restored?.focus({ preventScroll: true });
        if (cursor) restored?.setSelectionRange(...cursor);
      }
    }
    if (result.poll) refreshTimer = setTimeout(() => render(true), result.poll);
  } catch (error) {
    if (version !== generation) return;
    content.dataset.lastHtml = "";
    if (error.status === 401) {
      document.querySelector("#access-key").hidden = false;
      content.innerHTML = heading("Workspace locked", "This workspace requires an access key.",
        action("Unlock workspace", "access", { icon: "lock" }));
      return;
    }
    content.innerHTML = errorBlock(error) + `<div class="mt">${action("Retry", "refresh", { type: "secondary" })}</div>`;
  } finally {
    if (version === generation) content.setAttribute("aria-busy", "false");
  }
}

function move(path) {
  if (location.hash === path) render();
  else location.hash = path;
}

function closeMenu() {
  document.querySelector("#sidebar").classList.remove("open");
  document.querySelector(".menu-toggle").setAttribute("aria-expanded", "false");
}

async function submitRollout(id, command, percent) {
  const state = document.querySelector("#release-state")?.dataset;
  if (!state) throw new Error("The release page changed. Refresh before continuing.");
  if (command === "restore") {
    await send(`${releasePath(id)}/rollback`, { champion: state.champion });
  } else {
    if (!state.attempt) throw new Error("This rollout is no longer active.");
    await send(`${releasePath(id)}/rollout`, { attempt_id: state.attempt, action: command, percent });
  }
  await render(true);
}

async function replayTraffic(id) {
  if (replaying.has(id)) return;
  replaying.add(id);
  try {
    const item = await api(releasePath(id));
    const totals = { champion: 0, canary: 0, fallback: 0 };
    for (let index = 0; index < 40; index += 4) {
      const batch = await Promise.all(Array.from({ length: 4 }, () =>
        send(`${releasePath(id)}/predict`, { records: item.sample })));
      batch.forEach(result => { totals[result.route]++; });
    }
    toast(`40 requests · ${totals.champion} champion · ${totals.canary} canary · ${totals.fallback} fallback`);
  } finally {
    replaying.delete(id);
    if (matchRoute().id === id) await render(true);
  }
}

document.querySelectorAll("[data-icon]").forEach(element => { element.innerHTML = icon(element.dataset.icon); });
api("/api/access").then(config => { document.querySelector("#access-key").hidden = !config.protected; }).catch(() => {});
window.addEventListener("hashchange", () => {
  closeMenu();
  window.scrollTo(0, 0);
  render();
});
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (!dialog.open) openSearch().catch(error => toast(error.message));
  }
});
document.addEventListener("click", async event => {
  const download = event.target.closest("a[download]");
  if (download && workspaceKey) {
    event.preventDefault();
    try {
      const response = await fetch(download.href, { headers: { Authorization: `Bearer ${workspaceKey}` } });
      if (!response.ok) throw new Error(`Download failed (${response.status}).`);
      const url = URL.createObjectURL(await response.blob());
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] ||
        download.download || "autoflow-download";
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
    } catch (error) { toast(error.message); }
    return;
  }
  const target = event.target.closest("[data-action]");
  if (!target) {
    const row = event.target.closest("tr[data-target]");
    if (row && !event.target.closest("a, button, input, summary, select") && !window.getSelection()?.toString()) {
      move(row.dataset.target);
    }
    return;
  }
  const { action: command, id } = target.dataset;
  try {
    if (command === "new") await openNew(id);
    if (command === "search") await openSearch();
    if (command === "access") openAccess();
    if (["new-release", "stage-release", "retrain-release"].includes(command)) await releaseDialog(command, id);
    if (command === "canary-release") {
      setDialog("Start a canary", "The selected share of requests will be routed to the candidate.",
        `<form class="form" id="canary-form" data-id="${id}"><label class="field">Candidate traffic
          <select name="percent"><option value="5">5%</option><option value="20" selected>20%</option>
          <option value="35">35%</option><option value="50">50%</option></select>
          </label><div class="form-message" role="status"></div><div class="form-foot">
          ${action("Cancel", "close", { type: "secondary" })}<button type="submit" class="button primary">Start canary</button></div></form>`);
    }
    if (["shadow-release", "promote-release", "abort-release", "restore-release"].includes(command)) {
      target.disabled = true;
      await submitRollout(id, command.replace("-release", ""));
      target.disabled = false;
    }
    if (command === "release-traffic") {
      target.disabled = true;
      toast("Sending 40 sample requests…");
      await replayTraffic(id);
      target.disabled = false;
    }
    if (["cancel-run", "retry-run", "replay-run"].includes(command)) {
      target.disabled = true;
      const run = await send(`/api/runs/${encodeURIComponent(id)}/${command.replace("-run", "")}`, {});
      move(`#/runs/${run.id}`);
    }
    if (command === "close" || command === "search-result") dialog.close();
    if (command === "upload") upload.click();
    if (command === "refresh") render();
    if (command === "menu") {
      const open = document.querySelector("#sidebar").classList.toggle("open");
      target.setAttribute("aria-expanded", String(open));
    }
    if (command === "deploy" || command === "pause") {
      target.disabled = true;
      const active = command === "deploy";
      await send(`/api/deployments/${encodeURIComponent(id)}`, { active }, "PUT");
      toast(active ? "Prediction endpoint is live." : "Prediction endpoint paused.");
      move(`#/deployments/${id}`);
    }
    if (command === "sample") {
      const sample = await api(`/api/runs/${encodeURIComponent(id)}/sample`);
      const value = JSON.stringify(sample, null, 2);
      predictionInputs.set(id, value);
      document.querySelector("#prediction-json").value = value;
      document.querySelector("#prediction-response").innerHTML = "";
    }
    if (command === "copy") {
      const url = new URL(endpointPath(id), location.href).href;
      if (navigator.clipboard) await navigator.clipboard.writeText(url);
      else {
        const field = document.createElement("textarea");
        field.value = url;
        document.body.append(field);
        field.select();
        document.execCommand("copy");
        field.remove();
      }
      toast("Prediction URL copied.");
    }
  } catch (error) {
    if (target.tagName === "BUTTON") target.disabled = false;
    toast(error.message);
  }
});

document.addEventListener("change", event => {
  if (event.target.id === "run-filter") {
    runFilter = event.target.value;
    render(true);
  }
  if (event.target.id === "monitor-select") move(`#/monitor/${event.target.value}`);
});

upload.addEventListener("change", async () => {
  const file = upload.files[0];
  upload.value = "";
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  toast("Uploading dataset…");
  try {
    const item = await api("/api/datasets", { method: "POST", body: form });
    if (dialog.open) dialog.close();
    toast("Dataset uploaded.");
    move(`#/datasets/${item.id}`);
  } catch (error) {
    toast(error.message);
  }
});

document.addEventListener("input", event => {
  if (event.target.id === "prediction-json") {
    predictionInputs.set(event.target.form.dataset.id, event.target.value);
  }
  if (event.target.id === "release-payload") {
    releaseDrafts.set(event.target.form.dataset.id, event.target.value);
  }
});

document.addEventListener("submit", async event => {
  event.preventDefault();
  const form = event.target;
  const button = form.querySelector("[type=submit]");
  if (["release-form", "canary-form", "access-form", "release-predict"].includes(form.id)) {
    const values = Object.fromEntries(new FormData(form));
    const id = form.dataset.id;
    button.disabled = true;
    const response = form.querySelector(".form-message, #release-response");
    try {
      if (form.id === "access-form") {
        workspaceKey = values.key.trim();
        try {
          await api("/api/overview");
        } catch (error) {
          workspaceKey = sessionStorage.getItem("autoflow-workspace-key") || "";
          throw error;
        }
        sessionStorage.setItem("autoflow-workspace-key", workspaceKey);
        dialog.close();
        await render();
      } else if (form.id === "canary-form") {
        await submitRollout(id, "canary", Number(values.percent));
        dialog.close();
      } else if (form.id === "release-predict") {
        const payload = JSON.parse(form.querySelector("#release-payload").value);
        const result = await send(`${releasePath(id)}/predict`, payload);
        releaseResults.set(id, result);
        if (result.rolled_back) {
          await render(true);
          toast("Automatic rollback triggered. The champion served this response.");
        }
        if (matchRoute().id === id) document.querySelector("#release-response").innerHTML = releaseResult(result);
      } else {
        const command = form.dataset.command;
        if (command === "new-release") {
          const created = await send("/api/releases", values);
          dialog.close();
          move(`#/releases/${created.id}`);
        } else if (command === "retrain-release") {
          const run = await send(`${releasePath(id)}/retrain`, values);
          dialog.close();
          move(`#/runs/${run.id}`);
        } else {
          values.evaluation_dataset_id ||= null;
          for (const key of ["max_drop", "max_p95_ms", "min_requests"]) values[key] = Number(values[key]);
          values.max_error_rate = Number(values.max_error_rate) / 100;
          const attempt = await send(`${releasePath(id)}/candidates`, values);
          dialog.close();
          await render(true);
          toast(attempt.quality_gate.passed ? "Candidate passed evaluation." : "Candidate failed the quality gate.");
        }
      }
    } catch (error) {
      response.innerHTML = errorBlock(error);
    } finally {
      button.disabled = false;
    }
    return;
  }
  if (form.id === "run-form") {
    const values = Object.fromEntries(new FormData(form));
    values.budget = Number(values.budget);
    values.auto_deploy = values.auto_deploy === "on";
    button.disabled = true;
    try {
      const run = await send("/api/runs", values);
      dialog.close();
      toast("Experiment added to the training queue.");
      move(`#/runs/${run.id}`);
    } catch (error) {
      form.querySelector("#form-message").innerHTML = errorBlock(error);
      button.disabled = false;
    }
  }
  if (form.id === "predict-form") {
    const response = form.querySelector("#prediction-response");
    button.disabled = true;
    response.textContent = "Running prediction…";
    try {
      const value = JSON.parse(form.querySelector("#prediction-json").value);
      const result = await send(endpointPath(form.dataset.id), value);
      response.innerHTML = `<b>Response</b><pre class="code">${escape(JSON.stringify(result, null, 2))}</pre>`;
    } catch (error) {
      response.innerHTML = errorBlock(error);
    } finally {
      button.disabled = false;
    }
  }
});

render();
