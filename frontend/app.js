// SQLGPT frontend logic (pure HTML/CSS/JS)

const API_BASE = "http://127.0.0.1:8010";

const els = {
  question: document.getElementById("question"),
  schema: document.getElementById("schema"),
  model: document.getElementById("model"),
  generate: document.getElementById("generate"),
  sqlOut: document.getElementById("sqlOut"),
  copySql: document.getElementById("copySql"),
  rawOut: document.getElementById("rawOut"),
  meta: document.getElementById("meta"),
  metaModel: document.getElementById("metaModel"),
  metaLatency: document.getElementById("metaLatency"),
  metaStatus: document.getElementById("metaStatus"),
  statusText: document.getElementById("statusText"),
  statusDot: document.querySelector(".status__dot"),
  examples: document.getElementById("examples"),
  error: null,
};

let examples = [
  { q: "Find all customers from australia", s: "customers(id, name, country)" },
  { q: "List the names of employees in the sales department", s: "employees(id, name, department)" },
  { q: "Show products with price greater than 100", s: "products(id, name, price)" },
  { q: "Count orders per customer", s: "orders(id, customer_id, total)" },
  { q: "Find the average salary by department", s: "employees(id, name, salary, department)" },
];

function setStatus(kind, text) {
  if (!els.statusText) return;
  els.statusText.textContent = text;
  const dot = els.statusDot;
  dot.className = "status__dot";
  if (kind === "ok") dot.classList.add("status__dot--ok");
  else if (kind === "bad") dot.classList.add("status__dot--bad");
}

function showError(msg) {
  let err = document.getElementById("frontend-error");
  if (!err) {
    err = document.createElement("div");
    err.id = "frontend-error";
    err.className = "error";
    const panel = document.querySelector(".panel--input");
    panel.appendChild(err);
  }
  err.textContent = msg;
  err.style.display = "block";
}

function hideError() {
  const err = document.getElementById("frontend-error");
  if (err) err.style.display = "none";
}

function setBusy(busy) {
  els.generate.disabled = busy;
  els.generate.textContent = busy ? "Generating&hellip;" : "Generate SQL";
  setStatus(busy ? "" : "ok", busy ? "Backend working&hellip;" : "Backend online");
}

function escapeHtml(unsafe) {
  if (!unsafe) return "";
  return unsafe
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function renderSql(sql) {
  const code = els.sqlOut.querySelector("code");
  code.textContent = sql || "-- SQL appears here";
  els.sqlOut.scrollTop = 0;
}

function renderRaw(raw) {
  const code = els.rawOut.querySelector("code");
  code.textContent = raw || "-- raw output appears here";
}

function setMeta({ model, latency_ms, status }) {
  if (model) els.metaModel.textContent = model;
  if (latency_ms != null) els.metaLatency.textContent = latency_ms;
  if (status) els.metaStatus.textContent = status;
  els.meta.style.display = "flex";
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      setStatus("ok", `Backend online &middot; ${data.models.length} model(s) on ${data.device}`);
      await loadModels();
      return true;
    }
    throw new Error("health failed");
  } catch (e) {
    setStatus("bad", "Backend unreachable");
    showError(`Cannot reach backend at ${API_BASE}. Start it with:  cd backend && python app.py`);
    return false;
  }
}

async function loadModels() {
  try {
    const res = await fetch(`${API_BASE}/models`, { cache: "no-store" });
    if (!res.ok) throw new Error("models failed");
    const data = await res.json();
    const select = els.model;
    select.innerHTML = "";
    (data.models || []).forEach((m) => {
      const o = document.createElement("option");
      o.value = m.label;
      o.textContent = m.label + (m.loaded ? " (loaded)" : "");
      select.appendChild(o);
    });
    if (data.default) select.value = data.default;
  } catch (e) {
    // dropdown stays with hardcoded fallback
  }
}

async function generateSql() {
  const question = els.question.value.trim();
  if (!question) {
    showError("Please enter a question.");
    els.question.focus();
    return;
  }
  hideError();
  setBusy(true);
  renderSql("");
  renderRaw("");
  els.meta.style.display = "none";

  const payload = {
    question,
    db_schema: els.schema.value.trim() || null,
    model: els.model.value,
    max_new_tokens: 60,
    temperature: 0.0,
    top_k: 50,
  };

  try {
    const res = await fetch(`${API_BASE}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const data = await res.json();

    renderSql(data.sql);
    renderRaw(data.raw);
    setMeta({
      model: data.model || "SQLGPT-10M",
      latency_ms: data.latency_ms,
      status: data.sql.toUpperCase().startsWith("SELECT") || data.sql.toUpperCase().startsWith("WITH")
        ? "Valid SQL keyword"
        : "Check syntax",
    });
    if (!data.sql) showError("No SQL returned by the model.");
  } catch (e) {
    showError("Generation failed: " + e.message);
    renderSql("");
    renderRaw("");
  } finally {
    setBusy(false);
  }
}

function buildExamples() {
  els.examples.innerHTML = "";
  const label = document.createElement("span");
  label.className = "examples__label";
  label.textContent = "Try an example:";
  els.examples.appendChild(label);
  examples.forEach((ex) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "examples__chip";
    chip.textContent = ex.q;
    chip.title = "Schema: " + (ex.s || "none");
    chip.onclick = () => {
      els.question.value = ex.q;
      els.schema.value = ex.s || "";
      hideError();
    };
    els.examples.appendChild(chip);
  });
}

async function copySql() {
  const sql = els.sqlOut.querySelector("code").textContent;
  if (!sql || sql === "-- SQL appears here") return;
  try {
    await navigator.clipboard.writeText(sql);
    const btn = els.copySql;
    const old = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = old; }, 1400);
  } catch (e) {
    // fallback
    els.sqlOut.focus();
    document.execCommand("copy");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  buildExamples();
  els.generate.addEventListener("click", generateSql);
  els.copySql.addEventListener("click", copySql);
  // Enter with Ctrl/Cmd to generate
  [els.question, els.schema].forEach((ta) => {
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") generateSql();
    });
  });
  checkHealth();
});
