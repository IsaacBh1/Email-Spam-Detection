/* SpamShield frontend — talks to the Flask API in ../server.py. */
(() => {
  "use strict";

  const API = ""; // same origin

  const EXAMPLES = {
    spam: {
      subject: "CONGRATULATIONS!!! You have WON $1,000,000",
      body: `Dear lucky winner,

You have been selected to receive a cash prize of $1,000,000.
Click here to claim your reward now: http://bit.ly/free-money
Provide your bank account details and credit card number to receive the prize.
Act now, this offer expires in 24 hours!

Regards,
Prize Department`,
    },
    ham: {
      subject: "Re: kernel patch for the network driver",
      body: `Hi all,

The new kernel patch is in the git tree.
I tested it on my machine and the network driver works fine now.
Thanks for the report.

Alan`,
    },
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    form: $("classify-form"),
    subject: $("subject"),
    body: $("body"),
    charCount: $("char-count"),
    analyzeBtn: $("analyze-btn"),
    clearBtn: $("clear-btn"),
    error: $("error"),
    empty: $("result-empty"),
    result: $("result"),
    badge: $("result-badge"),
    verdictRow: document.querySelector(".verdict-row"),
    verdictIcon: $("verdict-icon"),
    verdictLabel: $("verdict-label"),
    verdictSub: $("verdict-sub"),
    spamPct: $("spam-pct"),
    hamPct: $("ham-pct"),
    spamBar: $("spam-bar"),
    hamBar: $("ham-bar"),
    spamTokens: $("spam-tokens"),
    hamTokens: $("ham-tokens"),
    stats: $("result-stats"),
    time: $("result-time"),
    statusDot: $("status-dot"),
    statusText: $("status-text"),
  };

  const pct = (value) => `${(value * 100).toFixed(1)}%`;
  const ms = (value) => `${Math.round(value)} ms`;

  /* ---------- status + model info ---------- */
  async function init() {
    try {
      const health = await fetchJson(`${API}/api/health`);
      els.statusDot.classList.add(health.model_ready ? "ok" : "off");
      els.statusText.textContent = health.model_ready ? "Model ready" : "Model missing";
    } catch {
      els.statusDot.classList.add("off");
      els.statusText.textContent = "API offline";
    }

    try {
      const info = await fetchJson(`${API}/api/model`);
      $("m-name").textContent = info.model_name || "—";
      $("m-algo").textContent = info.algorithm || "—";
      $("m-features").textContent = info.features || "—";
      $("m-f1").textContent = formatMetric(info.test_f1);
      $("m-acc").textContent = formatMetric(info.test_accuracy);
      $("m-auc").textContent = formatMetric(info.roc_auc);
      $("m-trained").textContent = info.trained_at
        ? `Trained ${info.trained_at.replace("T", " ")} · ${Number(info.dataset_size).toLocaleString()} emails`
        : "";
    } catch {
      $("m-name").textContent = "Could not load model info";
    }
  }

  function formatMetric(value) {
    return typeof value === "number" && Number.isFinite(value) ? value.toFixed(4) : "—";
  }

  async function fetchJson(url, options) {
    const response = await fetch(url, options);
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (!response.ok) {
      throw new Error((data && data.error) || `Request failed (${response.status})`);
    }
    return data;
  }

  /* ---------- form behaviour ---------- */
  function updateCharCount() {
    const length = els.body.value.length;
    els.charCount.textContent = `${length.toLocaleString()} character${length === 1 ? "" : "s"}`;
  }

  function setExample(kind) {
    const example = EXAMPLES[kind];
    if (!example) return;
    els.subject.value = example.subject;
    els.body.value = example.body;
    updateCharCount();
    hideError();
    els.body.focus();
  }

  function clearForm() {
    els.subject.value = "";
    els.body.value = "";
    updateCharCount();
    hideError();
    els.result.hidden = true;
    els.empty.hidden = false;
    els.badge.hidden = true;
    els.subject.focus();
  }

  function showError(message) {
    els.error.textContent = message;
    els.error.hidden = false;
  }

  function hideError() {
    els.error.hidden = true;
    els.error.textContent = "";
  }

  function setLoading(loading) {
    els.analyzeBtn.disabled = loading;
    els.analyzeBtn.classList.toggle("loading", loading);
    els.analyzeBtn.querySelector(".btn-label").textContent = loading
      ? "Analyzing…"
      : "Analyze email";
  }

  /* ---------- rendering ---------- */
  function renderResult(data) {
    const isSpam = data.label === "spam";
    const confidence = isSpam ? data.spam_probability : data.ham_probability;

    els.empty.hidden = true;
    els.result.hidden = false;

    els.badge.hidden = false;
    els.badge.textContent = isSpam ? "Spam" : "Ham";
    els.badge.className = `badge ${isSpam ? "spam" : "ham"}`;

    els.verdictRow.classList.toggle("is-ham", !isSpam);
    els.verdictIcon.textContent = isSpam ? "🚫" : "✅";
    els.verdictLabel.textContent = isSpam ? "Spam" : "Ham (legitimate)";
    els.verdictSub.textContent = `Confidence ${pct(confidence)}`;

    els.spamPct.textContent = pct(data.spam_probability);
    els.hamPct.textContent = pct(data.ham_probability);

    // Reset widths first so the transition replays on each prediction.
    els.spamBar.style.width = "0%";
    els.hamBar.style.width = "0%";
    requestAnimationFrame(() => {
      els.spamBar.style.width = pct(data.spam_probability);
      els.hamBar.style.width = pct(data.ham_probability);
    });

    renderTokens(els.spamTokens, data.spam_tokens, "spam", "No strong spam words found");
    renderTokens(els.hamTokens, data.ham_tokens, "ham", "No strong ham words found");

    els.stats.textContent = `${data.words.toLocaleString()} words · ${data.characters.toLocaleString()} characters analyzed`;
    els.time.textContent = `Model: ${data.model ? data.model.model_name : "—"}`;
  }

  function renderTokens(container, tokens, kind, emptyText) {
    container.innerHTML = "";
    if (!tokens || tokens.length === 0) {
      const span = document.createElement("span");
      span.className = "token none";
      span.textContent = emptyText;
      container.appendChild(span);
      return;
    }
    tokens.forEach(({ token, weight }) => {
      const span = document.createElement("span");
      span.className = `token ${kind}`;
      span.textContent = token;
      span.title = `weight ${weight > 0 ? "+" : ""}${weight}`;
      container.appendChild(span);
    });
  }

  /* ---------- submit ---------- */
  async function analyze(event) {
    if (event) event.preventDefault();
    hideError();

    const subject = els.subject.value.trim();
    const body = els.body.value.trim();
    if (!subject && !body) {
      showError("Please paste an email, or load one of the examples.");
      els.body.focus();
      return;
    }

    setLoading(true);
    const started = performance.now();
    try {
      const data = await fetchJson(`${API}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject, body }),
      });
      renderResult(data);
      const elapsed = performance.now() - started;
      els.time.textContent = `Model: ${data.model ? data.model.model_name : "—"} · ${ms(elapsed)} round-trip`;
    } catch (error) {
      showError(error.message || "Something went wrong. Is the API running?");
    } finally {
      setLoading(false);
    }
  }

  /* ---------- events ---------- */
  els.form.addEventListener("submit", analyze);
  els.body.addEventListener("input", updateCharCount);

  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", () => setExample(button.dataset.example));
  });

  els.clearBtn.addEventListener("click", clearForm);

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      analyze();
    }
  });

  updateCharCount();
  init();
})();
