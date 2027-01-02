// WHAT: Things every page needs: small helpers, the "which run am I working on" memory, the tab
//       switching, the progress poller and the step list drawing.
// WHY:  The four pages (upload, review, video, assets) share one idea: a RUN is one clip going
//       through the engine. Keeping that shared code in one place stops each page from
//       repeating it. The other .js files only contain what is special to their page.
// HOW:  $ finds an element by id, el() makes one, api() calls the server and turns errors into
//       readable messages. currentRun remembers the chosen run (also in localStorage, so a
//       refresh keeps it). watchRun() asks the server every second how a run is going until it
//       stops running. pages[name].refresh is each page's "redraw yourself" function.
//       Text always goes in with textContent (never innerHTML) so nothing in a transcript or a
//       ChatGPT answer can ever run as code.

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return data;
}

function postJson(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

async function fetchText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.text();
}

function copyText(text, button) {
  const done = () => { const old = button.textContent; button.textContent = "Copied!"; setTimeout(() => (button.textContent = old), 1500); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done));
  else fallbackCopy(text, done);
}

function fallbackCopy(text, done) {  // old way: put the text in a hidden box, select it, copy
  const box = el("textarea");
  box.value = text;
  document.body.append(box);
  box.select();
  try { document.execCommand("copy"); done(); } catch (error) { alert("Could not copy. Select the text and copy it yourself."); }
  box.remove();
}

// ---- the chosen run ------------------------------------------------------------------------

const pages = {};  // filled by each page file: pages.review = { refresh() }
let currentRun = null;
let currentPage = "upload";

function rememberRun(id) {
  try { id ? localStorage.setItem("deenframe-run", id) : localStorage.removeItem("deenframe-run"); } catch (error) { /* storage can be blocked: fine */ }
}

function setCurrentRun(id) {
  currentRun = id || null;
  rememberRun(currentRun);
  if ($("run-picker").value !== (currentRun || "")) $("run-picker").value = currentRun || "";
  pages[currentPage].refresh();
}

async function refreshRunPicker() {
  const runs = await api("/api/runs");
  const picker = $("run-picker");
  picker.replaceChildren(new Option(runs.length ? "Choose a run..." : "No runs yet", ""), ...runs.map((r) => new Option(`${r.id}  (${r.status})`, r.id)));
  if (currentRun && !runs.some((r) => r.id === currentRun)) { currentRun = null; rememberRun(null); }
  picker.value = currentRun || "";
  return runs;
}

$("run-picker").onchange = () => setCurrentRun($("run-picker").value);

// ---- tabs ----------------------------------------------------------------------------------

function showPage(name) {
  if (!pages[name]) name = "upload";
  currentPage = name;
  for (const page of document.querySelectorAll(".page")) page.hidden = page.id !== `page-${name}`;
  for (const tab of document.querySelectorAll(".tab")) tab.classList.toggle("active", tab.dataset.tab === name);
  $("runbar").hidden = name === "assets";  // pictures belong to the whole site, not to one run
  pages[name].refresh();
}

window.onhashchange = () => showPage(location.hash.slice(1));

// ---- progress polling ----------------------------------------------------------------------

let pollTimer = null;

// Calls handler(run) now and then every second while the run is busy. handler(null, error) on failure.
function watchRun(id, handler) {
  clearInterval(pollTimer);
  const tick = async () => {
    try {
      const run = await api(`/api/runs/${id}`);
      if (id !== currentRun) return clearInterval(pollTimer);  // the user moved to another run
      handler(run);
      if (run.status !== "running") clearInterval(pollTimer);
    } catch (error) {
      clearInterval(pollTimer);
      handler(null, error);
    }
  };
  tick();
  pollTimer = setInterval(tick, 1000);
}

function stopWatching() { clearInterval(pollTimer); }

// ---- the step list -------------------------------------------------------------------------

const STEP_INFO = {
  ingest: ["Read the video", "Checks the file and pulls out the sound"],
  transcribe: ["Write down what is said", "Speech to text (Whisper). The slowest step on a first run"],
  analyse: ["Understand the claim", "The AI model works out who argues what and what to answer"],
  research: ["Look up Quran and hadith", "The AI asks the database for verses (the text always comes from the database)"],
  playbooks: ["Pick a style guide", "Finds example structures that fit this question (no AI call)"],
  script: ["Prepare or check the script", "Writes the prompt for ChatGPT, or checks ChatGPT's answer"],
  voice: ["Make the voice", "Turns each line into speech and measures how long it really is"],
  render: ["Build the video", "FFmpeg puts the pictures, the clip and the voice together"],
};

// Draw the steps `names` for a run into the <ol>. Returns false (and hides it) when this run's
// current job is of a different kind, so a video job never shows up as blank rows on the Review page.
function drawSteps(list, run, names, kinds) {
  const relevant = run && (run.kind === null ? run.steps.length > 0 : kinds.includes(run.kind));
  list.hidden = !relevant;
  if (!relevant) return false;
  const byName = Object.fromEntries(run.steps.map((s) => [s.step, s]));
  list.replaceChildren(...names.map((name) => stepRow(name, byName[name])));
  return true;
}

function stepRow(name, step) {
  const [title, about] = STEP_INFO[name] || [name, ""];
  const status = step ? step.status : "waiting";
  const row = el("li", `step ${status}`);
  row.append(el("span", "name", title));
  const time = el("span", "time");
  if (status === "running") { time.textContent = `${step.elapsed}s`; time.classList.add("dots"); }
  else if (step) time.textContent = status === "waiting" ? "your turn" : `${step.seconds}s`;
  else time.textContent = "waiting";
  row.append(time);
  const detail = [about];
  if (step && step.model && step.status !== "running") detail.push(`model: ${step.model}`);
  if (step && step.tokens_in + step.tokens_out > 0) detail.push(`${step.tokens_in + step.tokens_out} tokens`);
  if (step && step.retries) detail.push(`retried ${step.retries}x`);
  if (step && step.note) detail.push(step.note);
  row.append(el("span", "detail", detail.filter(Boolean).join("  |  ")));
  return row;
}

function showError(box, message) {
  box.hidden = !message;
  box.textContent = message || "";
}

// ---- the analysis summary (used on pages 1 and 2) -----------------------------------------

function drawSummary(container, summary) {
  const list = el("dl");
  const add = (label, value) => {
    if (!value || (Array.isArray(value) && !value.length)) return;
    list.append(el("dt", "", label));
    const dd = el("dd");
    if (typeof value === "string") dd.textContent = value;
    else value.forEach((v) => dd.append(typeof v === "string" ? el("span", "pill", v.replaceAll("_", " ")) : el("div", "", `${v.label}: ${v.position}`)));
    list.append(dd);
  };
  add("Topic", summary.main_topic);
  add("What the clip says", summary.neutral_summary);
  add("The claim to answer", summary.main_claim);
  add("Who argues what", summary.speakers);
  add("Weakest point in their argument", summary.weakest_point);
  add("Reply styles that fit", summary.suggested_output_types);
  container.replaceChildren(list);
}
