// WHAT: The behaviour of the page: send the chosen video to the server, then ask the server
//       every second how the run is going and draw the steps, the result and the history.
// WHY:  The server does the heavy work (transcribing, thinking) in the background and the
//       browser cannot see it. So the page "polls": it asks "how is it going?" once a second.
//       This is the simplest way to show live progress and it needs no special technology.
// HOW:  fetch() calls our API (/api/...). FormData carries the file. Each function does one
//       job: loadOptions, startRun, poll, showRun (draws one run), loadHistory.
//       The page is built from plain DOM calls; text goes in with textContent (never innerHTML)
//       so nothing a transcript contains can be run as code.

const $ = (id) => document.getElementById(id);

// friendly names for the engine's step names
const STEP_INFO = {
  ingest: ["Read the video", "Checks the file and pulls out the sound"],
  transcribe: ["Write down what is said", "Speech to text (Whisper). The slowest step on a first run"],
  analyse: ["Understand the claim", "The AI model works out who argues what and what to answer"],
};

let expectedSteps = ["ingest", "transcribe", "analyse"];
let pollTimer = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

// ---- the form ----------------------------------------------------------------------------

async function loadOptions() {
  const options = await api("/api/options");
  expectedSteps = options.expected_steps;
  for (const [id, values] of [["asr", options.asr], ["llm", options.llm]]) {
    for (const value of values) $(id).append(new Option(value, value));
  }
  $("llm").onchange = $("asr").onchange = () => showKeyWarning(options);
  showKeyWarning(options);
}

function showKeyWarning(options) {
  const llm = $("llm").value;
  const missing = (llm === "openrouter" || llm === "groq") && !options.keys[llm];
  $("warning").hidden = !missing;
  $("warning").textContent = missing ? `No ${llm.toUpperCase()}_API_KEY found in backend/.env. Add it and restart the server, or pick "mock" to test.` : "";
}

$("file").onchange = () => {
  const file = $("file").files[0];
  $("file-name").textContent = file ? `${file.name}  (${(file.size / 1048576).toFixed(1)} MB)` : "Choose a video file";
  $("file-label").classList.toggle("has-file", Boolean(file));
};

$("upload-form").onsubmit = async (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("file", $("file").files[0]);
  form.append("asr", $("asr").value);
  form.append("llm", $("llm").value);
  $("start").disabled = true;
  $("start").textContent = "Uploading...";
  try {
    const { id } = await api("/api/runs", { method: "POST", body: form });
    watchRun(id);
  } catch (error) {
    alert(error.message);
  } finally {
    $("start").disabled = false;
    $("start").textContent = "Start";
  }
};

// ---- progress ----------------------------------------------------------------------------

function watchRun(id) {
  clearInterval(pollTimer);
  const tick = async () => {
    try {
      const run = await api(`/api/runs/${id}`);
      showRun(run);
      if (run.status !== "running") {
        clearInterval(pollTimer);
        loadHistory();
      }
    } catch (error) {
      clearInterval(pollTimer);
      $("error").hidden = false;
      $("error").textContent = error.message;
    }
  };
  tick();
  pollTimer = setInterval(tick, 1000);
}

function showRun(run) {
  $("progress-card").hidden = false;
  $("run-status").textContent = run.status;
  $("run-status").className = `chip ${run.status}`;
  $("run-meta").textContent = `Run: ${run.id}` + (run.elapsed != null ? `  |  ${run.elapsed}s so far` : "");

  const byName = Object.fromEntries(run.steps.map((s) => [s.step, s]));
  const names = [...expectedSteps, ...run.steps.map((s) => s.step).filter((n) => !expectedSteps.includes(n))];
  $("steps").replaceChildren(...names.map((name) => stepRow(name, byName[name])));

  $("error").hidden = !run.error;
  $("error").textContent = run.error || "";
  $("result-card").hidden = !run.summary;
  if (run.summary) showSummary(run.summary);
}

function stepRow(name, step) {
  const [title, about] = STEP_INFO[name] || [name, ""];
  const status = step ? step.status : "waiting";
  const row = el("li", `step ${status}`);
  row.append(el("span", "name", title));
  const time = el("span", "time");
  if (status === "running") { time.textContent = `${step.elapsed}s`; time.classList.add("dots"); }
  else if (step) time.textContent = `${step.seconds}s`;
  else time.textContent = "waiting";
  row.append(time);
  const detail = [about];
  if (step && step.model && step.status !== "running") detail.push(`model: ${step.model}`);
  if (step && step.tokens_in + step.tokens_out > 0) detail.push(`${step.tokens_in + step.tokens_out} tokens`);
  if (step && step.retries) detail.push(`retried ${step.retries}x`);
  row.append(el("span", "detail", detail.filter(Boolean).join("  |  ")));
  return row;
}

function showSummary(summary) {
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
  $("result").replaceChildren(list);
}

// ---- earlier runs ------------------------------------------------------------------------

async function loadHistory() {
  const runs = await api("/api/runs");
  $("history-empty").hidden = runs.length > 0;
  $("history").replaceChildren(...runs.map((run) => {
    const item = el("li");
    item.append(el("span", "", run.id));
    const tags = [run.status];
    if (run.has_script) tags.push("script");
    if (run.has_video) tags.push("video");
    item.append(el("span", "tags", tags.join(" | ")));
    item.onclick = () => watchRun(run.id);
    return item;
  }));
}

loadOptions().catch((error) => { $("warning").hidden = false; $("warning").textContent = `Cannot reach the server: ${error.message}`; });
loadHistory().catch(() => {});
