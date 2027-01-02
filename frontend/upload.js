// WHAT: Page 1 (Upload): choose a clip, start the first job, watch it, see what the clip says,
//       and pick an earlier run from the history.
// WHY:  This is the entry to the whole site: every later page works on "the run" created here.
// HOW:  loadOptions() fills the two drop-downs from /api/options. The form sends the file with
//       FormData (a browser way to send files). After the server answers with the run id we make
//       it the current run and common.js watchRun() polls it every second; showRun() draws it.
//       pages.upload.refresh() is what common.js calls when this page is shown.

let options = null;

async function loadOptions() {
  options = await api("/api/options");
  for (const [id, values] of [["asr", options.asr], ["llm", options.llm]]) {
    $(id).replaceChildren(...values.map((value) => new Option(value, value)));
  }
  $("llm").onchange = () => showKeyWarning($("warning"), $("llm").value);
  showKeyWarning($("warning"), $("llm").value);
}

// Warn when an online model is chosen but its key is missing from backend/.env.
function showKeyWarning(box, llm) {
  const missing = options && (llm === "openrouter" || llm === "groq") && !options.keys[llm];
  box.hidden = !missing;
  box.textContent = missing ? `No ${llm.toUpperCase()}_API_KEY found in backend/.env. Add it and restart the server, or pick "mock" to test.` : "";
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
    await refreshRunPicker();
    setCurrentRun(id);
  } catch (error) {
    alert(error.message);
  } finally {
    $("start").disabled = false;
    $("start").textContent = "Start";
  }
};

function showRun(run) {
  const drawn = drawSteps($("steps"), run, EXPECTED_FIRST, ["first"]);
  $("progress-card").hidden = !drawn;
  $("run-status").textContent = run.status;
  $("run-status").className = `chip ${run.status}`;
  $("run-meta").textContent = `Run: ${run.id}` + (run.elapsed != null ? `  |  ${run.elapsed}s` : "");
  showError($("error"), run.kind === "first" || run.kind === null ? run.error : null);
  $("result-card").hidden = !run.summary;
  if (run.summary) drawSummary($("result"), run.summary);
  if (run.status !== "running") loadHistory();
}

const EXPECTED_FIRST = ["ingest", "transcribe", "analyse"];

async function loadHistory() {
  const runs = await refreshRunPicker();
  $("history-empty").hidden = runs.length > 0;
  $("history").replaceChildren(...runs.map((run) => {
    const item = el("li");
    item.append(el("span", "", run.id));
    const tags = [run.status];
    if (run.has_script) tags.push("script");
    if (run.has_video) tags.push("video");
    item.append(el("span", "tags", tags.join(" | ")));
    item.onclick = () => setCurrentRun(run.id);
    return item;
  }));
}

$("to-review").onclick = () => { location.hash = "#review"; };

pages.upload = {
  refresh() {
    $("progress-card").hidden = true;
    $("result-card").hidden = true;
    stopWatching();
    loadHistory().catch(() => {});
    if (currentRun) watchRun(currentRun, (run, error) => (run ? showRun(run) : showError($("error"), error.message)));
  },
};
