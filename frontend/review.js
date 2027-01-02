// WHAT: Page 2 (Review): pick the reply style, let the engine research and write the prompt for
//       ChatGPT, copy the prompt, paste ChatGPT's answer back, and read the resulting script.
// WHY:  The script is written by ChatGPT (free, good at it) but the engine must check it: every
//       verse must be real, the timing must fit. So this page is the hand-off: prompt out,
//       answer in, engine checks, and if the answer has problems you get a "fix message" to send.
// HOW:  Three jobs run from here: "review" (research + prompt), "reply" (check the pasted
//       answer). renderReview(run) is called on every poll and shows or hides each card
//       depending on which files exist for the run (chatgpt_prompt.txt, script.json...).
//       The big texts (prompt, fix message, script) are downloaded once, not every second:
//       `loaded` remembers what we already fetched for this run.

const EXPECTED_REVIEW = ["research", "playbooks", "script"];
const EXPECTED_REPLY = ["playbooks", "script"];
let loaded = {};  // {run, prompt, fix, script}: which run each piece of text was fetched for
let reviewRun = null;

function fillReviewOptions() {
  if (!options || $("review-type").options.length) return;
  $("review-type").replaceChildren(...options.output_types.map((t) => new Option(t.replaceAll("_", " "), t)));
  $("review-llm").replaceChildren(...options.llm.map((v) => new Option(v, v)));
  $("review-llm").onchange = () => showKeyWarning($("review-warning"), $("review-llm").value);
}

function hideReviewCards() {
  for (const id of ["review-style-card", "review-chatgpt-card", "review-script-card"]) $(id).hidden = true;
}

function renderReview(run) {
  reviewRun = run;
  fillReviewOptions();
  $("review-none").hidden = true;
  const busy = run.status === "running";
  const hasAnalysis = run.files["analysis.json"];
  $("review-style-card").hidden = !hasAnalysis;
  if (!hasAnalysis) {
    $("review-none").hidden = false;
    $("review-none").querySelector("h2").textContent = busy ? "Still reading the clip..." : "This clip is not analysed yet";
    $("review-none").querySelector("p").textContent = busy ? "Wait for page 1 to finish." : "Go to page 1 and start it (or choose another run at the top).";
    return;
  }
  if (run.summary) drawSummary($("review-summary"), run.summary);
  if (loaded.run !== run.id) {  // first time we see this run: put its remembered choices in the form
    const web = run.web || {};
    const suggested = run.summary && run.summary.suggested_output_types && run.summary.suggested_output_types[0];
    $("review-type").value = web.output_type || suggested || $("review-type").value;
    if (web.llm) $("review-llm").value = web.llm;
    if (web.seconds) $("review-seconds").value = web.seconds;
    showKeyWarning($("review-warning"), $("review-llm").value);
  }

  const reviewDrawn = drawSteps($("review-steps"), run, EXPECTED_REVIEW, ["review"]);
  showError($("review-error"), run.kind === "review" ? run.error : null);
  $("review-start").disabled = busy;
  $("review-start").textContent = run.files["chatgpt_prompt.txt"] ? "Research again (deletes the old script)" : "Research and build the prompt";

  const hasPrompt = run.files["chatgpt_prompt.txt"] && !(busy && run.kind === "review");
  $("review-chatgpt-card").hidden = !hasPrompt;
  if (hasPrompt) {
    if (loaded.prompt !== run.id) { loaded.prompt = run.id; fetchText(`/api/runs/${run.id}/file/chatgpt_prompt.txt`).then((t) => ($("prompt-text").value = t)); }
    const replyDrawn = drawSteps($("reply-steps"), run, EXPECTED_REPLY, ["reply"]);
    $("check-reply").disabled = busy;
    const problem = run.kind === "reply" && run.error;
    $("reply-problems").hidden = !problem;
    $("reply-problems").textContent = problem ? `ChatGPT's answer was rejected:\n${run.error}` : "";
    const hasFix = run.files["chatgpt_fix.txt"] && !busy;
    $("reply-fix").hidden = !hasFix;
    if (hasFix && loaded.fix !== run.finished + run.id) {
      loaded.fix = run.finished + run.id;
      fetchText(`/api/runs/${run.id}/file/chatgpt_fix.txt`).then((t) => ($("fix-text").value = t));
    }
  }

  const hasScript = run.files["script.json"] && !busy;
  $("review-script-card").hidden = !hasScript;
  if (hasScript && loaded.script !== `${run.id}:${run.files["video.mp4"]}:${run.finished}`) {
    loaded.script = `${run.id}:${run.files["video.mp4"]}:${run.finished}`;
    api(`/api/runs/${run.id}/script`).then(drawScript).catch((e) => alert(e.message));
  }
  loaded.run = run.id;
}

// ---- actions -------------------------------------------------------------------------------

$("review-form").onsubmit = async (event) => {
  event.preventDefault();
  if (reviewRun && reviewRun.files["script.json"] && !confirm("This deletes the script and video you already made for this clip. Continue?")) return;
  try {
    await postJson(`/api/runs/${currentRun}/review`, {
      output_type: $("review-type").value, llm: $("review-llm").value, seconds: Number($("review-seconds").value),
    });
    loaded = { run: loaded.run };  // everything downloaded before is out of date now
    $("review-chatgpt-card").hidden = true;
    $("review-script-card").hidden = true;
    watchRun(currentRun, renderOrError);
  } catch (error) { showError($("review-error"), error.message); }
};

$("check-reply").onclick = async () => {
  const text = $("reply-text").value.trim();
  if (!text) return showError($("reply-problems"), "Paste ChatGPT's answer into the box first.");
  try {
    await postJson(`/api/runs/${currentRun}/reply`, { text });
    loaded.fix = null;
    loaded.script = null;
    $("reply-fix").hidden = true;
    $("review-script-card").hidden = true;
    watchRun(currentRun, renderOrError);
  } catch (error) { showError($("reply-problems"), error.message); }
};

$("copy-prompt").onclick = () => copyText($("prompt-text").value, $("copy-prompt"));
$("copy-fix").onclick = () => copyText($("fix-text").value, $("copy-fix"));
$("to-video").onclick = () => { location.hash = "#video"; };

function renderOrError(run, error) {
  if (run) renderReview(run); else showError($("review-error"), error.message);
}

// ---- the script ----------------------------------------------------------------------------

function drawScript(script) {
  const total = Math.round(script.total_seconds);
  $("script-meta").textContent = `About ${total} seconds (target ${script.target_seconds}). Verdict: ${script.verdict.replace(/\.$/, "")}. Status: ${script.status.replaceAll("_", " ")}. ` +
    "The greeting, the clip moments and the sign-off are added when the video is made.";
  const notes = [...(script.warnings || []), ...(script.needs_review || []).map((s) => `Check before publishing: ${s}`)];
  $("script-warnings").replaceChildren(...notes.map((n) => el("p", "warn", n)));
  $("script-scenes").replaceChildren(...script.scenes.map((scene, i) => {
    const item = el("li", `scene ${scene.kind}`);
    const head = el("div", "scene-head");
    head.append(el("span", "chip", scene.kind === "verse" ? "verse" : "talk"));
    if (scene.reference) head.append(el("span", "pill", scene.reference));
    if (scene.pose) head.append(el("span", "pill pose", `pose: ${scene.pose}`));
    head.append(el("span", "time", `${Math.round(scene.seconds)}s`));
    item.append(head);
    item.append(el("p", "", scene.text));
    if (scene.arabic) item.append(el("p", "arabic", scene.arabic));
    for (const v of scene.verify || []) item.append(el("p", "verify", `Verify: ${v}`));
    return item;
  }));
}

pages.review = {
  refresh() {
    stopWatching();
    hideReviewCards();
    $("review-none").hidden = Boolean(currentRun);
    if (!currentRun) {
      $("review-none").querySelector("h2").textContent = "Pick a clip first";
      $("review-none").querySelector("p").textContent = "Upload a clip on page 1 (or choose an earlier run at the top), then come back here.";
      return;
    }
    loaded = {};
    watchRun(currentRun, renderOrError);
  },
};
