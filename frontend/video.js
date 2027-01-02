// WHAT: Page 3 (Video): make the voice and the video from the script, then watch, download and
//       copy the description.
// WHY:  This is the end of the pipeline. Rendering takes a minute or more, so it runs as a job
//       like the others and the page shows its two steps (voice, render) while you wait.
// HOW:  The form sends the voice choice and the captions switch to /api/runs/<id>/video. When
//       the run has video.mp4 the result card appears: <video> plays it straight from the
//       server (the server supports "range" requests, so you can skip around), the download link
//       is the same URL. "?v=" + the file's time makes the browser fetch a new version after a
//       re-render instead of showing the old one from its cache.

const EXPECTED_VIDEO = ["voice", "render"];
let videoLoaded = {};

function renderVideo(run, error) {
  if (!run) return showError($("video-error"), error.message);
  const busy = run.status === "running";
  const hasScript = run.files["script.json"];
  $("video-none").hidden = hasScript || (busy && run.kind === "video");
  $("video-make-card").hidden = !hasScript;
  if (!hasScript) return ($("video-result-card").hidden = true);

  if (!$("video-tts").options.length && options) {
    $("video-tts").replaceChildren(...options.tts.map((t) => new Option(t === "edge" ? "edge (real voice, needs internet)" : "mock (silent, for testing)", t)));
    $("video-voice-hint").textContent = `The real voice is "${options.tts_voice}". Change it in backend/.env (TTS_VOICE) and restart the server.`;
  }
  drawSteps($("video-steps"), run, EXPECTED_VIDEO, ["video"]);
  showError($("video-error"), run.kind === "video" ? run.error : null);
  $("video-start").disabled = busy;
  $("video-start").textContent = run.files["video.mp4"] ? "Make the video again" : "Make the video";

  const hasVideo = run.files["video.mp4"] && !busy;
  $("video-result-card").hidden = !hasVideo;
  if (hasVideo && videoLoaded.key !== `${run.id}:${run.video_version}`) {
    videoLoaded.key = `${run.id}:${run.video_version}`;
    const url = `/api/runs/${run.id}/file/video.mp4?v=${run.video_version}`;
    $("video-player").src = url;
    $("video-download").href = url;
    $("video-download").download = `${run.id}.mp4`;
    for (const [name, box] of [["description.txt", $("desc-text")], ["timeline.txt", $("timeline-text")]]) {
      if (!run.files[name]) { box.value = box.textContent = ""; continue; }
      fetchText(`/api/runs/${run.id}/file/${name}`).then((t) => { box.value = t; box.textContent = t; });
    }
  }
}

async function showAssetHints() {
  try {
    const { checks } = await api("/api/assets");
    const warnings = checks.filter((line) => !line.startsWith("OK"));
    const box = $("video-assets-hint");
    box.replaceChildren(...warnings.map((line) => el("p", "warn", line.replace(/^(WARN|TIP)\s+/, ""))));
    if (warnings.length) box.append(el("p", "hint", "You can still make the video: drawn placeholders are used. Fix these on the Assets page."));
  } catch (error) { /* hints are optional */ }
}

$("video-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    await postJson(`/api/runs/${currentRun}/video`, { tts: $("video-tts").value, captions: $("video-captions").checked });
    videoLoaded = {};
    $("video-result-card").hidden = true;
    $("video-player").removeAttribute("src");
    watchRun(currentRun, renderVideo);
  } catch (error) { showError($("video-error"), error.message); }
};

$("copy-desc").onclick = () => copyText($("desc-text").value, $("copy-desc"));

pages.video = {
  refresh() {
    stopWatching();
    videoLoaded = {};
    $("video-make-card").hidden = $("video-result-card").hidden = true;
    $("video-none").hidden = Boolean(currentRun);
    $("video-none").querySelector("h2").textContent = "No script yet";
    $("video-player").pause();
    if (!currentRun) return;
    showAssetHints();
    watchRun(currentRun, renderVideo);
  },
};
