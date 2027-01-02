// WHAT: Page 4 (Assets): upload the background and the character pose pictures, delete poses,
//       and see the same checks as `python -m engine.check_assets`.
// WHY:  The video uses your own pictures. The folder rules (names, transparency, size) are easy
//       to get wrong by hand, so this page does the copying and tells you what is off.
// HOW:  GET /api/assets returns what exists; we draw it. Uploads go as FormData. The server turns
//       every upload into a PNG and lowercases the pose name. "?v=" + the file time is added to
//       picture addresses so the browser shows a replaced picture straight away.
//       Assets belong to the whole site (not one run), so this page ignores the run picker.

function pickedName(input, label, fallback) {
  input.onchange = () => { label.textContent = input.files[0] ? input.files[0].name : fallback; };
}
pickedName($("bg-file"), $("bg-file-name"), "Choose a background picture");
pickedName($("pose-file"), $("pose-file-name"), "Choose a pose picture");

$("pose-file").addEventListener("change", () => {  // suggest the pose name from the file name
  const file = $("pose-file").files[0];
  if (file && !$("pose-name").value) $("pose-name").value = file.name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9_-]+/g, "-").slice(0, 30);
});

async function loadAssets() {
  try {
    const data = await api("/api/assets");
    showError($("assets-error"), null);
    drawBackground(data.background);
    drawPoses(data.poses);
    $("asset-checks").replaceChildren(...data.checks.map((line) => {
      const kind = line.startsWith("OK") ? "ok" : line.startsWith("WARN") ? "warn" : "tip";
      return el("li", kind, line.replace(/^(OK|WARN|TIP)\s+/, ""));
    }));
  } catch (error) { showError($("assets-error"), error.message); }
}

function drawBackground(bg) {
  if (!bg) return $("bg-preview").replaceChildren(el("span", "hint", "No background yet: a drawn placeholder is used."));
  const img = el("img");
  img.src = `/api/assets/background.png?v=${bg.version}`;
  img.alt = "background";
  $("bg-preview").replaceChildren(img, el("span", "hint", `${bg.width}x${bg.height}`));
}

function drawPoses(poses) {
  if (!poses.length) return $("poses").replaceChildren(el("p", "hint", "No poses yet: drawn placeholder poses are used."));
  $("poses").replaceChildren(...poses.map((pose) => {
    const tile = el("div", "pose");
    const img = el("img");
    img.src = `/api/assets/poses/${pose.name}.png?v=${pose.version}`;
    img.alt = pose.name;
    tile.append(img, el("b", "", pose.name), el("span", "hint", `${pose.width}x${pose.height}`));
    const remove = el("button", "small danger", "Delete");
    remove.type = "button";
    remove.onclick = async () => {
      if (!confirm(`Delete the pose "${pose.name}"?`)) return;
      try { await api(`/api/assets/poses/${pose.name}`, { method: "DELETE" }); loadAssets(); } catch (error) { showError($("assets-error"), error.message); }
    };
    tile.append(remove);
    return tile;
  }));
}

async function upload(path, form, button, input, label, fallback) {
  button.disabled = true;
  try {
    await api(path, { method: "POST", body: form });
    input.value = "";
    label.textContent = fallback;
    await loadAssets();
  } catch (error) { showError($("assets-error"), error.message); }
  finally { button.disabled = false; }
}

$("bg-form").onsubmit = (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("file", $("bg-file").files[0]);
  upload("/api/assets/background", form, event.submitter, $("bg-file"), $("bg-file-name"), "Choose a background picture");
};

$("pose-form").onsubmit = (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("file", $("pose-file").files[0]);
  form.append("name", $("pose-name").value);
  upload("/api/assets/poses", form, event.submitter, $("pose-file"), $("pose-file-name"), "Choose a pose picture").then(() => { $("pose-name").value = ""; });
};

pages.assets = { refresh() { stopWatching(); loadAssets(); } };
