// WHAT: Starts the site: loads the choices from the server, remembers which run you were on, and
//       shows the page named in the address (#upload, #review, #video or #assets).
// WHY:  It must run after all the page files have registered themselves in `pages`, so it is
//       loaded last in index.html.
// HOW:  First the options (models, voices), then the run you last worked on (kept in the
//       browser's localStorage), then showPage().

(async function start() {
  try { await loadOptions(); } catch (error) { $("warning").hidden = false; $("warning").textContent = `Cannot reach the server: ${error.message}`; }
  try { currentRun = localStorage.getItem("deenframe-run") || null; } catch (error) { currentRun = null; }
  try { await refreshRunPicker(); } catch (error) { /* shown by the page itself */ }
  showPage(location.hash.slice(1) || "upload");
})();
