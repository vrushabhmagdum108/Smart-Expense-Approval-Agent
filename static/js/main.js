/* =====================================================================
   main.js - start-up and global wiring
   ===================================================================== */
document.addEventListener("click", e => {
  const go = e.target.closest("[data-goto]");
  if (go) { e.preventDefault(); closeModal(); showPage(go.dataset.goto); }
});
$("#modal").addEventListener("click", e => { if (e.target.id === "modal") closeModal(); });
document.addEventListener("keydown", e => { if (e.key === "Escape") closeModal(); });
$$(".nav-item").forEach(b => b.onclick = () => showPage(b.dataset.page));
$("#llmStatus").onclick = openSetup;
$("#setupBtn").onclick = openSetup;

hydrateIcons();
initLearn();
initRun();
initClaims();
initLabs();
checkHealth();
window.addEventListener("hashchange", () => {
  const name = location.hash.slice(1);
  if (PAGES[name] && !$(`#page-${name}`).classList.contains("active")) showPage(name);
});
showPage((location.hash || "#overview").slice(1));
