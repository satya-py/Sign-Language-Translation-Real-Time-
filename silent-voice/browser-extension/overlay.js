(() => {
  const id = "silent-voice-local-overlay";
  const active = document.getElementById(id);
  if (active) { active.remove(); return; }
  const host = document.createElement("div");
  host.id = id;
  host.style.cssText = "position:fixed;bottom:15%;left:50%;transform:translateX(-50%);z-index:2147483647;pointer-events:none;max-width:80vw";
  const box = document.createElement("div");
  box.style.cssText = "font:600 19px/1.4 system-ui;color:white;background:#18201ff2;padding:10px 18px;border-radius:10px;text-align:center;overflow-wrap:anywhere";
  host.attachShadow({mode: "closed"}).append(box);
  document.documentElement.append(host);
  async function update() {
    if (!host.isConnected) return;
    try {
      const result = await chrome.runtime.sendMessage("caption");
      box.textContent = result?.offline ? "Enable browser sharing in Camera Captions" :
        result?.text || "Waiting for your next caption…";
    } catch {
      box.textContent = "Reload the tab to reconnect Silent Voice";
      return;
    }
    if (host.isConnected) setTimeout(update, 350);
  }
  update();
})();
