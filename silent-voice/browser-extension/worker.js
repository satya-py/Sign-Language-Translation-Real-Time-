const supported = new Set(["https://meet.google.com", "https://web.whatsapp.com"]);

chrome.action.onClicked.addListener(async tab => {
  if (!tab.url || !supported.has(new URL(tab.url).origin)) return;
  await chrome.scripting.executeScript({target: {tabId: tab.id}, files: ["overlay.js"]});
});

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message !== "caption" || !supported.has(sender.origin)) return;
  fetch("http://127.0.0.1:18792/caption", {
    headers: {"X-Silent-Voice": "overlay"}, cache: "no-store",
    signal: AbortSignal.timeout(1500)
  }).then(response => {
    if (!response.ok) throw new Error("Reader unavailable");
    return response.json();
  }).then(data => reply({text: data.text})).catch(() => reply({offline: true}));
  return true;
});
