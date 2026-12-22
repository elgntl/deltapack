"""The chat page `deltapack serve` shows at /. One file, no dependencies: it talks
to the server's own OpenAI-compatible API."""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>deltapack chat</title>
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e3e3de;
  --accent: #2f5bd3; --accent-text: #ffffff; --user: #e8eefc; --code: #f0f0ec; --err: #b42318;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161614; --panel: #1f1f1c; --text: #ecece8; --muted: #a0a09a; --line: #34342f;
    --accent: #7c9cf5; --accent-text: #10131c; --user: #26304a; --code: #2a2a26; --err: #f97066;
  }
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: var(--bg); color: var(--text); display: flex; flex-direction: column;
}
header {
  display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
  padding: 10px 18px; border-bottom: 1px solid var(--line); background: var(--panel);
}
.brand { font-weight: 650; letter-spacing: -0.01em; margin-right: auto; }
.brand span { color: var(--muted); font-weight: 400; }
label { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 13px; }
select, input, textarea, button { font: inherit; color: inherit; }
select, textarea, input[type=number] {
  background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 5px 8px;
}
select { max-width: 300px; }
#compare { max-width: 220px; }
input[type=range] { width: 120px; accent-color: var(--accent); }
output { color: var(--text); font-variant-numeric: tabular-nums; min-width: 2.6em; }
button {
  border: 1px solid var(--line); background: var(--panel); border-radius: 8px;
  padding: 6px 12px; cursor: pointer;
}
button.primary { background: var(--accent); color: var(--accent-text); border-color: var(--accent); }
button:focus-visible, select:focus-visible, textarea:focus-visible, input:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 1px;
}
.off { opacity: 0.45; }
main { flex: 1; overflow-y: auto; }
#log { max-width: 980px; margin: 0 auto; padding: 18px; }
.intro { color: var(--muted); max-width: 640px; margin: 8vh auto; text-align: center; }
.intro h1 { color: var(--text); font-size: 22px; font-weight: 600; margin: 0 0 8px; }
.turn { margin: 0 0 22px; }
.user {
  margin-left: auto; max-width: 80%; width: fit-content; background: var(--user);
  padding: 8px 12px; border-radius: 12px; white-space: pre-wrap; margin-bottom: 10px;
}
.replies { display: grid; gap: 12px; align-items: start; }
.replies.two { grid-template-columns: 1fr 1fr; }
@media (max-width: 720px) { .replies.two { grid-template-columns: 1fr; } }
.reply { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; }
.who { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
.who b { color: var(--text); font-weight: 600; }
.text { white-space: pre-wrap; overflow-wrap: anywhere; }
.text pre { background: var(--code); padding: 10px; border-radius: 8px; overflow-x: auto; white-space: pre; margin: 8px 0; }
.text code { background: var(--code); padding: 1px 4px; border-radius: 4px; font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
.text pre code { padding: 0; background: none; }
.meta { font-size: 12px; color: var(--muted); margin-top: 6px; }
.error { color: var(--err); }
.cursor::after { content: "▍"; color: var(--muted); animation: blink 1s steps(2) infinite; }
@keyframes blink { 50% { opacity: 0; } }
footer { border-top: 1px solid var(--line); background: var(--panel); padding: 10px 18px 14px; }
.inner { max-width: 980px; margin: 0 auto; }
form { display: flex; gap: 8px; align-items: flex-end; }
#msg { flex: 1; resize: none; min-height: 40px; max-height: 200px; padding: 9px 11px; }
.bar { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 8px; }
.bar details { flex: 1; }
#newChat { font-size: 13px; padding: 3px 10px; }
details { font-size: 13px; color: var(--muted); }
details .grid { display: grid; grid-template-columns: 1fr auto auto; gap: 10px; margin-top: 8px; align-items: start; }
details textarea { width: 100%; min-height: 54px; }
details input[type=number] { width: 84px; }
.hint { font-size: 12px; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div class="brand">deltapack <span>chat</span></div>
  <label>Model <select id="model" aria-label="Model"></select></label>
  <label id="strengthBox">Strength
    <input id="strength" type="range" min="0" max="1.5" step="0.05" value="1" aria-label="Strength">
    <output id="strengthOut">1.00</output></label>
  <label>Compare with <select id="compare" aria-label="Compare with"><option value="">nothing</option></select></label>
</header>
<main id="scroller"><div id="log" aria-live="polite"></div></main>
<footer><div class="inner">
  <div class="bar"><details><summary>Settings</summary>
    <div class="grid">
      <label style="display:block">System prompt<br><textarea id="system" placeholder="Optional"></textarea></label>
      <label style="display:block">Temperature<br><input id="temperature" type="number" min="0" max="2" step="0.1" value="0.7"></label>
      <label style="display:block">Max tokens<br><input id="maxTokens" type="number" min="1" max="8192" step="1" value="512"></label>
    </div>
  </details><button id="newChat" type="button">New chat</button></div>
  <form id="form">
    <textarea id="msg" rows="1" placeholder="Message (Enter to send, Shift+Enter for a new line)" aria-label="Message"></textarea>
    <button id="send" class="primary" type="submit">Send</button>
  </form>
  <div class="hint" id="hint"></div>
</div></footer>
<script>
const $ = (id) => document.getElementById(id);
let models = [], turns = [], busy = null;

function esc(s) {
  return s.replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function render(text) {          // code fences, inline code and **bold**; the rest as typed
  return text.split("```").map((part, i) => {
    if (i % 2) return "<pre><code>" + esc(part.replace(/^[\w+-]*\n/, "")) + "</code></pre>";
    return esc(part).replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>");
  }).join("");
}
function key() { return localStorage.getItem("deltapack-key") || ""; }
async function api(path, body, signal) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const headers = {"Content-Type": "application/json"};
    if (key()) headers["Authorization"] = "Bearer " + key();
    const r = await fetch(path, body ? {method: "POST", headers, body: JSON.stringify(body), signal}
                                     : {headers, signal});
    if (r.status !== 401 || attempt) return r;
    const k = prompt("This server needs an API key:");
    if (!k) return r;
    localStorage.setItem("deltapack-key", k);
  }
}
function info(name) { return models.find((m) => m.id === name) || {}; }
function isDelta(name) { return !!(info(name).deltapack || {}).delta; }

async function loadModels() {
  const r = await api("/v1/models");
  if (!r || !r.ok) { $("log").innerHTML = '<p class="intro error">Could not list the models (' + (r ? r.status : "no answer") + ").</p>"; return; }
  models = (await r.json()).data;
  for (const sel of [$("model"), $("compare")]) {
    for (const m of models) {
      const o = document.createElement("option");
      o.value = m.id; o.textContent = m.id + (isDelta(m.id) || m.id === "base" ? "" : " (base)");
      sel.appendChild(o);
    }
  }
  const first = models.find((m) => isDelta(m.id)) || models[0];
  if (first) $("model").value = first.id;
  const cap = models.length && (models[0].deltapack || {}).max_tokens;
  if (cap) { $("maxTokens").max = cap; $("maxTokens").value = Math.min(512, cap); $("hint").textContent = "This server caps replies at " + cap + " tokens."; }
  syncStrength(); intro();
}
function syncStrength() {
  const on = isDelta($("model").value);
  $("strength").disabled = !on;
  $("strengthBox").classList.toggle("off", !on);
  $("strengthOut").textContent = Number($("strength").value).toFixed(2);
}
function intro() {
  if (turns.length) return;
  const d = models.filter((m) => isDelta(m.id)).length;
  $("log").innerHTML = '<div class="intro"><h1>Chat with ' + models.length + " model" + (models.length === 1 ? "" : "s") +
    "</h1>One copy of the base model is in memory" + (d ? ", and each of the " + d + " fine-tune" + (d === 1 ? " is a delta" : "s is a delta") +
    " that swaps in only what it changes. <b>Strength</b> scales a delta: 0 is the base model, 1 the fine-tune as made." : ".") +
    " <b>Compare with</b> shows two models' answers side by side.</div>";
}
function label(m, s) { return isDelta(m) && s !== 1 ? m + " · strength " + s.toFixed(2) : m; }

function historyFor(slot) {
  const msgs = [];
  const sys = $("system").value.trim();
  if (sys) msgs.push({role: "system", content: sys});
  for (const t of turns) {
    msgs.push({role: "user", content: t.user});
    const r = t.replies.find((x) => x.key === slot.key) || t.replies[0];
    if (r && r.done && r.text) msgs.push({role: "assistant", content: r.text});
  }
  return msgs;
}

async function stream(slot, msgs, signal) {
  const body = {model: slot.model, messages: msgs, stream: true,
                temperature: Number($("temperature").value), max_tokens: Number($("maxTokens").value)};
  if (isDelta(slot.model) && slot.strength !== 1) body.strength = slot.strength;
  const t0 = performance.now();
  slot.textEl.classList.add("cursor");
  try {
    const r = await api("/v1/chat/completions", body, signal);
    if (!r.ok) {
      let m = r.status + "";
      try { m = (await r.json()).error.message; } catch (e) {}
      throw new Error(m);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        const ev = JSON.parse(data);
        if (ev.error) throw new Error(ev.error.message);
        const ch = ev.choices && ev.choices[0];
        if (ch && ch.delta && ch.delta.content) {
          slot.text += ch.delta.content;
          slot.textEl.innerHTML = render(slot.text);
          follow();
        }
        if (ev.usage) slot.tokens = ev.usage.completion_tokens;
      }
    }
    const secs = (performance.now() - t0) / 1000;
    slot.metaEl.textContent = (slot.tokens != null ? slot.tokens + " tokens · " : "") + secs.toFixed(1) + " s";
  } catch (e) {
    if (e.name === "AbortError") slot.metaEl.textContent = "stopped";
    else { slot.metaEl.textContent = "error: " + e.message; slot.metaEl.classList.add("error"); }
  } finally {
    slot.done = true;
    slot.textEl.classList.remove("cursor");
  }
}
function follow() {
  const s = $("scroller");
  if (s.scrollHeight - s.scrollTop - s.clientHeight < 160) s.scrollTop = s.scrollHeight;
}

async function send(text) {
  if (!turns.length) $("log").innerHTML = "";
  const strength = Number($("strength").value);
  const picks = [{model: $("model").value, strength: isDelta($("model").value) ? strength : 1}];
  const cmp = $("compare").value;
  if (cmp && !(cmp === picks[0].model && picks[0].strength === 1)) picks.push({model: cmp, strength: 1});
  const turn = {user: text, replies: []};
  const el = document.createElement("div");
  el.className = "turn";
  el.innerHTML = '<div class="user"></div><div class="replies' + (picks.length > 1 ? " two" : "") + '"></div>';
  el.querySelector(".user").textContent = text;
  for (const p of picks) {
    const r = document.createElement("div");
    r.className = "reply";
    r.innerHTML = '<div class="who"></div><div class="text"></div><div class="meta"></div>';
    r.querySelector(".who").innerHTML = "<b>" + esc(label(p.model, p.strength)) + "</b>";
    el.querySelector(".replies").appendChild(r);
    turn.replies.push({...p, key: p.model + "@" + p.strength, text: "", done: false,
                       textEl: r.querySelector(".text"), metaEl: r.querySelector(".meta")});
  }
  const msgsFor = turn.replies.map((s) => historyFor(s).concat([{role: "user", content: text}]));
  turns.push(turn);
  $("log").appendChild(el);
  $("scroller").scrollTop = $("scroller").scrollHeight;
  busy = new AbortController();
  $("send").textContent = "Stop";
  for (let i = 0; i < turn.replies.length; i++) {   // the server answers one at a time
    if (busy.signal.aborted) { turn.replies[i].done = true; turn.replies[i].metaEl.textContent = "stopped"; continue; }
    await stream(turn.replies[i], msgsFor[i], busy.signal);
  }
  busy = null;
  $("send").textContent = "Send";
  $("msg").focus();
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) { busy.abort(); return; }
  const text = $("msg").value.trim();
  if (!text || !models.length) return;
  $("msg").value = ""; grow();
  send(text);
});
$("msg").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); }
});
function grow() { const m = $("msg"); m.style.height = "auto"; m.style.height = Math.min(m.scrollHeight, 200) + "px"; }
$("msg").addEventListener("input", grow);
$("model").addEventListener("change", syncStrength);
$("strength").addEventListener("input", syncStrength);
$("newChat").addEventListener("click", () => { if (busy) busy.abort(); turns = []; intro(); $("msg").focus(); });
loadModels();
$("msg").focus();
</script>
</body>
</html>
"""
