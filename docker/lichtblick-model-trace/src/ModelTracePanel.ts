import { PanelExtensionContext } from "@foxglove/extension";

// The foundation model as a chat. Top: the live camera image with the pipeline's annotation
// (mask, box), updated in place. Middle: what was asked and what the model answered, as text
// only; calls in a row with the same answer raise a counter on one bubble instead of adding new
// ones (a detector runs every second). Bottom: prompt bar with the model list.

// One message per model call, published by vs_perception/perception_node.py (publish_trace)
type Trace = {
  id: number;
  time: number;
  detector: string;
  model: string;
  prompt: string;
  latency_s: number;
  boxes: { box: number[]; score: number; label: string }[];
  chosen: number | null;
  verifier_dropped: number;
  request: string;
  reasoning: string;
  answer: string;
  error?: string;
};
type MenuItem = { label: string; detector: string; model: string };
type Entry =
  | { kind: "user"; text: string; time: number }
  | { kind: "system"; text: string; time: number }
  | { kind: "model"; first: Trace; last: Trace; count: number; minLat: number; maxLat: number };

const TRACE_TOPIC = "/vs/detector_trace";
const IMAGE_TOPIC = "/vs/debug_image/compressed";
const MENU_TOPIC = "/vs/model_menu";
const NODE = "/perception_node";
const KEEP = 40;
const SAME_BOX_PX = 25;

const CSS = `
.mc { font: 13px/1.4 system-ui, sans-serif; height: 100%; display: flex; flex-direction: column;
      box-sizing: border-box; }
.mc-cam { flex: none; background: #000; display: flex; justify-content: center; }
.mc-cam img { max-width: 100%; max-height: 38vh; display: block; }
.mc-cam-empty { color: #aaa; padding: 30px; font-style: italic; }
.mc-chat { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px; }
.mc-user { align-self: flex-end; max-width: 80%; background: #c2410c; color: #fff;
           border-radius: 14px 14px 4px 14px; padding: 6px 12px; font-size: 15px; font-weight: 600; }
.mc-model { align-self: flex-start; max-width: 92%; background: rgba(128,128,128,.14);
            border-radius: 14px 14px 14px 4px; padding: 8px 12px; display: flex;
            flex-direction: column; gap: 6px; }
.mc-system { align-self: center; font-size: 12px; opacity: .65; }
.mc-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.mc-name { font-weight: 700; font-size: 14px; }
.mc-small { font-size: 11px; opacity: .6; }
.mc-count { background: rgba(128,128,128,.3); border-radius: 999px; padding: 0 8px; font-size: 12px;
            font-weight: 700; }
.mc-result { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.mc-pill { border-radius: 999px; padding: 2px 10px; font-weight: 700; color: #fff; white-space: nowrap; }
.mc-pill.ok { background: #15803d; } .mc-pill.none { background: #b91c1c; }
.mc-label { font-size: 11px; opacity: .6; }
.mc-chips { display: flex; flex-wrap: wrap; gap: 4px; }
.mc-chip { border: 1px solid rgba(128,128,128,.45); border-radius: 999px; padding: 0 8px; font-size: 12px; }
.mc pre { white-space: pre-wrap; word-break: break-word; margin: 0; max-height: 200px; overflow-y: auto;
          font: 12px/1.4 ui-monospace, monospace; padding: 6px 8px; border-radius: 6px;
          background: rgba(0,0,0,.2); }
.mc summary { cursor: pointer; font-size: 12px; opacity: .75; }
.mc-bar { flex: none; display: flex; gap: 6px; padding: 8px; border-top: 1px solid rgba(128,128,128,.3);
          flex-wrap: wrap; }
.mc-bar select { max-width: 100%; flex: 1 1 220px; }
.mc-bar input { flex: 3 1 200px; }
.mc-bar select, .mc-bar input, .mc-bar button { font: inherit; padding: 6px 8px; border-radius: 8px;
          border: 1px solid rgba(128,128,128,.45); background: rgba(128,128,128,.12); color: inherit; }
.mc-bar button { background: #c2410c; color: #fff; border-color: #c2410c; font-weight: 700; cursor: pointer; }
.mc-empty { opacity: .7; font-style: italic; }
`;

function esc(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

function found(t: Trace): boolean {
  return t.chosen !== null && t.boxes.length > 0;
}

function sameAnswer(a: Trace, b: Trace): boolean {
  if (a.model !== b.model || a.prompt !== b.prompt || found(a) !== found(b) || a.error !== b.error) {
    return false;
  }
  if (!found(a)) {
    return true;
  }
  const p = a.boxes[0]!.box;
  const q = b.boxes[0]!.box;
  return p.every((v, i) => Math.abs(v - q[i]!) <= SAME_BOX_PX);
}

function clock(t: number): string {
  return new Date(t * 1000).toLocaleTimeString();
}

function renderModel(e: Extract<Entry, { kind: "model" }>): string {
  const t = e.last;
  const lat = e.count > 1 && e.maxLat - e.minLat >= 0.01
    ? `${e.minLat.toFixed(2)}-${e.maxLat.toFixed(2)} s per call`
    : `${t.latency_s.toFixed(2)} s`;
  const count = e.count > 1 ? `<span class="mc-count">×${e.count}</span>` : "";
  const pill = found(t)
    ? `<span class="mc-pill ok">target found</span><span>→ the tracker follows it, IBVS servos</span>`
    : `<span class="mc-pill none">${t.error ? "error" : "no target"}</span><span>→ the robot does not move</span>`;
  let how = "";
  if (t.reasoning) {
    how = `<details open><summary>reasoning</summary><pre>${esc(t.reasoning.trim())}</pre></details>`;
  } else if (t.detector !== "vlm" && t.boxes.length > 0) {
    const chips = t.boxes.map((b) => `<span class="mc-chip">${esc(b.label || "?")} ${b.score.toFixed(2)}</span>`);
    how = `<div class="mc-label">candidates (text-image matching score)</div><div class="mc-chips">${chips.join("")}</div>`;
  }
  const answer = t.answer ? `<div class="mc-label">answer</div><pre>${esc(t.answer.trim())}</pre>` : "";
  const error = t.error ? `<div>${esc(t.error)}</div>` : "";
  const dropped = t.verifier_dropped > 0 ? `<div class="mc-small">verifier dropped ${t.verifier_dropped} box(es)</div>` : "";
  const request = t.request
    ? `<details><summary>full instruction sent to the model</summary><pre>${esc(t.request)}</pre></details>`
    : "";
  return `<div class="mc-model"><div class="mc-head"><span class="mc-name">${esc(t.model)}</span>${count}
      <span class="mc-small">${lat} · ${clock(t.time)}</span></div>
    ${how}${answer}<div class="mc-result">${pill}</div>${error}${dropped}${request}</div>`;
}

function renderEntry(e: Entry): string {
  if (e.kind === "user") {
    return `<div class="mc-user">${esc(e.text)}</div>`;
  }
  if (e.kind === "system") {
    return `<div class="mc-system">${esc(e.text)} · ${clock(e.time)}</div>`;
  }
  return renderModel(e);
}

export function initModelTracePanel(context: PanelExtensionContext): () => void {
  const style = document.createElement("style");
  style.textContent = CSS;
  const root = document.createElement("div");
  root.className = "mc";
  root.innerHTML = `
    <div class="mc-cam"><div class="mc-cam-empty">waiting for the camera (${IMAGE_TOPIC})</div></div>
    <div class="mc-chat"><div class="mc-empty">No model call yet. Type what to look for below, or
      start a run in the demo app.</div></div>
    <form class="mc-bar">
      <select title="model: parameters and time per call on our RTX 3080 Ti"></select>
      <input placeholder="what should the robot look for? e.g. blue box" />
      <button type="submit">Send</button>
    </form>`;
  context.panelElement.appendChild(style);
  context.panelElement.appendChild(root);

  const cam = root.querySelector<HTMLDivElement>(".mc-cam")!;
  const chat = root.querySelector<HTMLDivElement>(".mc-chat")!;
  const form = root.querySelector<HTMLFormElement>(".mc-bar")!;
  const select = form.querySelector<HTMLSelectElement>("select")!;
  const input = form.querySelector<HTMLInputElement>("input")!;

  const entries: Entry[] = [];
  let menu: MenuItem[] = [];
  let lastPrompt = "";
  let lastModel = "";
  let loaded = "";
  let camUrl: string | undefined;
  let camImg: HTMLImageElement | undefined;

  const push = (e: Entry) => {
    entries.push(e);
    while (entries.length > KEEP) {
      entries.shift();
    }
  };

  const draw = () => {
    const atBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 40;
    chat.innerHTML = entries.map(renderEntry).join("");
    if (atBottom) {
      chat.scrollTop = chat.scrollHeight;
    }
  };

  const addTrace = (t: Trace) => {
    if (t.prompt !== lastPrompt) {
      push({ kind: "user", text: t.prompt, time: t.time });
      lastPrompt = t.prompt;
    }
    if (lastModel && t.model !== lastModel) {
      push({ kind: "system", text: `model switched to ${t.model}`, time: t.time });
    }
    lastModel = t.model;
    const prev = entries[entries.length - 1];
    if (prev?.kind === "model" && sameAnswer(prev.last, t)) {
      prev.last = t;
      prev.count += 1;
      prev.minLat = Math.min(prev.minLat, t.latency_s);
      prev.maxLat = Math.max(prev.maxLat, t.latency_s);
    } else {
      push({ kind: "model", first: t, last: t, count: 1, minLat: t.latency_s, maxLat: t.latency_s });
    }
  };

  const fillMenu = () => {
    const current = loaded.split("|");
    select.innerHTML = menu
      .map((m, i) => {
        const on = m.detector === current[0] && m.model === (current[1] ?? "") ? " selected" : "";
        return `<option value="${i}"${on}>${esc(m.label)}</option>`;
      })
      .join("");
  };

  form.onsubmit = (ev) => {
    ev.preventDefault();
    const now = Date.now() / 1000;
    if (!context.setParameter) {
      push({ kind: "system", text: "this connection cannot set parameters", time: now });
      draw();
      return;
    }
    const m = menu[Number(select.value)];
    const current = loaded.split("|");
    if (m && (m.detector !== current[0] || m.model !== (current[1] ?? ""))) {
      context.setParameter(`${NODE}.detector_select`, `${m.detector}|${m.model}`);
      push({ kind: "system", text: `loading ${m.label.split(" · ")[0]} ...`, time: now });
    }
    const text = input.value.trim();
    if (text) {
      // Setting the prompt starts a fresh detection in the current view
      context.setParameter(`${NODE}.prompt`, text);
      push({ kind: "user", text, time: now });
      lastPrompt = text;
      input.value = "";
    }
    draw();
  };

  context.onRender = (renderState, done) => {
    let changed = false;
    for (const event of renderState.currentFrame ?? []) {
      if (event.topic === TRACE_TOPIC) {
        try {
          addTrace(JSON.parse((event.message as { data: string }).data) as Trace);
          changed = true;
        } catch {
          // not a trace message
        }
      } else if (event.topic === MENU_TOPIC) {
        try {
          menu = JSON.parse((event.message as { data: string }).data) as MenuItem[];
          fillMenu();
        } catch {
          // not a menu message
        }
      } else if (event.topic === IMAGE_TOPIC) {
        // One image, replaced in place: the camera with the pipeline's mask and box
        const msg = event.message as { data: Uint8Array };
        const url = URL.createObjectURL(new Blob([msg.data], { type: "image/jpeg" }));
        if (!camImg) {
          cam.innerHTML = "";
          camImg = document.createElement("img");
          cam.appendChild(camImg);
        }
        camImg.src = url;
        if (camUrl) {
          URL.revokeObjectURL(camUrl);
        }
        camUrl = url;
      }
    }
    const state = renderState.parameters?.get(`${NODE}.detector_loaded`);
    if (typeof state === "string" && state !== loaded) {
      if (loaded && state.startsWith("failed")) {
        push({ kind: "system", text: `model switch failed: ${state.slice(7)}`, time: Date.now() / 1000 });
        changed = true;
      } else if (loaded) {
        const [name, model, device] = state.split("|");
        push({ kind: "system", text: `${model || name} ready on ${device ?? "?"}`, time: Date.now() / 1000 });
        changed = true;
      }
      loaded = state;
      fillMenu();
    }
    if (changed) {
      draw();
    }
    done();
  };
  context.watch("currentFrame");
  context.watch("parameters");
  context.subscribe([{ topic: TRACE_TOPIC }, { topic: IMAGE_TOPIC }, { topic: MENU_TOPIC }]);

  return () => {
    if (camUrl) {
      URL.revokeObjectURL(camUrl);
    }
  };
}
