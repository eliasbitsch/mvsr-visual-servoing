import { PanelExtensionContext } from "@foxglove/extension";

// The foundation model as a chat. Top: the live camera image with the pipeline's annotation
// (mask, box), updated in place. Middle: what was asked and what the model answered, as text
// only; calls in a row with the same answer raise a counter on one bubble instead of adding new
// ones (a detector runs every second). Bottom: the live-demo controls (demo_server.py).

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
// The live-demo backend (vs_evaluation/demo_server.py), shared with the notebook
const REQUEST_TOPIC = "/vs/demo_request";
const STATUS_TOPIC = "/vs/demo_status";
type Status = {
  busy: boolean;
  id: string | null;
  action: string;
  kind: string;
  text: string;
  targets: Record<string, Record<string, string>>;
};
const KINDS: [string, string][] = [
  ["plain", "plain: name and colour"],
  ["description", "description: neither name nor colour"],
  ["trap", "trap: an object that is not there"],
];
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
.mc-bar { flex: none; display: flex; flex-direction: column; gap: 12px; padding: 16px 18px 18px;
          border-top: 1px solid rgba(128,128,128,.3); }
.mc-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.mc-row select { max-width: 100%; flex: 1 1 160px; }
.mc-row .mc-prompt { flex: 3 1 200px; }
.mc-bar select, .mc-bar .mc-prompt, .mc-bar button { font: inherit; min-height: 36px; padding: 7px 12px;
          border-radius: 8px; border: 1px solid rgba(128,128,128,.45); background: rgba(128,128,128,.12);
          color: inherit; box-sizing: border-box; }
.mc-bar option { background: #fff; color: #111; }
.mc-bar button { background: #c2410c; color: #fff; border-color: #c2410c; font-weight: 700; cursor: pointer;
                 padding: 7px 20px; }
.mc-bar button:disabled { opacity: .5; cursor: wait; }
.mc-bar .mc-overview { background: #fff; color: #c2410c; }
.mc-disturb { gap: 24px; margin-top: 2px; padding-top: 14px; border-top: 1px solid rgba(128,128,128,.2); }
.mc-slider { display: flex; align-items: center; gap: 10px; font-size: 13px; }
.mc-slider input { width: 130px; }
.mc-slider span { min-width: 40px; opacity: .8; }
.mc-state { margin-left: auto; font-size: 12px; opacity: .8; }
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
      <div class="mc-row">
        <select class="mc-model" title="model: parameters and time per call on our RTX 3080 Ti"></select>
        <select class="mc-mode" title="lab object: prompt from the catalogue; free text: your own words">
          <option value="lab">lab object</option><option value="free">free text</option></select>
      </div>
      <div class="mc-row">
        <select class="mc-target" title="the object the arm looks at"></select>
        <select class="mc-kind" title="how the object is named">
          ${KINDS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>
        <input class="mc-prompt" placeholder="describe anything: the model searches all objects" />
      </div>
      <div class="mc-row">
        <button type="submit">Run</button>
        <button type="button" class="mc-overview" title="camera above all objects">Above objects</button>
      </div>
      <div class="mc-row mc-disturb">
        <label class="mc-slider">occlusion
          <input class="mc-occ" type="range" min="0" max="0.6" step="0.1" value="0" /><span>0 %</span></label>
        <label class="mc-slider">light
          <input class="mc-light" type="range" min="0.1" max="1.5" step="0.1" value="1" /><span>100 %</span></label>
        <span class="mc-state">waiting for the demo server</span>
      </div>
    </form>`;
  context.panelElement.appendChild(style);
  context.panelElement.appendChild(root);

  const cam = root.querySelector<HTMLDivElement>(".mc-cam")!;
  const chat = root.querySelector<HTMLDivElement>(".mc-chat")!;
  const form = root.querySelector<HTMLFormElement>(".mc-bar")!;
  const select = form.querySelector<HTMLSelectElement>(".mc-model")!;
  const targetSel = form.querySelector<HTMLSelectElement>(".mc-target")!;
  const kindSel = form.querySelector<HTMLSelectElement>(".mc-kind")!;
  const modeSel = form.querySelector<HTMLSelectElement>(".mc-mode")!;
  const input = form.querySelector<HTMLInputElement>(".mc-prompt")!;
  const runBtn = form.querySelector<HTMLButtonElement>("button[type=submit]")!;
  const overviewBtn = form.querySelector<HTMLButtonElement>(".mc-overview")!;
  const occ = form.querySelector<HTMLInputElement>(".mc-occ")!;
  const light = form.querySelector<HTMLInputElement>(".mc-light")!;
  const stateEl = form.querySelector<HTMLSpanElement>(".mc-state")!;
  let status: Status | undefined;
  let lastAnswer = "";

  const entries: Entry[] = [];
  let menu: MenuItem[] = [];
  let menuText = "";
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

  const canPublish = Boolean(context.advertise && context.publish);
  context.advertise?.(REQUEST_TOPIC, "std_msgs/msg/String");
  const send = (action: string, fields: Record<string, unknown>) => {
    const id = `lb-${Date.now()}`;
    context.publish?.(REQUEST_TOPIC, { data: JSON.stringify({ id, action, ...fields }) });
  };
  const say = (text: string) => {
    push({ kind: "system", text, time: Date.now() / 1000 });
    draw();
  };

  // Two modes. Lab object: object and kind of prompt, the prompt comes from the catalogue.
  // Free text: no object, only the text field; the model searches all objects for it
  const fillPrompt = () => {
    const own = modeSel.value === "free";
    targetSel.style.display = kindSel.style.display = own ? "none" : "";
    input.style.display = own ? "" : "none";
    const t = status?.targets[targetSel.value];
    if (own) {
      input.value = "";
      input.focus();
    } else if (t) {
      input.value = t[kindSel.value] ?? "";
    }
  };
  const fillTargets = () => {
    const keep = targetSel.value || "blue_box";
    targetSel.innerHTML = Object.entries(status?.targets ?? {})
      .map(([k, t]) => `<option value="${k}"${k === keep ? " selected" : ""}>${esc(t.label ?? k)}</option>`)
      .join("");
    fillPrompt();
  };
  targetSel.onchange = fillPrompt;
  kindSel.onchange = fillPrompt;
  modeSel.onchange = fillPrompt;
  fillPrompt();

  select.onchange = () => {
    const m = menu[Number(select.value)];
    if (m) {
      send("model", { detector: m.detector, model: m.model });
      say(`loading ${m.label.split(" · ")[0]} ...`);
    }
  };
  const sliderText = () => {
    occ.nextElementSibling!.textContent = `${Math.round(Number(occ.value) * 100)} %`;
    light.nextElementSibling!.textContent = `${Math.round(Number(light.value) * 100)} %`;
  };
  occ.oninput = sliderText;
  light.oninput = sliderText;
  // Applied when the slider is released, also in the middle of a run
  occ.onchange = light.onchange = () => {
    if (!targetSel.value) {
      say("no target list from the demo server yet");
      return;
    }
    send("disturb", { target: targetSel.value, occlusion: Number(occ.value), light: Number(light.value) });
  };

  form.onsubmit = (ev) => {
    ev.preventDefault();
    const text = input.value.trim();
    if (!text) {
      return;
    }
    const own = modeSel.value === "free";
    if (!canPublish || !status || (!own && !targetSel.value)) {
      // No demo server: the prompt still starts a fresh detection in the current view
      context.setParameter?.(`${NODE}.prompt`, text);
      say("demo server not running: detection only, the arm does not move");
    } else {
      send("run", own ? { prompt: text } : { target: targetSel.value, prompt: text, trap: kindSel.value === "trap" });
    }
    push({ kind: "user", text, time: Date.now() / 1000 });
    lastPrompt = text;
    draw();
  };

  overviewBtn.onclick = () => {
    if (canPublish && status) {
      send("overview", {});
      say("moving above all objects ...");
    } else {
      say("demo server not running: the arm cannot move");
    }
  };

  const onStatus = (s: Status) => {
    status = s;
    if (targetSel.options.length === 0) {
      fillTargets();
    }
    runBtn.disabled = overviewBtn.disabled = s.busy;
    stateEl.textContent = s.busy ? `running: ${s.text}` : `ready · last: ${s.text}`;
    const answer = `${s.id}|${s.kind}`;
    if (s.id && !s.busy && s.kind !== "working" && answer !== lastAnswer) {
      lastAnswer = answer;
      say(s.text);
    }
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
      } else if (event.topic === STATUS_TOPIC) {
        try {
          onStatus(JSON.parse((event.message as { data: string }).data) as Status);
        } catch {
          // not a status message
        }
      } else if (event.topic === MENU_TOPIC) {
        try {
          // Repeated every few seconds: rebuild only on a change, an open list stays open
          const data = (event.message as { data: string }).data;
          if (data === menuText) {
            continue;
          }
          menuText = data;
          menu = JSON.parse(data) as MenuItem[];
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
    if (typeof state === "string" && state !== loaded && !state.startsWith("loading")) {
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
  context.subscribe([{ topic: TRACE_TOPIC }, { topic: IMAGE_TOPIC }, { topic: MENU_TOPIC },
    { topic: STATUS_TOPIC }]);

  return () => {
    context.unadvertise?.(REQUEST_TOPIC);
    if (camUrl) {
      URL.revokeObjectURL(camUrl);
    }
  };
}
