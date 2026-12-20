import { PanelExtensionContext } from "@foxglove/extension";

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

const TRACE_TOPIC = "/vs/detector_trace";
const IMAGE_TOPIC = "/vs/detector_input/compressed";
const KEEP = 20;

const CSS = `
.vt { font: 13px/1.4 system-ui, sans-serif; height: 100%; overflow-y: auto; padding: 8px;
      box-sizing: border-box; display: flex; flex-direction: column; gap: 12px; }
.vt-pair { display: flex; flex-direction: column; gap: 4px; }
.vt-msg { border: 1px solid rgba(128,128,128,.35); border-radius: 8px; padding: 6px 8px; max-width: 92%; }
.vt-user { align-self: flex-start; background: rgba(128,128,128,.10); }
.vt-model { align-self: flex-end; background: rgba(234,88,12,.08); border-color: rgba(234,88,12,.4); }
.vt-head { font-weight: 600; margin-bottom: 3px; }
.vt-meta { font-weight: 400; opacity: .6; margin-left: 6px; }
.vt img { display: block; width: 200px; border-radius: 4px; margin: 3px 0; }
.vt pre { white-space: pre-wrap; word-break: break-word; margin: 2px 0; max-height: 160px;
          overflow-y: auto; font-size: 12px; }
.vt summary { cursor: pointer; opacity: .8; }
.vt ul { margin: 2px 0 2px 16px; padding: 0; }
.vt-ok { color: #16a34a; font-weight: 600; }
.vt-none { color: #c2410c; font-weight: 600; }
.vt-empty { opacity: .7; font-style: italic; }
`;

function esc(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

function renderTrace(t: Trace, image: string | undefined): string {
  const when = new Date(t.time * 1000).toLocaleTimeString();
  const img = image ? `<img src="${image}">` : "";
  const request = t.request
    ? `<details><summary>full instruction</summary><pre>${esc(t.request)}</pre></details>`
    : "";
  let thinking = "";
  if (t.reasoning) {
    thinking = `<details open><summary>reasoning</summary><pre>${esc(t.reasoning.trim())}</pre></details>`;
  } else if (t.detector !== "vlm" && t.boxes.length > 0) {
    const items = t.boxes.map((b) => `<li>${esc(b.label || "?")}: score ${b.score.toFixed(2)}</li>`);
    thinking = `<details open><summary>candidates (text-image matching)</summary><ul>${items.join("")}</ul></details>`;
  }
  const answer = t.answer ? `<div class="vt-meta">answer</div><pre>${esc(t.answer.trim())}</pre>` : "";
  let result: string;
  if (t.chosen !== null && t.boxes.length > 0) {
    const b = t.boxes[0]!.box.map((v) => v.toFixed(0));
    result = `<span class="vt-ok">target found</span> (${b[0]}, ${b[1]})-(${b[2]}, ${b[3]}) px → the tracker follows it, IBVS servos`;
  } else if (t.error) {
    result = `<span class="vt-none">${esc(t.error)}</span> → no box, the robot does not move`;
  } else {
    result = `<span class="vt-none">no target</span> → the robot does not move`;
  }
  if (t.verifier_dropped > 0) {
    result += ` (verifier dropped ${t.verifier_dropped})`;
  }
  return `<div class="vt-pair">
    <div class="vt-msg vt-user"><div class="vt-head">pipeline → ${esc(t.model)}<span class="vt-meta">${when}</span></div>
      ${img}<div>find: <b>"${esc(t.prompt)}"</b></div>${request}</div>
    <div class="vt-msg vt-model"><div class="vt-head">${esc(t.model)}<span class="vt-meta">${t.latency_s.toFixed(2)} s</span></div>
      ${thinking}${answer}<div>${result}</div></div></div>`;
}

export function initModelTracePanel(context: PanelExtensionContext): () => void {
  const style = document.createElement("style");
  style.textContent = CSS;
  const root = document.createElement("div");
  root.className = "vt";
  context.panelElement.appendChild(style);
  context.panelElement.appendChild(root);

  const traces: Trace[] = [];
  const images = new Map<number, string>(); // trace id -> object URL of the JPEG

  const draw = () => {
    if (traces.length === 0) {
      root.innerHTML = `<div class="vt-empty">No model call yet. The model runs when a target is detected
        (reference pose, or after the tracker lost it). Topic ${TRACE_TOPIC}.</div>`;
      return;
    }
    // Like a chat: oldest on top, newest at the bottom, scrolled into view
    root.innerHTML = traces.map((t) => renderTrace(t, images.get(t.id))).join("");
    root.scrollTop = root.scrollHeight;
  };

  context.onRender = (renderState, done) => {
    let changed = false;
    for (const event of renderState.currentFrame ?? []) {
      if (event.topic === TRACE_TOPIC) {
        try {
          traces.push(JSON.parse((event.message as { data: string }).data) as Trace);
          changed = true;
        } catch {
          // not a trace message
        }
      } else if (event.topic === IMAGE_TOPIC) {
        const msg = event.message as { header: { frame_id: string }; data: Uint8Array };
        const id = Number(msg.header.frame_id.replace("trace:", ""));
        if (!Number.isNaN(id)) {
          images.set(id, URL.createObjectURL(new Blob([msg.data], { type: "image/jpeg" })));
          // the image arrives after its text: once loaded it pushes the chat up, follow it
          setTimeout(() => (root.scrollTop = root.scrollHeight), 50);
          changed = true;
        }
      }
    }
    while (traces.length > KEEP) {
      const old = traces.shift()!;
      const url = images.get(old.id);
      if (url) {
        URL.revokeObjectURL(url);
        images.delete(old.id);
      }
    }
    if (changed) {
      draw();
    }
    done();
  };
  context.watch("currentFrame");
  context.subscribe([{ topic: TRACE_TOPIC }, { topic: IMAGE_TOPIC }]);
  draw();

  return () => {
    images.forEach((url) => URL.revokeObjectURL(url));
  };
}
