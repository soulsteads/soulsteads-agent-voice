"use strict";

const $ = selector => document.querySelector(selector);
const paths = {
  code: "m7 7-5 5 5 5m10-10 5 5-5 5m-3-14-4 18",
  wave: "M2 10v4m4-8v12M10 2v20m4-15v10m4-12v14m4-9v4",
  box: "M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5",
  levels: "M3 10v4m4-9v14m5-16v18m5-13v8m4-6v4",
  download: "M12 3v12m-5-5 5 5 5-5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
  disk: "M2 14l3-9h14l3 9v5H2Zm0 0h20M6 16.5h.1m3 0h.1",
  book: "M12 6Q9 3 2 5v14q7-2 10 1 3-3 10-1V5q-7-2-10 1v14",
  external: "M6 18 18 6M7 6h11v11",
  right: "m9 6 6 6-6 6",
  moon: "M21 13A9 9 0 1 1 11 3a7.4 7.4 0 0 0 10 10Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20m0-16-1.5 1.5m-13 13L4 20",
  play: "M6 4q0-2 2-1l13 8q1.5 1 0 2L8 21q-2 1-2-1Z",
  mic: "M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0ZM5 10v2a7 7 0 0 0 14 0v-2m-7 9v3",
  speaker: "M3 9h4l5-5v16l-5-5H3Zm13-1a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14",
  down: "m6 9 6 6 6-6",
  filter: "M3 8h4m4 0h10M3 16h10m4 0h4M11 8a2 2 0 1 1-4 0 2 2 0 0 1 4 0m6 8a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  check: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M8 12l3 3 5-6",
  petals: "M12 12C-4 0 20-3 12 12C24-4 27 20 12 12C28 24 4 27 12 12C0 28-3 4 12 12Z",
  diamond: "M12 2 2 12l10 10 10-10ZM12 7l-5 5 5 5 5-5Z",
  eye: "M1 12Q12-2 23 12 12 26 1 12ZM16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  layers: "M12 2 2 7l10 5 10-5ZM2 12l10 5 10-5M2 17l10 5 10-5",
};
const icon = key => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach(el => el.innerHTML = icon(el.dataset.icon));

// Keep all model and config strings out of HTML syntax.
function esc(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}
const formatSize = bytes => bytes >= 1e9 ? (bytes/1e9).toFixed(1)+" GB" : Math.round(bytes/1e6)+" MB";
const labels = {stt: "Speech to text", tts: "Text to speech"};
const glyph = {stt: "mic", tts: "speaker"};
const pages = {
  models: ["Model library", "Download speech models and choose your active pair."],
  playground: ["Playground", "Try the active models with an audio file or a line of text."],
  endpoints: ["Endpoints", "Connect your app to this gateway with OpenAI-compatible URLs."],
  downloads: ["Downloads", "Track model downloads and verification during this server session."],
};
let data, page, task = "all", timer, noticeTimer, sequence = 0;
const model = id => data.models.find(m => m.id === id);
const active = m => data.defaults[m.task] === m.id;
const busy = job => job && ["queued","downloading","extracting"].includes(job.state);

function theme(dark) {
  document.body.dataset.theme = dark ? "dark" : "light";
  $("#theme").innerHTML = icon(dark ? "sun" : "moon");
  $("#theme").setAttribute("aria-pressed", dark);
}
theme(localStorage.theme === "dark");
$("#theme").onclick = () => {
  theme(document.body.dataset.theme !== "dark");
  localStorage.theme = document.body.dataset.theme;
};

function notify(message) {
  const el = $("#notice");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => el.hidden = true, 4500);
}

async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error?.message || "Request failed (" + res.status + ")");
  }
  return res;
}

async function change(action, id) {
  try {
    await request("/api/"+action, {
      method: "POST",
      headers: {"Content-Type":"application/json","X-Agent-Voice":"library"},
      body: JSON.stringify({model:id}),
    });
    notify(model(id).title + {activate:" is active.", download:" added to downloads.", unload:" unloaded."}[action]);
  } catch (error) {
    notify(error.message);
  }
  await refresh();
}

// Two distinct envelopes rendered as vector amplitude bars.
function waveform(task) {
  const peak = (x,w) => Math.exp(-x*x/(w*w));
  let bars = "";
  for (let i=0; i<76; i++) {
    const x = i/75;
    const envelope = task === "stt"
      ? .22*peak(x-.21,.075)+.96*peak(x-.47,.104)+.59*peak(x-.72,.075)+.16*peak(x-.9,.055)
      : .4*peak(x-.24,.09)+.82*peak(x-.5,.12)+.7*peak(x-.66,.07)+.32*peak(x-.82,.07);
    const h = 1.4+envelope*(32+11*Math.sin(i*2.3)+8*Math.cos(i*4.1));
    bars += `<path d="M${i*4} ${50-h}V${50+h}"/>`;
  }
  return `<svg class="wave" viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true">${bars}</svg>`;
}

function renderPair() {
  $("#pair").innerHTML = Object.keys(labels).map(key => {
    const options = data.models.filter(m => m.task === key && m.installed);
    const current = model(data.defaults[key]);
    const name = current?.title || (options.length ? "Select model" : "Browse models");
    const select = options.length ? `<select data-picker="${key}" aria-label="Active ${labels[key].toLowerCase()} model">
      ${current ? "" : '<option disabled selected>Select model</option>'}
      ${options.map(m => `<option value="${esc(m.id)}" ${active(m) ? "selected" : ""}>${esc(m.title)}</option>`).join("")}
    </select>` : `<button data-browse="${key}" aria-label="Browse ${labels[key].toLowerCase()} models"></button>`;
    return `<div class="ss-card slot ${key}">
      ${waveform(key)}
      <div class="category">${icon(glyph[key])}${labels[key]}</div>
      <div class="choice"><strong>${esc(name)}</strong>${icon(options.length ? "down" : "right")}</div>
      ${select}
    </div>`;
  }).join("");
  $("#hints").innerHTML = (model(data.defaults.stt)?.hints || []).map(v => `<option>${esc(v)}</option>`).join("");
  $("#voices").innerHTML = (model(data.defaults.tts)?.voices || []).map(v => `<option>${esc(v)}</option>`).join("");
}
const marks = {
  "Useful Sensors": ["moon","blue"], Piper:["wave","orange"], OpenAI:["petals","black"],
  Hexgrad:["diamond","pink"], NVIDIA:["eye","lime"], Kyutai:["levels","blue"],
  Qwen:["layers","purple"], Cohere:["petals","orange"], Meta:["layers","blue"],
};
function identity(m) {
  const [shape,tint] = marks[m.publisher] || [glyph[m.task],m.task === "stt"?"blue":"purple"];
  return `<div class="identity"><span class="mark ${tint}">${icon(shape)}</span>
    <div><strong>${esc(m.title)}</strong><small>${esc(m.publisher)}</small></div></div>`;
}
function action(m, inDetails = false) {
  const job = data.jobs[m.id];
  if (active(m)) return `<span class="active">${icon("check")}Active</span>`;
  if (busy(job)) {
    const pct = Math.min(100,Math.floor(job.bytes/m.size*100));
    const label = {queued:"Queued",downloading:pct+"%",extracting:"Extracting"}[job.state];
    return `<a class="progress" href="#downloads">${label}<progress max="100" value="${pct}"></progress></a>`;
  }
  const attr = `data-model="${esc(m.id)}" class="ss-button"`;
  if (m.installed) return `<button ${attr} data-action="activate">Use model</button>`;
  if (m.configured) return "File unavailable";
  if (m.downloadable === false) return inDetails ? "" : `<button class="ss-button" data-info="${esc(m.id)}">${icon("download")}Get files</button>`;
  return `<button ${attr} data-action="download">${icon("download")}${job?.error?"Retry":"Download"}</button>`;
}
function renderList() {
  if (!data) return;
  const query = $("#search").value.trim().toLowerCase();
  const status = $("#filter").value;
  const models = data.models.filter(m =>
    (task === "all" || m.task === task) &&
    ({all:true,installed:m.installed,available:!m.installed,active:active(m)})[status] &&
    [m.id,m.title,m.publisher,m.languages,...(m.aliases || [])].join(" ").toLowerCase().includes(query));
  $("#list").innerHTML = models.map(m => `<tr title="${esc(m.id)}">
    <td><button class="info" data-info="${esc(m.id)}" aria-label="View ${esc(m.title)} details">${identity(m)}</button></td>
    <td><span class="badge ${m.task}">${icon(glyph[m.task])}${m.task.toUpperCase()}</span></td>
    <td>${esc(m.languages || "Configured")}</td>
    <td>${m.size ? formatSize(m.size) : "—"}</td>
    <td>${action(m)}</td></tr>`).join("");
  $("#empty").hidden = !!models.length;
  $("#empty").textContent = "No matching models. Try another search or filter.";
}
const details = $("#details");
$("#close").onclick = () => details.close();
function showDetails(m) {
  const spec = m.speculative;
  const mode = spec?.method === "rnnt_blank" ? `Blank prediction · up to ${spec.blank_frames} frames`
    : spec?.method === "codec_continuation" ? `Speech continuation · up to ${spec.codec_frames} frames`
    : spec?.method === "speech_lookup" ? `Speech token lookup · match ${spec.lookup_ngram}, draft up to ${spec.draft_tokens}`
    : spec?.method === "whisper_lookup" ? `Match ${spec.lookup_ngram} tokens · draft up to ${spec.draft_tokens}`
    : m.draft_tokens ? `Up to ${m.draft_tokens} draft tokens` : null;
  const status = m.configured ? "Configured" : m.installed ? "Installed" : "Available";
  const rows = [
    ["Model ID", m.id],
    ["OpenAI aliases", m.aliases?.join(", ")],
    ["Status", active(m) ? "Active" : status],
    ["Runtime", m.runtime || (m.publisher === "Server" ? "Configured server" : "Local checkpoint")],
    ["Languages", m.languages],
    ["Language hints", m.hints?.join(", ")],
    ["Weights", m.format?.toUpperCase()],
    ["Audio device", m.audio_device?.toUpperCase()],
    ["Q4_K projections", m.packed_q4k == null ? null : m.packed_q4k ? "Packed" : "Not packed"],
    ["Q8_0 projections", m.packed_q4k != null || m.packed_q8 == null ? null : m.packed_q8 ? "Packed" : "Not packed"],
    ["Speculative decoding", mode],
    ["Draft weights", spec?.draft_ready === false ? "Missing" : null],
    ["Accepted proposals", spec?.proposed ? `${spec.accepted} of ${spec.proposed} (${Math.round(100 * spec.accepted / spec.proposed)}%)` : null],
    [spec?.method === "codec_continuation" ? "Flow model steps" : "Target passes", spec?.target_passes],
    ["Codec passes", spec?.codec_passes],
    ["Timestamps", m.timestamps ? (m.diarization ? "Words, segments and speaker labels" : "Word and segment estimates") : null],
    ["Named voices", m.voices?.join(", ")],
    ["Streaming output", m.streaming_pcm ? "24 kHz mono PCM16 · speed 1" : null],
    ["Archive SHA-256", m.sha256],
    ...Object.entries(m.checksums || {}).map(([file, hash]) => [file+" SHA-256",hash]),
  ];
  const mirror = !m.configured && !m.installed && m.downloadable === false
    ? `<h3>Offline installation</h3>
      <p>Save each file under a folder named <code>mirror</code> using the paths below.</p>
      <ul>${Object.entries(m.sources).map(([path,url]) =>
        `<li><a href="${esc(url)}" target="_blank" rel="noreferrer">${esc(path)}</a></li>`
      ).join("")}</ul>
      <p>Run this command from the parent folder with the server’s configuration.</p>
      <code>soulsteads-voice install --from mirror ${esc(m.id)}</code>` : "";
  $("#details .ss-dialog-body").innerHTML = identity(m) + mirror +
    "<dl>" + rows.filter(([,v])=>v).map(([k,v])=>`<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("") + "</dl>" +
    (m.loaded ? '<p>Unloading releases the model. The next request loads it again.</p>' : "") +
    `<div class="ss-dialog-actions">
      ${m.loaded ? `<button class="ss-button" data-action="unload" data-model="${esc(m.id)}">Unload from memory</button>` : ""}
      ${action(m, true)}
    </div>`;
  details.showModal();
}
function renderDownloads() {
  const jobs = Object.entries(data.jobs).reverse();
  const count = jobs.filter(([,job]) => busy(job)).length;
  $("#count").textContent = count;
  $("#count").hidden = !count;
  $("#downloads").innerHTML = jobs.map(([id, job]) => {
    const m = model(id);
    const status = job.error || (job.state === "downloading" ? formatSize(job.bytes)+" of "+formatSize(m.size) : job.state);
    return `<article class="ss-card">${identity(m)}<span>${esc(status)}</span>${action(m)}</article>`;
  }).join("") || '<div class="ss-card empty">No downloads this session. <a href="#models">Browse models</a></div>';
  return count;
}
function endpoint(label, path) {
  return `<div class="endpoint"><label>${label}
    <textarea readonly rows="1">${esc(location.origin + "/v1" + path)}</textarea></label>
    <button class="ss-button" type="button" aria-label="Copy ${label}">Copy</button></div>`;
}
$("#base-url").innerHTML = endpoint("Base URL", "");
$("#audio-urls").innerHTML = endpoint("Speech to text · multipart", "/audio/transcriptions")
  + endpoint("Text to speech · JSON", "/audio/speech");
$("#models-url").innerHTML = endpoint("Models", "/models");
$("#endpoints").onclick = async e => {
  const row = e.target.closest(".endpoint");
  if (!row) return;
  const input = row.querySelector("textarea");
  if (e.target.tagName !== "BUTTON") return input.select();
  try {
    await navigator.clipboard.writeText(input.value);
    notify("URL copied.");
  } catch {
    input.focus();
    input.select();
    notify("URL selected. Use your device’s copy command.");
  }
};

const vadFields = [
  ["mode","Mode (0–3)",0,3,1],
  ["min_rms","Minimum RMS",0,32767,1],
  ["onset_ms","Speech onset (ms)",20,500,20],
  ["silence_ms","End silence (ms)",100,3000,20],
  ["pre_roll_ms","Pre-roll (ms)",0,1000,20],
  ["tail_ms","Keep silence (ms)",0,3000,20,"End silence"],
  ["interrupt_ms","Interruption (ms)",0,1000,20,"Speech onset"],
  ["interrupt_min_rms","Interruption RMS",0,32767,1,"Minimum RMS"],
  ["max_speech_ms","Turn limit (ms)",1000,60000,20],
];
function vadValues() {
  return Object.fromEntries([...document.querySelectorAll("[data-vad]")].map(input =>
    [input.dataset.vad, input.value === "" ? null : input.valueAsNumber]));
}
let vadRevision = 0;
function showVadConfig() {
  vadRevision++;
  $("#vad-report").textContent = "";
  $("#vad-toml").textContent = ["[vad]", ...Object.entries(vadValues())
    .filter(([,value])=>value !== null).map(([key,value])=>key+" = "+value)].join("\n");
}
function resetVad(settings) {
  $("#vad-fields").innerHTML = vadFields.map(([key,title,min,max,step,placeholder]) =>
    `<label>${title}<input type="number" data-vad="${key}" min="${min}" max="${max}" step="${step}"
      value="${settings[key] ?? ""}" ${placeholder ? `placeholder="${placeholder}"` : "required"}></label>`).join("");
  showVadConfig();
}
$("#vad-fields").oninput = showVadConfig;
$("#vad-reset").onclick = () => resetVad(data.vad);
$("#recognize").elements.file.onchange = showVadConfig;
$("#vad-preview").onclick = async () => {
  const form = $("#recognize");
  if (!form.reportValidity()) return;
  const revision = vadRevision;
  const body = new FormData();
  body.set("file",form.elements.file.files[0]);
  body.set("vad",JSON.stringify(vadValues()));
  const report = $("#vad-report");
  report.textContent = "Checking recording…";
  $("#vad-preview").disabled = true;
  try {
    const r = await (await request("/api/vad/preview",{method:"POST",headers:{"X-Agent-Voice":"library"},body})).json();
    if (revision !== vadRevision) return;
    const time = ms => ms === null ? "none" : ms+" ms";
    report.textContent = [
      r.turns+" speech segment"+(r.turns===1?"":"s"),
      "First onset "+time(r.speech_started_ms),
      "First interruption "+(r.vad.interrupt_ms===0?"disabled":time(r.interruption_ms)),
      "Kept "+time(r.retained_ms)+" of "+time(r.duration_ms)
    ].join(" · ");
  } catch (e) { if (revision === vadRevision) report.textContent = e.message; }
  finally { $("#vad-preview").disabled = false; }
};

function updateTiming() {
  const current = data && model(data.defaults.stt);
  const enabled = !!current?.timestamps && !$("#recognize").elements.agent.value;
  const format = $("#transcript-format");
  $("#timed-options").hidden = !enabled;
  if (!enabled) format.value = "json";
  const timed = enabled && format.value !== "json";
  $("#timing-note").hidden = !timed;
  $("#vad-enable").disabled = timed;
  if (timed) $("#vad-enable").checked = false;
  $("#speaker-option").hidden = !timed || !current?.diarization;
  if ($("#speaker-option").hidden) $("#speaker-labels").checked = false;
}
$("#transcript-format").onchange = updateTiming;

async function refresh() {
  const current = ++sequence;
  clearTimeout(timer);
  try {
    const next = await (await request("/api/library")).json();
    if (current !== sequence) return;
    $("#connection").textContent = "Local server";
    $("#connection").className = "online";
    if (!data) resetVad(next.vad);
    const changed = !data || JSON.stringify(next.defaults)!==JSON.stringify(data.defaults)
      || next.models.some(m => m.installed !== model(m.id)?.installed);
    if (data) {
      for (const [id,job] of Object.entries(next.jobs)) {
        if (busy(data.jobs[id]) && !busy(job)) notify(job.error || model(id).title+" installed.");
      }
      if (data.defaults.tts !== next.defaults.tts) {
        $("#synthesize").elements.voice.value = "";
        clearPlayground.tts();
        if ($("#recognize").elements.agent.value) clearPlayground.stt();
      }
      if (data.defaults.stt !== next.defaults.stt) {
        $("#recognize").elements.language.value = "";
        clearPlayground.stt();
      }
    }
    if (JSON.stringify(data?.agents) !== JSON.stringify(next.agents)) {
      const agents = Object.entries(next.agents || {});
      const select = $("#recognize").elements.agent;
      select.replaceChildren(new Option("No agent · transcribe only",""),
        ...agents.map(([name, protocol]) => new Option(name+" · "+protocol.toUpperCase(), name)));
      select.value = "";
      select.onchange();
      $("#agent-choice").hidden = !agents.length;
    }
    const updateRows = changed || JSON.stringify(data.jobs) !== JSON.stringify(next.jobs);
    data = next;
    const {total,free} = data.disk;
    $("#disk").value = 1-free/total;
    $("#free").textContent = formatSize(free)+" free of "+formatSize(total);
    if (changed) renderPair();
    updateTiming();
    if (updateRows) renderList();
    const pending = updateRows ? renderDownloads() : Object.values(data.jobs).some(busy);
    timer = setTimeout(refresh, pending ? 800 : 20000);
  } catch (err) {
    $("#connection").textContent = "Disconnected";
    $("#connection").className = "";
    if (!data) $("#empty").textContent = err.message;
    timer = setTimeout(refresh,5000);
  }
}
function navigate() {
  if (details.open) details.close();
  page = Object.keys(pages).find(p => location.hash === "#"+p) || "models";
  for (const key in pages) $("#"+key).hidden = key !== page;
  document.querySelectorAll(".ss-nav a").forEach(a => {
    if (a.hash === "#"+page) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  $("#page").textContent = page[0].toUpperCase()+page.slice(1);
  $("#title").textContent = pages[page][0];
  document.title = pages[page][0]+" · Agent Voice";
  $("#subtitle").textContent = pages[page][1];
  $("#pair").hidden = page === "downloads";
  $("#jump").hidden = page !== "models";
  window.scrollTo(0,0);
}
function chooseType(key) {
  task = key;
  document.querySelectorAll("[data-task]").forEach(el => el.setAttribute("aria-pressed", el.dataset.task===task));
  renderList();
}
$("#search").oninput = $("#filter").onchange = renderList;
$("#pair").onchange = e => change("activate",e.target.value);
document.addEventListener("click", e => {
  const button = e.target.closest("button");
  if (!button) return;
  const {task, browse, action, model: id} = button.dataset;
  if (button.dataset.info) showDetails(model(button.dataset.info));
  if (task) chooseType(task);
  if (browse) {
    location.hash = "models";
    $("#search").value = "";
    $("#filter").value = "all";
    chooseType(browse);
    $("#search").focus({preventScroll:true});
  }
  if (action) {
    if (details.open) details.close();
    button.disabled = true;
    change(action,id).finally(() => button.disabled = false);
  }
});
const clearPlayground = {};
for (const [id,key] of [["recognize","stt"],["synthesize","tts"]]) {
  const form = $("#"+id);
  const result = form.querySelector("output");
  const submit = form.querySelector("button:not([type=button])");
  const player = form.querySelector("audio");
  const save = form.querySelector("#save-transcript");
  let revision = 0;
  function clearOutput() {
    revision++;
    result.textContent = "";
    if (save) {
      if (save.href) URL.revokeObjectURL(save.href);
      save.removeAttribute("href");
      save.hidden = true;
    }
    player.hidden = true;
    if (player.src) {
      player.pause();
      URL.revokeObjectURL(player.src);
      player.removeAttribute("src");
      player.load();
    }
  }
  clearPlayground[key] = clearOutput;
  form.addEventListener("input", event => {
    if (event.target.hasAttribute("data-vad") && !$("#vad-enable").checked) return;
    clearOutput();
  });
  if (key === "stt") {
    // Only validate detection parameters when the request will use them.
    form.noValidate = true;
    $("#vad-reset").addEventListener("click", () => {
      if ($("#vad-enable").checked) clearOutput();
    });
    form.elements.agent.onchange = () => {
      updateTiming();
      submit.textContent = form.elements.agent.value ? "Send to agent" : "Transcribe";
    };
  }
  form.onsubmit = async e => {
    e.preventDefault();
    if (submit.disabled) return;
    if (key === "stt") {
      const invalid = Array.from(form.elements).find(field =>
        field.willValidate && !field.validity.valid &&
        (!field.hasAttribute("data-vad") || $("#vad-enable").checked));
      if (invalid) {
        if (invalid.hasAttribute("data-vad")) $("#vad-panel").open = true;
        invalid.reportValidity();
        return;
      }
    }
    const selected = data?.defaults[key];
    if (!selected) return notify("Choose a model first.");
    clearOutput();
    const submitted = revision;
    submit.disabled = true;
    result.textContent = "Running "+model(selected).title+"…";
    const body = new FormData(form);
    body.set("model",selected);
    try {
      if (key === "stt") {
        if ($("#vad-enable").checked) body.set("vad",JSON.stringify(vadValues()));
        if (!body.get("language").trim()) body.delete("language");
        if (body.get("agent")) {
          if (!data.defaults.tts) throw new Error("Choose a speech model for the reply.");
          body.delete("model");
          body.set("stt_model", selected);
          body.set("tts_model", data.defaults.tts);
          result.textContent = "Waiting for "+body.get("agent")+"…";
          const res = await request("/v1/voice/turns",{method:"POST",body});
          const audio = await res.blob();
          if (submitted !== revision) return;
          player.src = URL.createObjectURL(audio);
          player.hidden = false;
          result.textContent = "Reply from "+body.get("agent");
          return;
        }
        body.delete("agent");
        const format = $("#transcript-format").value;
        body.set("response_format",format);
        if (format === "verbose_json") {
          body.append("timestamp_granularities[]","word");
          body.append("timestamp_granularities[]","segment");
        }
        if ($("#speaker-labels").checked) body.set("diarization","true");
        const res = await request("/v1/audio/transcriptions",{method:"POST",body});
        const ext = {json:"txt",verbose_json:"json",srt:"srt",vtt:"vtt"}[format];
        let transcript;
        if (format === "json") transcript = (await res.json()).text;
        else if (format === "verbose_json") transcript = JSON.stringify(await res.json(),null,2);
        else transcript = await res.text();
        if (submitted !== revision) return;
        result.textContent = transcript || "No speech detected.";
        if (transcript) {
          save.href = URL.createObjectURL(new Blob([transcript],{type:"text/plain;charset=utf-8"}));
          save.download = "transcript."+ext;
          save.textContent = "Download "+ext.toUpperCase();
          save.hidden = false;
        }
      } else {
        body.set("voice",body.get("voice").trim() || "default");
        body.set("response_format","wav");
        const res = await request("/v1/audio/speech",{method:"POST",
          headers:{"Content-Type":"application/json"},body:JSON.stringify(Object.fromEntries(body))});
        const audio = await res.blob();
        if (submitted !== revision) return;
        player.src = URL.createObjectURL(audio);
        player.hidden = false;
        result.textContent = "";
      }
    } catch (error) { if (submitted === revision) result.textContent = error.message; }
    finally { submit.disabled = false; refresh(); }
  };
}
window.addEventListener("hashchange",navigate);
navigate();
refresh();
