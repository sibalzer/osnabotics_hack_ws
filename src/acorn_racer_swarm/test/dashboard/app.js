(() => {
  const $ = (id) => document.getElementById(id);
  let lastGen = 0;
  let allRuns = [];
  let filterState = { kind: "all", query: "" };
  let lastTablesKey = "";
  let gazeboStream = {};
  let gazeboStreamSrc = "";

  const setText = (id, text) => { const el = $(id); if (el) el.textContent = text; };
  const fmt = (n, digits = 1) => (n === null || n === undefined || Number.isNaN(Number(n))) ? "–" : Number(n).toFixed(digits);
  const shortId = (id) => String(id || "").split("/")[0];

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
  }

  function imgWithCache(id, url) {
    const el = $(id);
    if (!el || !url) return;
    if (el.getAttribute("src") !== url) el.setAttribute("src", url);
  }

  function scoreClass(run) {
    if (run.penalty >= 25 || run.score < 20) return "score-bad";
    if (run.penalty > 0 || run.score < 70) return "score-mid";
    return "score-good";
  }

  function configText(r) {
    const parts = [];
    if (r.seed != null) parts.push(`seed ${fmt(r.seed, 0)}`);
    if (r.width != null) parts.push(`${fmt(r.width, 1)} m wide`);
    if (r.curves_density != null) parts.push(`curves ${fmt(r.curves_density, 0)}`);
    if (r.terrain_amplitude != null) parts.push(`terrain ${fmt(r.terrain_amplitude, 0)} m`);
    if (r.sheep_configured != null) parts.push(`${r.sheep_configured} sheep cfg`);
    if (r.dynamic_spectators != null) parts.push(`${fmt(r.dynamic_spectators, 0)} walkers`);
    return parts.join(" · ");
  }

  function contactsHtml(r) {
    const contacts = [];
    if (r.maize_touched) contacts.push(`${r.maize_touched} maize (${r.maize_damaged} damaged)`);
    if (r.other_objects_touched) contacts.push(`${r.other_objects_touched} object`);
    if (r.sheep_touched) contacts.push(`${r.sheep_touched} sheep`);
    if (!contacts.length) return '<span class="chip-sm good">clean</span>';
    const names = (r.touched_maize || []).concat(r.touched_other || []).concat(r.touched_sheep || []).slice(0, 4)
      .map(n => `<span class="chip-sm bad">${escapeHtml(n)}</span>`).join(" ");
    return `<span class="bad">${escapeHtml(contacts.join(", "))}</span><br>${names}`;
  }

  function validationHtml(r) {
    const ok = r.clean;
    const badge = ok ? '<span class="badge-ok">✓ clean</span>' : '<span class="badge-warn">penalized</span>';
    return `<div class="val-card">
      <div class="val-head">
        <div>
          <div class="val-title">${escapeHtml(r.title || "Curated run")}</div>
          <div class="val-id">${escapeHtml(r.id)}</div>
        </div>
        ${badge}
      </div>
      <div class="val-score">${fmt(r.score)} <span>pts</span></div>
      <div class="val-meta">${fmt(r.progress)} / ${fmt(r.track_length, 0)} m · penalty ${fmt(r.penalty, 0)} · ${fmt(r.elapsed)} s</div>
      <div class="val-meta">${escapeHtml(configText(r))} · ${r.contact_count} contacts</div>
      <div class="val-desc">${escapeHtml(r.description || "")}</div>
    </div>`;
  }

  function liveHtml(status) {
    const live = status.live || {};
    const logs = live.logs || [];
    const cards = [];
    if (logs.length) {
      logs.forEach(l => {
        const t = (l.telemetry || []).slice(-1)[0] || {};
        const dbg = t.dbg || {};
        const states = [];
        const rec = Number(dbg.rec || 0) >= 0.5;
        const shw = Number(dbg.shw || 0) >= 0.5;
        const shsw = Number(dbg.shsw || 0) >= 0.5;
        if (rec) states.push('<span class="state rev">REVERSE RECOVERY</span>');
        if (shw) states.push('<span class="state wait">SHEEP WAIT</span>');
        else if (shsw) states.push('<span class="state">sheep noticed</span>');
        if (!states.length) states.push('<span class="state">cruise</span>');
        const metrics = `v ${fmt(t.v, 2)} m/s · ω ${fmt(t.w, 2)} rad/s · dist ${fmt(dbg.dist, 1)} m · c0 ${fmt(dbg.c0, 1)} m · L/R ${fmt(dbg.L, 2)}/${fmt(dbg.R, 2)} m`;
        cards.push(`<div class="live-card">
          <div class="top"><span class="name">${escapeHtml(l.name)}</span><span class="pill">● active</span></div>
          <div class="meta">${escapeHtml(l.time)} · commands ${l.n_cmd}${l.track_length ? ` · track ${l.track_length} m` : ""} · seed ${l.seed ?? "–"}</div>
          <div class="meta" style="margin-top:4px">${states.join(" · ")}</div>
          <div class="meta">${escapeHtml(metrics)}</div>
        </div>`);
      });
    } else {
      cards.push(`<div class="live-card idle">
        <div class="top"><span class="name">No active evaluation log</span><span class="pill" style="color:var(--muted);border-color:var(--border);background:rgba(110,118,129,.12)">idle</span></div>
        <div class="meta">No live evaluation log updated in the last ${live.window_s || 45} s. Start a headless test to see live commands here.</div>
      </div>`);
    }
    const latest = status.latest_log;
    if (latest) {
      const f = latest.final;
      cards.push(`<div class="live-card">
        <div class="top"><span class="name">Latest finished log · ${escapeHtml(latest.name)}</span><span class="pill">curated</span></div>
        <div class="meta">${escapeHtml(latest.time)} · commands ${latest.n_cmd}${latest.track_length ? ` · track ${latest.track_length} m` : ""}${f ? ` · score ${fmt(f.score)} · penalty ${fmt(f.penalty, 0)}` : ""}</div>
        ${latest.collisions && latest.collisions.length ? `<div class="meta">contacts: <span class="warn">${escapeHtml(latest.collisions.slice(0, 4).join(", "))}</span></div>` : '<div class="meta">no contact names logged</div>'}
      </div>`);
    }
    return cards.join("");
  }

  function render(status) {
    lastGen = status.generated_at;
    setText("gen-time", status.generated_label || "");
    const c = status.counts || {};
    const contacts = c.contacts || {};
    const best = status.best_clean_run || status.best_run;
    const latest = status.latest_run;

    setText("c-best", best ? fmt(best.score) : "–");
    if (best) {
      const label = best.title ? `${best.title} · ${best.id}` : best.id;
      setText("c-best-note", `${label} · ${fmt(best.progress)}/${fmt(best.track_length, 0)} m · penalty ${fmt(best.penalty, 0)}`);
    } else {
      setText("c-best-note", "No clean report yet");
    }
    setText("c-latest", latest ? fmt(latest.score) : "–");
    if (latest) {
      setText("c-latest-note", `${latest.id} · ${fmt(latest.progress)}/${fmt(latest.track_length, 0)} m · penalty ${fmt(latest.penalty, 0)} · ${fmt(latest.elapsed)} s`);
    } else {
      setText("c-latest-note", "No reports yet");
    }
    setText("c-clean", `${c.clean_runs ?? 0} / ${c.runs ?? 0}`);
    setText("c-clean-note", `${c.penalized_runs ?? 0} penalized · ${c.curated_runs ?? 0} curated evidence runs`);
    setText("c-contacts", String(contacts.total ?? 0));
    setText("c-contacts-note", `maize ${contacts.maize_touched ?? 0} (damaged ${contacts.maize_damaged ?? 0}) · other ${contacts.other_objects ?? 0} · sheep ${contacts.sheep ?? 0}`);

    const live = status.live || {};
    const liveValue = $("c-live");
    if (liveValue) {
      liveValue.textContent = live.active ? "RUNNING" : "IDLE";
      liveValue.classList.toggle("state-good", !!live.active);
      liveValue.classList.toggle("state-idle", !live.active);
    }
    const liveWindow = live.window_s || 45;
    setText("c-live-note", live.active
      ? `${(live.logs || []).length} live log stream(s) updated < ${liveWindow} s`
      : "no fresh evaluation log detected");

    // live panel
    const liveEl = $("live-status");
    if (liveEl) liveEl.innerHTML = liveHtml(status);
    setText("live-meta", live.active ? "live log streaming" : `idle · ${liveWindow} s freshness window`);

    // validation cards
    const valEl = $("validation-cards");
    if (valEl) {
      const rows = status.validation_runs || [];
      valEl.innerHTML = rows.length ? rows.map(validationHtml).join("")
        : '<div class="live-card idle"><div class="meta">No curated validation reports retained.</div></div>';
    }

    // graphs
    for (const [key, url] of Object.entries(status.graphs || {})) {
      imgWithCache("img-" + key, url);
    }
    if (status.graphs && !status.graphs.lidar) {
      const el = $("img-lidar");
      if (el) el.removeAttribute("src");
    }
    const lidar = status.lidar || {};
    if (lidar.graph) imgWithCache("img-lidar", lidar.graph);
    if (lidar.frame) {
      const fname = String(lidar.frame).split(/[\\/]/).pop();
      setText("lidar-meta", `${fname} · chosen ${fmt(lidar.chosen_heading_deg, 1)}° · clear ${fmt(lidar.chosen_clearance, 2)} m · L/R ${fmt(lidar.left, 2)}/${fmt(lidar.right, 2)} m`);
    } else {
      setText("lidar-meta", "no capture");
    }

    if (status.latest_log) {
      setText("telemetry-log", `${status.latest_log.name} · ${status.latest_log.time} · ${status.latest_log.n_cmd} cmds${status.latest_log.finished ? " · finished" : ""}`);
    }

    // runs table
    allRuns = status.runs || status.recent_runs || [];
    setupTableControls();
    renderTable();

    // animations
    setupAnimations(status);

    gazeboStream = status.gazebo_stream || {};
    updateGazeboStream();

    const errs = status.errors || {};
    const eb = $("error-banner");
    if (eb) {
      const keys = Object.keys(errs);
      if (keys.length) {
        eb.textContent = "Graph build notes: " + keys.map(k => `${k}: ${errs[k]}`).join(" | ");
        eb.classList.remove("hidden");
      } else {
        eb.classList.add("hidden");
      }
    }
    const pill = $("live-pill");
    if (pill) {
      const age = status.generated_at ? Date.now() / 1000 - status.generated_at : 999;
      const fresh = age < 30;
      pill.textContent = !fresh ? "● STALE STATUS"
        : ((status.live && status.live.active) ? "● LIVE · SIM RUNNING" : "● CONNECTED · IDLE");
      pill.classList.toggle("stale", !fresh);
    }
  }

  function updateGazeboStream() {
    const img = $("img-gazebo_stream");
    if (!img) return;
    const empty = $("gazebo-stream-empty");
    const meta = $("gazebo-stream-meta");
    const g = gazeboStream || {};
    const url = g.url || "http://127.0.0.1:8778/stream.mjpg";
    if (g.exists && g.active) {
      if (empty) empty.classList.add("hidden");
      const target = `${url}?t=${g.mtime || Date.now()}`;
      if (gazeboStreamSrc !== target) {
        gazeboStreamSrc = target;
        img.setAttribute("src", target);
      }
      if (meta) meta.textContent = `● LIVE MJPEG · ${g.fps || 10} fps · status ${fmt(g.age_s)} s old`;
    } else {
      if (empty) empty.classList.remove("hidden");
      if (gazeboStreamSrc) {
        gazeboStreamSrc = "";
        img.removeAttribute("src");
      }
      if (meta) meta.textContent = g.exists ? `stream inactive · last status ${fmt(g.age_s)} s old` : "no signal";
    }
  }

  // --------------------------------------------------------------------- //
  // Table filters & search
  // --------------------------------------------------------------------- //
  let tableControlsBound = false;
  function setupTableControls() {
    if (tableControlsBound) return;
    tableControlsBound = true;
    document.querySelectorAll(".filter-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        filterState.kind = btn.dataset.filter || "all";
        renderTable();
      });
    });
    const search = $("run-search");
    if (search) {
      search.addEventListener("input", () => {
        filterState.query = search.value.trim().toLowerCase();
        renderTable();
      });
    }
  }

  function runMatches(r, query) {
    if (!query) return true;
    const hay = [r.id, r.title, r.description, r.end_reason, r.seed, r.width,
      r.touched_maize, r.touched_other, r.touched_sheep, r.time].flat().join(" ").toLowerCase();
    return hay.includes(query);
  }

  function renderTable() {
    const tbody = $("run-table");
    if (!tbody) return;
    const sorted = allRuns.slice().sort((a, b) => String(b.time).localeCompare(String(a.time)));
    const filtered = sorted.filter(r => {
      if (filterState.kind === "clean" && !r.clean) return false;
      if (filterState.kind === "penalized" && r.clean) return false;
      if (filterState.kind === "curated" && !r.curated) return false;
      return runMatches(r, filterState.query);
    });
    setText("table-count", `${filtered.length} / ${sorted.length} reports`);
    const wrap = tbody.closest(".table-wrap");
    const scrollTop = wrap ? wrap.scrollTop : 0;
    const rows = filtered.map(r => {
      const cfg = configText(r);
      const titleAttr = r.title ? `${r.title} — ` : "";
      return `<tr class="${r.curated ? "row-curated" : ""} ${r.clean ? "" : "row-pen"}">
        <td class="run">${escapeHtml(shortId(r.id))}${r.curated ? ' <span class="chip-sm good">curated</span>' : ""}<div class="muted">${escapeHtml(titleAttr)}${escapeHtml(r.time)}</div></td>
        <td class="num ${scoreClass(r)}">${fmt(r.score)}</td>
        <td class="num">${fmt(r.progress)} / ${fmt(r.track_length, 0)} m<div class="muted">${escapeHtml(r.end_reason)}</div></td>
        <td class="num">${fmt(r.penalty, 0)}</td>
        <td class="num">${fmt(r.avg_speed, 2)} m/s</td>
        <td class="num">${fmt(r.elapsed)} s<div class="muted">limit ${fmt(r.time_limit, 0)} s</div></td>
        <td>${contactsHtml(r)}</td>
        <td><span class="muted">${escapeHtml(cfg)}</span></td>
      </tr>`;
    }).join("");
    tbody.innerHTML = rows || '<tr><td colspan="8" class="muted">No reports match the current filter.</td></tr>';
    if (wrap) wrap.scrollTop = scrollTop;
  }

  // --------------------------------------------------------------------- //
  // Animated trajectory replay
  // --------------------------------------------------------------------- //
  const anim = {
    runs: [], idx: 0, pos: 0, playing: true, speed: 1,
    lastTs: 0, raf: null, signature: "", boundControls: false,
    STEP_MS: 35, cache: null,
  };

  function setupAnimControls() {
    if (anim.boundControls) return;
    anim.boundControls = true;
    const speed = $("animation-speed");
    if (speed) {
      anim.speed = parseFloat(speed.value) || 1;
      speed.addEventListener("change", () => {
        anim.speed = parseFloat(speed.value) || 1;
      });
    }
    const sel = $("animation-select");
    if (sel) sel.addEventListener("change", () => {
      anim.idx = parseInt(sel.value, 10) || 0;
      anim.pos = 0;
      anim.cache = null;
      drawAnim();
    });
    const toggle = $("animation-toggle");
    if (toggle) toggle.addEventListener("click", () => {
      anim.playing = !anim.playing;
      toggle.textContent = anim.playing ? "Pause" : "Play";
    });
    const reset = $("animation-reset");
    if (reset) reset.addEventListener("click", () => {
      anim.pos = 0;
      anim.playing = true;
      if (toggle) toggle.textContent = "Pause";
    });
  }

  function setupAnimations(status) {
    setupAnimControls();
    const list = (status.animations || []).filter(a => a && a.points && a.points.length);
    const prevName = anim.runs[anim.idx] ? anim.runs[anim.idx].name : null;
    const signature = list.map(a => `${a.name}:${a.points.length}`).join("|");
    if (!list.length) {
      anim.runs = [];
      anim.signature = "";
      anim.cache = null;
      drawAnim();
      const meta = $("animation-meta");
      if (meta) meta.textContent = "no logs";
      return;
    }
    const sel = $("animation-select");
    const optionsChanged = signature !== anim.signature;
    if (optionsChanged) {
      anim.signature = signature;
      anim.runs = list;
      anim.cache = null;
      const keep = prevName ? list.findIndex(a => a.name === prevName) : -1;
      anim.idx = keep >= 0 ? keep : 0;
      if (sel) {
        sel.innerHTML = list.map((a, i) => {
          const sc = a.score != null ? ` · score ${fmt(a.score)}` : "";
          const pen = a.penalty > 0 ? ` · -${fmt(a.penalty, 0)}` : "";
          return `<option value="${i}">${escapeHtml(a.name + sc + pen)}</option>`;
        }).join("");
        sel.value = String(anim.idx);
      }
      if (keep < 0) anim.pos = 0;
    } else {
      // Keep playback position stable across refreshes if selected name still valid.
      anim.runs = list;
      if (sel && parseInt(sel.value, 10) !== anim.idx) anim.idx = parseInt(sel.value, 10) || 0;
      anim.idx = Math.min(anim.idx, list.length - 1);
    }
    const meta = $("animation-meta");
    const cur = anim.runs[anim.idx];
    if (meta && cur) {
      const score = cur.score != null ? ` · score ${fmt(cur.score)}` : "";
      meta.textContent = `${cur.name} · ${cur.time}${score}`;
    }
    drawAnim();
    if (!anim.raf) {
      anim.raf = requestAnimationFrame(animTick);
    }
  }

  function speedColor(v) {
    if (v < -0.05) return "#f85149";
    if (v < 0.35) return "#e3b341";
    if (v < 1.45) return "#58a6ff";
    if (v < 2.25) return "#2dd4bf";
    return "#3fb950";
  }

  function worldBounds(points) {
    let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
    for (const p of points) {
      if (p[0] < minx) minx = p[0]; if (p[0] > maxx) maxx = p[0];
      if (p[1] < miny) miny = p[1]; if (p[1] > maxy) maxy = p[1];
    }
    const pad = 2.0;
    minx -= pad; maxx += pad; miny -= pad; maxy += pad;
    if (maxx - minx < 4) { const c = (minx + maxx) / 2; minx = c - 2; maxx = c + 2; }
    if (maxy - miny < 4) { const c = (miny + maxy) / 2; miny = c - 2; maxy = c + 2; }
    return { minx, maxx, miny, maxy };
  }

  function getAnimCache(cur) {
    const canvas = $("run-canvas");
    if (!canvas || !cur || !cur.points || !cur.points.length) return null;
    const key = `${cur.name}|${cur.time}|${cur.points.length}|${cur.points[0][0]}|${cur.points[0][1]}`;
    if (anim.cache && anim.cache.key === key) return anim.cache;
    const W = canvas.width, H = canvas.height;
    const pts = cur.points;
    const b = worldBounds(pts);
    const margin = 48;
    const scale = Math.min((W - 2 * margin) / (b.maxx - b.minx), (H - 2 * margin) / (b.maxy - b.miny));
    const ox = (W - (b.maxx - b.minx) * scale) / 2;
    const oy = (H - (b.maxy - b.miny) * scale) / 2;
    const sx = x => ox + (x - b.minx) * scale;
    const sy = y => H - oy - (y - b.miny) * scale;

    const layer = document.createElement("canvas");
    layer.width = W; layer.height = H;
    const lctx = layer.getContext("2d");
    lctx.fillStyle = "#0d1117";
    lctx.fillRect(0, 0, W, H);
    lctx.lineWidth = 1;
    lctx.strokeStyle = "rgba(48, 54, 61, 0.55)";
    const grid = 5;
    const gx0 = Math.floor(b.minx / grid) * grid, gx1 = Math.ceil(b.maxx / grid) * grid;
    const gy0 = Math.floor(b.miny / grid) * grid, gy1 = Math.ceil(b.maxy / grid) * grid;
    for (let x = gx0; x <= gx1; x += grid) {
      lctx.beginPath(); lctx.moveTo(sx(x), 0); lctx.lineTo(sx(x), H); lctx.stroke();
    }
    for (let y = gy0; y <= gy1; y += grid) {
      lctx.beginPath(); lctx.moveTo(0, sy(y)); lctx.lineTo(W, sy(y)); lctx.stroke();
    }

    lctx.strokeStyle = "rgba(139, 148, 158, 0.30)";
    lctx.lineWidth = 1.3;
    lctx.beginPath();
    pts.forEach((p, i) => {
      const X = sx(p[0]), Y = sy(p[1]);
      if (i === 0) lctx.moveTo(X, Y); else lctx.lineTo(X, Y);
    });
    lctx.stroke();

    let prevFlags = 0;
    pts.forEach(p => {
      const f = p[5] | 0;
      const X = sx(p[0]), Y = sy(p[1]);
      const onset = bit => (f & bit) && !(prevFlags & bit);
      if (onset(2)) {
        lctx.strokeStyle = "#f85149"; lctx.lineWidth = 1.6;
        lctx.beginPath(); lctx.moveTo(X - 6, Y - 6); lctx.lineTo(X + 6, Y + 6);
        lctx.moveTo(X - 6, Y + 6); lctx.lineTo(X + 6, Y - 6); lctx.stroke();
      }
      if (onset(1)) {
        lctx.strokeStyle = "#2dd4bf"; lctx.lineWidth = 1.6;
        lctx.beginPath(); lctx.arc(X, Y, 6, 0, Math.PI * 2); lctx.stroke();
      }
      if (onset(4)) {
        lctx.strokeStyle = "#58a6ff"; lctx.lineWidth = 1.4;
        lctx.beginPath(); lctx.arc(X, Y, 5, 0, Math.PI * 2); lctx.stroke();
      }
      prevFlags = f;
    });

    const p0 = pts[0], pN = pts[pts.length - 1];
    lctx.fillStyle = "#3fb950";
    lctx.beginPath();
    lctx.moveTo(sx(p0[0]), sy(p0[1]) - 8);
    lctx.lineTo(sx(p0[0]) - 7, sy(p0[1]) + 6);
    lctx.lineTo(sx(p0[0]) + 7, sy(p0[1]) + 6);
    lctx.closePath();
    lctx.fill();
    lctx.fillStyle = "#f97316";
    lctx.beginPath();
    lctx.arc(sx(pN[0]), sy(pN[1]), 5, 0, Math.PI * 2);
    lctx.fill();

    const screenPts = pts.map(p => [sx(p[0]), sy(p[1])]);
    anim.cache = { key, layer, screenPts, W, H };
    return anim.cache;
  }

  function drawAnim() {
    const canvas = $("run-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const cur = anim.runs[anim.idx];
    const cache = getAnimCache(cur);
    if (!cur || !cache) {
      ctx.fillStyle = "#0d1117";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#8b949e";
      ctx.font = "16px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No trajectory animation data", canvas.width / 2, canvas.height / 2);
      return;
    }
    const W = cache.W, H = cache.H;
    const pts = cur.points;
    const sp = cache.screenPts;
    ctx.drawImage(cache.layer, 0, 0);

    // traversed trail colored by speed
    const pos = Math.max(0, Math.min(anim.pos, pts.length - 1));
    const idx = Math.floor(pos);
    const frac = pos - idx;
    ctx.lineWidth = 3.2;
    ctx.lineCap = "round";
    for (let i = 0; i < idx; i++) {
      const c = pts[i + 1];
      ctx.strokeStyle = speedColor(c[3]);
      ctx.beginPath();
      ctx.moveTo(sp[i][0], sp[i][1]);
      ctx.lineTo(sp[i + 1][0], sp[i + 1][1]);
      ctx.stroke();
    }
    if (idx < pts.length - 1) {
      const aS = sp[idx], cS = sp[idx + 1];
      ctx.strokeStyle = speedColor(pts[idx + 1][3]);
      ctx.beginPath();
      ctx.moveTo(aS[0], aS[1]);
      ctx.lineTo(aS[0] + (cS[0] - aS[0]) * frac, aS[1] + (cS[1] - aS[1]) * frac);
      ctx.stroke();
    }

    // robot marker at interpolated pose
    const a = pts[idx];
    const c = pts[Math.min(idx + 1, pts.length - 1)];
    const aS = sp[idx], cS = sp[Math.min(idx + 1, pts.length - 1)];
    let yawA = a[2] || 0, yawC = c[2] || 0;
    let dyaw = yawC - yawA;
    while (dyaw > Math.PI) dyaw -= 2 * Math.PI;
    while (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    const yaw = yawA + dyaw * frac;
    const X = aS[0] + (cS[0] - aS[0]) * frac;
    const Y = aS[1] + (cS[1] - aS[1]) * frac;
    const dx = Math.cos(yaw), dy = -Math.sin(yaw);
    const px = -dy, py = dx;
    const tip = 15, side = 9, wing = 8;
    ctx.fillStyle = "#e6edf3";
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(X + dx * tip, Y + dy * tip);
    ctx.lineTo(X - dx * side + px * wing, Y - dy * side + py * wing);
    ctx.lineTo(X - dx * side - px * wing, Y - dy * side - py * wing);
    ctx.closePath();
    ctx.fill(); ctx.stroke();
    // heading ray
    ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X + dx * 34, Y + dy * 34); ctx.stroke();

    // HUD panel
    const flags = a[5] | 0;
    const stateLabel = (flags & 2) ? "REVERSE RECOVERY" : ((flags & 1) ? "SHEEP WAIT" : ((flags & 4) ? "sheep noticed" : "cruise"));
    const stateColor = (flags & 2) ? "#f85149" : ((flags & 1) ? "#bc8cff" : "#2dd4bf");
    ctx.fillStyle = "rgba(13, 17, 23, 0.88)";
    roundRect(ctx, 16, 14, 385, 104, 10); ctx.fill();
    ctx.strokeStyle = "rgba(48, 54, 61, 0.9)"; ctx.lineWidth = 1; roundRect(ctx, 16, 14, 385, 104, 10); ctx.stroke();
    ctx.textAlign = "left";
    ctx.fillStyle = "#e6edf3";
    ctx.font = "bold 14px Segoe UI, sans-serif";
    ctx.fillText(cur.name, 28, 36);
    ctx.font = "11.5px ui-monospace, Consolas, monospace";
    ctx.fillStyle = "#8b949e";
    const scoreTxt = cur.score != null ? `  score ${cur.score.toFixed(1)} · penalty ${(cur.penalty || 0).toFixed(0)}` : "";
    ctx.fillText(`${cur.time}${scoreTxt}`, 28, 54);
    ctx.fillStyle = stateColor;
    ctx.fillText(stateLabel, 28, 71);
    ctx.fillStyle = "#e6edf3";
    const v = c[3] || 0, w = c[4] || 0;
    ctx.fillText(`v ${v.toFixed(2)} m/s · ω ${w.toFixed(2)} rad/s · dist ${a[9].toFixed(1)} m`, 28, 88);
    ctx.fillStyle = "#8b949e";
    ctx.fillText(`c0 ${a[6].toFixed(1)} m · L ${a[7].toFixed(1)} m · R ${a[8].toFixed(1)} m`, 28, 105);

    // progress bar
    const progress = pts.length > 1 ? pos / (pts.length - 1) : 0;
    ctx.fillStyle = "rgba(48, 54, 61, 0.9)";
    ctx.fillRect(16, H - 20, W - 32, 5);
    ctx.fillStyle = "#2dd4bf";
    ctx.fillRect(16, H - 20, (W - 32) * progress, 5);
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function updateAnimDom() {
    const cur = anim.runs[anim.idx];
    const el = $("animation-progress");
    if (!cur || !el) return;
    const pts = cur.points;
    const pos = Math.max(0, Math.min(anim.pos, pts.length - 1));
    const idx = Math.floor(pos);
    const p = pts[idx];
    const flags = p[5] | 0;
    const state = (flags & 2) ? " · REVERSE" : ((flags & 1) ? " · SHEEP WAIT" : ((flags & 4) ? " · SHEEP NOTICED" : ""));
    const pct = pts.length > 1 ? Math.round(100 * pos / (pts.length - 1)) : 0;
    el.textContent = `${pct}% · dist ${p[9].toFixed(1)} / ${cur.track_length != null ? cur.track_length.toFixed(0) : "–"} m · v ${p[3].toFixed(2)} m/s · c0 ${p[6].toFixed(1)} m${state}`;
  }

  function animTick(ts) {
    if (!anim.lastTs) anim.lastTs = ts;
    const dt = Math.min(0.1, Math.max(0, (ts - anim.lastTs) / 1000));
    anim.lastTs = ts;
    const cur = anim.runs[anim.idx];
    if (cur) {
      const n = cur.points.length;
      if (anim.playing && n > 1) {
        anim.pos += dt * anim.speed * (1000 / anim.STEP_MS);
        if (anim.pos >= n - 1) {
          // loop smoothly; brief reset at end
          anim.pos = anim.pos % (n - 1);
        }
      }
      drawAnim();
      updateAnimDom();
    }
    anim.raf = requestAnimationFrame(animTick);
  }

  // --------------------------------------------------------------------- //
  // Refresh loop
  // --------------------------------------------------------------------- //
  async function refresh() {
    try {
      const res = await fetch("status.json?_=" + Date.now(), { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const status = await res.json();
      render(status);
    } catch (err) {
      const pill = $("live-pill");
      if (pill) {
        pill.textContent = "● REFRESH WAITING";
        pill.classList.add("stale");
      }
      const eb = $("error-banner");
      if (eb) {
        eb.textContent = "Dashboard fetch failed: " + String(err);
        eb.classList.remove("hidden");
      }
    }
  }

  refresh();
  setInterval(refresh, 5000);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refresh();
  });
  window.__acornDashboard = { refresh, getLastGen: () => lastGen };
})();
