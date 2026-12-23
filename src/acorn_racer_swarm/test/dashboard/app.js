(() => {
  const $ = (id) => document.getElementById(id);
  const SET_KEYS = ["dev", "control", "validation", "other"];
  const SET_TITLES = {
    dev: "Dev set",
    control: "Control set",
    validation: "Validation set (12-run matrix)",
    other: "Ad-hoc / practice runs (no suite)",
  };
  const GRAPH_TITLES = {
    leaderboard_swarm: "Leaderboard — swarm (best runs)",
    leaderboard_template: "Leaderboard — template (best runs)",
    progress_scatter_swarm: "Throughput — swarm (progress vs elapsed)",
    progress_scatter_template: "Throughput — template (progress vs elapsed)",
    penalties_swarm: "Penalties — swarm",
    penalties_template: "Penalties — template",
    trajectories: "Trajectory progress — all series",
    telemetry: "Telemetry — latest swarm run",
    lidar: "LiDAR — chosen frame",
  };

  let lastGen = 0;
  let lastStatus = null;
  let allRuns = [];
  let filterState = { tag: "all", set: "all", result: "all", query: "" };
  let streamSrc = "";
  let tableControlsBound = false;
  const graphEls = {};

  const fmt = (n, digits = 1) => (n === null || n === undefined || Number.isNaN(Number(n))) ? "–" : Number(n).toFixed(digits);
  const shortId = (id) => String(id || "").split("/")[0];
  const mean = (xs) => {
    const v = xs.filter(x => x !== null && x !== undefined && !Number.isNaN(x));
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
  };

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
  }

  const chip = (text, cls = "") => `<span class="chip ${cls}">${escapeHtml(text)}</span>`;
  const tagChip = (tag) => chip(tag, `tag ${tag === "template" ? "tag-template" : "tag-swarm"}`);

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

  // --------------------------------------------------------------------- //
  // Header: baseline chips (dynamic — read from code + git, never static)
  // --------------------------------------------------------------------- //
  function renderBaseline(st) {
    const b = st.baseline || {};
    $("baseline-chips").innerHTML = [
      chip(`commit ${b.commit || "–"} · ${b.commit_date || "–"}`, "chip-commit"),
      chip(`vmax ${fmt(b.max_speed)} m/s`),
      chip(b.tests || `${b.tests_count ?? "–"} tests`),
      chip(`template @ ${b.template_commit || "–"}`),
      chip("baseline read live from code + git", "chip-soft"),
    ].join("");
  }

  // --------------------------------------------------------------------- //
  // KPI cards (strictly per controller)
  // --------------------------------------------------------------------- //
  function kpiCard(tag, st) {
    const counts = st.counts || {};
    const byCtrl = counts.runs_by_controller || {};
    const total = byCtrl[tag] ?? 0;
    const runs = (st.runs || []).filter(r => r.tag === tag);
    const clean = runs.filter(r => r.clean).length;
    const penalized = runs.length - clean;
    const meanScore = mean(runs.map(r => r.score));
    const contacts = (counts.contacts || {})[tag] || {};
    const best = (st.best_run || {})[tag];
    const bestClean = (st.best_clean_run || {})[tag];
    const latest = (st.latest_run || {})[tag];
    const note = (r, extra) => r
      ? `${escapeHtml(shortId(r.id))}${r.set ? ` · ${escapeHtml(r.set)}` : ""}${extra ? ` · ${escapeHtml(extra)}` : ""}`
      : "–";
    const ssTxt = latest && latest.standstill_s != null ? `standstill ${fmt(latest.standstill_s)} s` : "standstill –";
    const ctrNote = total
      ? `maize ${contacts.maize_touched ?? 0} (${contacts.maize_damaged ?? 0} damaged) · other ${contacts.other_objects ?? 0} · sheep ${contacts.sheep ?? 0}`
      : "no runs";
    return `<div class="kpi-card ${tag === "template" ? "tag-template" : "tag-swarm"}">
      <div class="kpi-title">${tag.toUpperCase()} <span class="muted">acorn_racer_${tag}</span></div>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">runs</div><div class="kpi-value">${total}</div>
          <div class="kpi-note">clean ${clean} · penalized ${penalized}</div></div>
        <div class="kpi"><div class="kpi-label">best</div><div class="kpi-value ${best ? scoreClass(best) : ""}">${best ? fmt(best.score) : "–"}</div>
          <div class="kpi-note">${note(best)}</div></div>
        <div class="kpi"><div class="kpi-label">best clean</div><div class="kpi-value">${bestClean ? fmt(bestClean.score) : "–"}</div>
          <div class="kpi-note">${note(bestClean)}</div></div>
        <div class="kpi"><div class="kpi-label">latest</div><div class="kpi-value">${latest ? fmt(latest.score) : "–"}</div>
          <div class="kpi-note">${note(latest, latest ? ssTxt : "")}</div></div>
        <div class="kpi"><div class="kpi-label">mean score</div><div class="kpi-value">${fmt(meanScore)}</div>
          <div class="kpi-note">n=${runs.length} (own runs only)</div></div>
        <div class="kpi"><div class="kpi-label">contacts</div><div class="kpi-value">${total ? (contacts.total ?? 0) : "–"}</div>
          <div class="kpi-note">${escapeHtml(ctrNote)}</div></div>
      </div>
    </div>`;
  }

  function renderKPIs(st) {
    $("kpi-cards").innerHTML = kpiCard("swarm", st) + kpiCard("template", st);
  }

  // --------------------------------------------------------------------- //
  // Live: the exact single currently-weighted run + spectator stream card
  // --------------------------------------------------------------------- //
  function liveRunCard(st) {
    const live = st.live || {};
    const wr = live.weighted_run;
    if (!wr) {
      return `<div class="live-card idle">
        <div class="top"><span class="name">No weighted run in progress</span><span class="pill idle">idle</span></div>
        <div class="meta">The runner writes <code>live_status.json</code> per series while an attempt is being
          scored; a run appears here while fresh (&lt; ${live.window_s ?? 45} s window).</div>
      </div>`;
    }
    let elapsed = "–";
    if (wr.started_at) {
      const t = Date.parse(wr.started_at);
      if (!Number.isNaN(t)) elapsed = Math.max(0, Math.round((Date.now() - t) / 1000)) + " s";
    }
    return `<div class="live-card running">
      <div class="top"><span class="name">${escapeHtml(wr.label || wr.series || "weighted run")}</span><span class="pill run">● weighted now</span></div>
      <div class="meta">run ${wr.run ?? "–"}/${wr.total ?? "–"} · ${tagChip(wr.tag)} @ ${escapeHtml(wr.commit_ref || "–")} · attempt ${wr.attempt ?? "–"}${wr.max_attempts ? `/${wr.max_attempts}` : ""}</div>
      <div class="meta">seed ${wr.seed ?? "–"} · ${fmt(wr.track_length, 0)} m track · ${fmt(wr.track_width, 1)} m wide · limit ${fmt(wr.time_limit, 0)} s</div>
      <div class="meta">container ${escapeHtml(wr.container || "–")} · started ${escapeHtml(wr.started_at || "–")} · elapsed ${elapsed}</div>
      <div class="meta muted">series ${escapeHtml(wr.series || "")}</div>
    </div>`;
  }

  function streamCard(g) {
    const state = g.state || "idle";
    const cls = state === "live" ? "run" : (state === "stale" ? "warn" : "idle");
    const meta = [];
    if (g.age_s != null) meta.push(`frames ${fmt(g.age_s, 0)} s old`);
    if (g.frames != null) meta.push(`${g.frames} frames`);
    if (g.fps != null) meta.push(`${fmt(g.fps, 1)} fps`);
    meta.push(`stream knob ${g.knob === "off" ? "OFF" : "on"}`);
    return `<div class="live-card stream-card">
      <div class="top"><span class="name">Gazebo MJPEG (read-only spectator)</span><span class="pill ${cls}">${escapeHtml(state)}</span></div>
      <div class="meta">${escapeHtml(meta.join(" · "))}</div>
      <div class="meta muted">${escapeHtml(g.note || "")}</div>
      <div class="stream-img-wrap">
        <img id="mjpeg-img" alt="Gazebo spectator stream (multipart MJPEG)" draggable="false">
        <div id="mjpeg-empty" class="stream-empty">no signal — start a headless evaluation and run
          <code>live_gazebo.sh</code> (host-side spectator, attaches to the running container)</div>
      </div>
      <div class="meta muted">${escapeHtml(g.url || "")} · snapshot ${escapeHtml(g.snapshot || "")}</div>
    </div>`;
  }

  function renderLive(st) {
    $("live-body").innerHTML = liveRunCard(st) + streamCard(st.gazebo_stream || {});
    // The <img> points at /stream.mjpg only while frames are live/stale and
    // the server-side test knob is on; otherwise the placeholder stays.
    const g = st.gazebo_stream || {};
    const want = (g.knob === "on" && (g.state === "live" || g.state === "stale"))
      ? "/stream.mjpg?v=" + Math.floor((st.generated_at || 0) / 10)
      : "";
    const img = $("mjpeg-img");
    const empty = $("mjpeg-empty");
    if (img) {
      if (want && want !== streamSrc) {
        streamSrc = want;
        img.setAttribute("src", want);
        if (empty) empty.classList.add("hidden");
      } else if (!want && streamSrc) {
        streamSrc = "";
        img.removeAttribute("src");
        if (empty) empty.classList.remove("hidden");
      }
    }
  }

  // --------------------------------------------------------------------- //
  // Suite sections: dev / control / validation / other
  // --------------------------------------------------------------------- //
  function seriesCardHtml(s) {
    const done = s.done ?? 0;
    const expected = s.expected ?? s.log_total ?? null;
    const pct = expected ? Math.min(100, Math.max(0, Math.round(100 * done / expected))) : 0;
    const labels = {};
    (s.runs || []).forEach(r => { if (r.label) labels[r.run_index] = r.label; });
    const labelChips = Object.entries(labels).sort((a, b) => a[0] - b[0]).slice(0, 40)
      .map(([i, l]) => `<span class="chip-sm" title="run ${i}">${escapeHtml(l)}</span>`).join(" ");
    let attemptsHtml = "";
    if (s.n_attempts) {
      const rows = (s.attempts || []).map(a => `
        <div class="attempt">
          <div>run ${a.run ?? "?"}${a.label ? ` <span class="muted">(${escapeHtml(a.label)})</span>` : ""} · attempt ${a.attempt ?? "?"} ·
            <span class="bad">${escapeHtml(a.reason || "failed")}</span> · exit ${a.exit_code ?? "–"} · ${fmt(a.elapsed_s, 0)} s · ${escapeHtml(a.ts || "")}</div>
          ${a.container ? `<div class="muted">${escapeHtml(a.container)}</div>` : ""}
          ${a.reclassified_legacy ? `<div class="muted">legacy record reclassified from <code>${escapeHtml(a.reason_original || "?")}</code> (Gazebo server died)</div>` : ""}
          ${a.source ? `<div class="muted">source: ${escapeHtml(a.source)}</div>` : ""}
          ${a.crash ? `<div class="muted">crash: t=${a.crash.crash_elapsed_s == null ? "-" : fmt(a.crash.crash_elapsed_s, 2)} s · progress=${a.crash.crash_progress_m == null ? "-" : fmt(a.crash.crash_progress_m, 1) + " m"} · score=${a.crash.crash_score == null ? "-" : fmt(a.crash.crash_score, 2)} · maize-touch-before=${a.crash.crash_after_maize_touch ? "yes (" + escapeHtml(a.crash.crash_maize_touched || "?") + ")" : "no"}</div>` : ""}
          ${a.log_path ? `<div class="muted">full log: ${escapeHtml(a.log_path)}</div>` : ""}
          ${a.log_tail ? `<details><summary>log tail</summary><pre>${escapeHtml(a.log_tail)}</pre></details>` : ""}
        </div>`).join("");
      attemptsHtml = `<details class="attempts">
        <summary><span class="bad">${s.n_attempts} failed attempt${s.n_attempts > 1 ? "s" : ""}</span> — shown, excluded from means</summary>
        ${rows}</details>`;
    }
    const live = s.live || {};
    let liveHtml = "";
    if (live.status === "running") {
      const age = live._mtime ? Math.max(0, Math.round(Date.now() / 1000 - live._mtime)) : null;
      liveHtml = `<div class="live-badge">● runner active · run ${live.run ?? "–"}/${live.total ?? "–"}${age != null ? ` · updated ${age}s ago` : ""}</div>`;
    }
    const logOnly = done === 0 && (s.log_total || 0) >= 1
      ? `<div class="note">log only — report dir not retained (log has ${s.log_total} runs)</div>`
      : "";
    return `<div class="series-card ${s.tag === "template" ? "tag-template" : "tag-swarm"}">
      <div class="series-head">
        <span class="series-name">${escapeHtml(s.name)}</span>
        ${tagChip(s.tag)}
        <span class="chip commit" title="${escapeHtml(s.commit_note || "controller commit")}">${escapeHtml(s.commit_ref || "–")}</span>
      </div>
      <div class="progress"><div class="progress-fill" style="width:${pct}%"></div></div>
      <div class="series-meta"><span class="bignum">${escapeHtml(s.progress || (done + " run(s)"))}</span> · ${escapeHtml(s.set || "no suite")} · updated ${escapeHtml(new Date((s.mtime || 0) * 1000).toLocaleString())}</div>
      ${labelChips ? `<div class="label-chips">${labelChips}</div>` : ""}
      ${liveHtml}${attemptsHtml}${logOnly}
    </div>`;
  }

  function repeatScores(d) {
    const reps = d.repeats || [];
    if (reps.length) {
      return reps.map(r => `${r.repeat || ("r" + r.run_index)} ${fmt(r.score)}`).join(" / ");
    }
    const scores = (d.scores || []).filter(v => v != null);
    return scores.length ? scores.map(v => fmt(v)).join(" / ") : "—";
  }

  function penaltyCell(d) {
    const pens = (d.penalties || []).filter(v => v != null);
    if (!pens.length) return "—";
    const sum = pens.reduce((a, b) => a + b, 0);
    return `${fmt(d.mean_penalty, 1)} avg (${fmt(sum, 1)} total; ${pens.map(v => fmt(v, 1)).join("/")})`;
  }

  function cmpRow(base, e) {
    const t = e.template || {};
    const sw = e.swarm || {};
    const runsOf = (d) => (d.runs || []).reduce((a, b) => a + b, 0);
    const d = e.delta_score;
    const dCls = d == null ? "" : (d > 0 ? "delta-pos" : (d < 0 ? "delta-neg" : ""));
    return `<tr>
      <td>${escapeHtml(base)}</td>
      <td class="num">${runsOf(t) || "—"}<div class="muted">${repeatScores(t)}</div></td>
      <td class="num">${fmt(t.mean_score)}</td>
      <td class="num">${penaltyCell(t)}</td>
      <td class="num">${t.mean_standstill_s == null ? "—" : fmt(t.mean_standstill_s) + " s"}</td>
      <td class="num">${runsOf(sw) || "—"}<div class="muted">${repeatScores(sw)}</div></td>
      <td class="num">${fmt(sw.mean_score)}</td>
      <td class="num">${penaltyCell(sw)}</td>
      <td class="num">${sw.mean_standstill_s == null ? "—" : fmt(sw.mean_standstill_s) + " s"}</td>
      <td class="num ${dCls}">${d == null ? "—" : (d > 0 ? "+" : "") + fmt(d, 2)}</td>
      <td class="num">${t.crash_attempts ?? 0}${t.sheep_contacts ? ` <span class="muted">sh ${t.sheep_contacts}</span>` : ""}</td>
      <td class="num">${sw.crash_attempts ?? 0}${sw.sheep_contacts ? ` <span class="muted">sh ${sw.sheep_contacts}</span>` : ""}</td>
    </tr>`;
  }

  function renderSet(key, st) {
    const root = $("set-" + key);
    const body = root && root.querySelector(".set-body");
    if (!body) return;
    const set = (st.sets || {})[key];
    if (!set) { body.innerHTML = ""; return; }
    const series = set.series || {};
    const nSeries = Object.keys(series).length;
    let html = `<div class="set-head">
      <h3>${escapeHtml(set.title || SET_TITLES[key] || key)}</h3>
      <span class="muted">${set.config_file ? escapeHtml(set.config_file) + " · " : ""}${set.expected ? `expected ${set.expected} runs · ` : ""}${nSeries} series</span>
    </div>
    <div class="series-grid">${Object.values(series).map(seriesCardHtml).join("") || '<div class="muted">no series</div>'}</div>`;
    const cmp = set.compare || {};
    const bases = Object.keys(cmp);
    if (bases.length) {
      html += `<h4 class="cmp-head">Track comparison <span class="hsub">template vs swarm per track · means over valid runs · Δ = swarm − template · "–" when one side has no runs</span></h4>
      <div class="table-wrap"><table class="cmp-table">
        <thead><tr><th>track</th><th class="num">tmpl runs / repeats</th><th class="num">tmpl mean</th><th class="num">tmpl penalty</th><th class="num">tmpl standstill</th><th class="num">swarm runs / repeats</th><th class="num">swarm mean</th><th class="num">swarm penalty</th><th class="num">swarm standstill</th><th class="num">Δ score</th><th class="num">tmpl crash / sh</th><th class="num">swarm crash / sh</th></tr></thead>
        <tbody>${bases.map(b => cmpRow(b, cmp[b])).join("")}</tbody>
      </table></div>`;
    }
    if ((set.missing_historical || []).length) {
      html += `<div class="note warn">Historical series unavailable — report dirs were removed before retention started (kept as a note, never re-scanned):
        ${set.missing_historical.map(m => `<span class="chip">${escapeHtml(m.name)}</span> <span class="muted">${escapeHtml(m.note || "")}</span>`).join(" · ")}
      </div>`;
    }
    body.innerHTML = html;
  }

  // --------------------------------------------------------------------- //
  // Graphs
  // --------------------------------------------------------------------- //
  function renderGraphs(st) {
    const grid = $("graph-grid");
    if (!grid) return;
    const graphs = Object.assign({}, st.graphs || {});
    if (st.lidar && st.lidar.graph) graphs.lidar = st.lidar.graph;
    const seen = new Set(Object.keys(graphs));
    for (const [key, entry] of Object.entries(graphEls)) {
      if (!seen.has(key)) {
        entry.fig.remove();
        delete graphEls[key];
      }
    }
    for (const [key, url] of Object.entries(graphs)) {
      let entry = graphEls[key];
      if (!entry) {
        const fig = document.createElement("figure");
        fig.className = "graph";
        fig.innerHTML = `<figcaption>${escapeHtml(GRAPH_TITLES[key] || key)}</figcaption><img alt="${escapeHtml(key)}" draggable="false">`;
        grid.appendChild(fig);
        entry = { fig, img: fig.querySelector("img") };
        graphEls[key] = entry;
      }
      if (entry.img.getAttribute("src") !== url) entry.img.setAttribute("src", url);
    }
    const t = st.telemetry;
    $("graph-telemetry-meta").textContent = t
      ? `telemetry: ${escapeHtml(t.name)}/run${t.run_index} · ${escapeHtml(t.time)} · ${t.n_cmd} cmds${t.finished ? " · finished" : ""} · ${escapeHtml(t.controller || "")}`
      : "";
  }

  // --------------------------------------------------------------------- //
  // Runs table: controller / set / standstill columns + filters
  // --------------------------------------------------------------------- //
  function setupRunFilters() {
    if (tableControlsBound) return;
    tableControlsBound = true;
    const fill = (sel, pairs) => {
      sel.innerHTML = pairs.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
      sel.addEventListener("change", () => {
        filterState[sel.id.replace("filter-", "")] = sel.value;
        renderTable();
      });
    };
    fill($("filter-tag"), [["all", "all controllers"], ["swarm", "swarm"], ["template", "template"]]);
    fill($("filter-set"), [["all", "all sets"], ["dev", "dev"], ["control", "control"], ["validation", "validation"], ["other", "ad-hoc / other"]]);
    fill($("filter-result"), [["all", "all results"], ["clean", "clean only"], ["penalized", "penalized only"]]);
    $("run-search").addEventListener("input", (e) => {
      filterState.query = e.target.value.trim().toLowerCase();
      renderTable();
    });
  }

  function rowHtml(r) {
    const ss = r.standstill_s == null ? "–" : `${fmt(r.standstill_s)} s`;
    return `<tr class="${r.clean ? "" : "row-pen"}">
      <td class="run"><div>${escapeHtml(shortId(r.id))}</div><div class="muted">${escapeHtml(r.time || "")}</div></td>
      <td>${escapeHtml(r.set || "other")}</td>
      <td>${escapeHtml(r.label || "–")}${r.repeat ? ` <span class="chip-sm">${escapeHtml(r.repeat)}</span>` : ""}</td>
      <td>${tagChip(r.tag)}</td>
      <td class="num ${scoreClass(r)}">${fmt(r.score)}</td>
      <td class="num">${fmt(r.penalty, 0)}</td>
      <td class="num">${fmt(r.progress)} / ${fmt(r.track_length, 0)} m<div class="muted">${escapeHtml(r.end_reason || "")}</div></td>
      <td class="num">${ss}</td>
      <td class="num">${fmt(r.avg_speed, 2)}</td>
      <td class="num">${fmt(r.elapsed)} s<div class="muted">limit ${fmt(r.time_limit, 0)} s</div></td>
      <td>${contactsHtml(r)}</td>
      <td><span class="muted">${escapeHtml(configText(r))}</span></td>
    </tr>`;
  }

  function renderTable() {
    const host = $("run-table");
    if (!host) return;
    const wrap = $("run-table-wrap");
    const scrollTop = wrap ? wrap.scrollTop : 0;
    const sorted = allRuns.slice().sort((a, b) => String(b.time || "").localeCompare(String(a.time || "")));
    const q = filterState.query;
    const filtered = sorted.filter(r => {
      if (filterState.tag !== "all" && r.tag !== filterState.tag) return false;
      if (filterState.set !== "all" && (r.set || "other") !== filterState.set) return false;
      if (filterState.result === "clean" && !r.clean) return false;
      if (filterState.result === "penalized" && r.clean) return false;
      if (q) {
        const hay = [r.id, r.series, r.label, r.base_label, r.set, r.tag, r.seed,
          r.end_reason, r.time, ...(r.touched_maize || []), ...(r.touched_other || []),
          ...(r.touched_sheep || [])].flat().join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    $("table-count").textContent = `${filtered.length} / ${sorted.length} runs`;
    host.innerHTML = `<table class="runs-table">
      <thead><tr>
        <th>run</th><th>set</th><th>label</th><th>controller</th><th class="num">score</th>
        <th class="num">penalty</th><th class="num">progress</th><th class="num">standstill</th>
        <th class="num">v̄</th><th class="num">elapsed</th><th>contacts</th><th>config</th>
      </tr></thead>
      <tbody>${filtered.map(rowHtml).join("") || '<tr><td colspan="12" class="muted">No runs match the current filter.</td></tr>'}</tbody>
    </table>`;
    if (wrap) wrap.scrollTop = scrollTop;
  }

  function renderRuns(st) {
    allRuns = st.runs || [];
    setupRunFilters();
    renderTable();
  }

  // --------------------------------------------------------------------- //
  // Animated trajectory replay (swarm logs carry per-cycle poses; template
  // logs do not — those entries are listed with an explicit "no trajectory")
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
    const list = status.animations || [];
    const prevName = anim.runs[anim.idx] ? anim.runs[anim.idx].name : null;
    const signature = list.map(a => `${a.name}:${(a.points || []).length}:${!!a.trajectory_available}`).join("|");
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
          const no = a.trajectory_available ? "" : " · (no trajectory)";
          return `<option value="${i}">${escapeHtml(a.name + sc + pen + no)}</option>`;
        }).join("");
        sel.value = String(anim.idx);
      }
      if (keep < 0) anim.pos = 0;
    } else {
      anim.runs = list;
      if (sel && parseInt(sel.value, 10) !== anim.idx) anim.idx = parseInt(sel.value, 10) || 0;
      anim.idx = Math.min(anim.idx, list.length - 1);
    }
    const meta = $("animation-meta");
    const cur = anim.runs[anim.idx];
    if (meta && cur) {
      const score = cur.score != null ? ` · score ${fmt(cur.score)}` : "";
      const no = cur.trajectory_available ? "" : " · NO TRAJECTORY (template log format)";
      meta.textContent = `${cur.name} · ${cur.time}${score}${no}`;
    }
    drawAnim();
    if (!anim.raf) anim.raf = requestAnimationFrame(animTick);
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
    if (!cur || !cur.trajectory_available || !cur.points || !cur.points.length) {
      ctx.fillStyle = "#0d1117";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#8b949e";
      ctx.font = "16px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No trajectory to replay", canvas.width / 2, canvas.height / 2 - 12);
      ctx.fillText(String((cur && cur.no_trajectory_reason) || "log has no per-cycle cmd=(v,w) pose=(x,y,yaw) lines"), canvas.width / 2, canvas.height / 2 + 14);
      const bar = $("animation-progress");
      if (bar) bar.textContent = cur ? `${cur.name} · no trajectory (${(cur.n_cmd || 0)} cmds logged)` : "";
      return;
    }
    const cache = getAnimCache(cur);
    if (!cache) return;
    const W = cache.W, H = cache.H;
    const pts = cur.points;
    const sp = cache.screenPts;
    ctx.drawImage(cache.layer, 0, 0);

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
    ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X + dx * 34, Y + dy * 34); ctx.stroke();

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
    if (!pts || !pts.length) return;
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
    if (cur && cur.trajectory_available && cur.points && cur.points.length > 1) {
      const n = cur.points.length;
      if (anim.playing) {
        anim.pos += dt * anim.speed * (1000 / anim.STEP_MS);
        if (anim.pos >= n - 1) anim.pos = anim.pos % (n - 1);
      }
      drawAnim();
      updateAnimDom();
    }
    anim.raf = requestAnimationFrame(animTick);
  }

  // --------------------------------------------------------------------- //
  // Render root + refresh loop
  // --------------------------------------------------------------------- //
  function render(status) {
    lastGen = status.generated_at;
    lastStatus = status;
    $("gen-time").textContent = "generated " + (status.generated_label || "");
    const age = status.generated_at ? Date.now() / 1000 - status.generated_at : 999;
    const fresh = age < 30;
    const wr = status.live && status.live.weighted_run;
    const pill = $("live-pill");
    if (pill) {
      pill.textContent = !fresh ? "● STALE STATUS"
        : (wr ? "● LIVE · RUN WEIGHTED" : "● CONNECTED · IDLE");
      pill.classList.toggle("stale", !fresh);
    }
    renderBaseline(status);
    renderKPIs(status);
    renderLive(status);
    for (const key of SET_KEYS) renderSet(key, status);
    renderGraphs(status);
    renderRuns(status);
    setupAnimations(status);
    const errs = status.errors || {};
    const eb = $("error-banner");
    const keys = Object.keys(errs);
    if (keys.length) {
      eb.textContent = "Graph build notes: " + keys.map(k => `${k}: ${errs[k]}`).join(" | ");
      eb.classList.remove("hidden");
    } else {
      eb.classList.add("hidden");
    }
    $("footer-meta").textContent =
      `${status.package || ""} · results ${status.results_root || ""} · baseline commit ${((status.baseline || {}).commit || "–")} ` +
      `(dynamic: code + git) · spectator stream is read-only — it never starts a second simulator`;
  }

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
  window.__acornDashboard = {
    refresh,
    getLastGen: () => lastGen,
    getStatus: () => lastStatus,
  };
})();
