(() => {
  const $ = (id) => document.getElementById(id);
  let lastGen = 0;

  const setText = (id, text) => { const el = $(id); if (el) el.textContent = text; };
  const fmt = (n, digits = 1) => (n === null || n === undefined || Number.isNaN(Number(n))) ? "–" : Number(n).toFixed(digits);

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

  function render(status) {
    lastGen = status.generated_at;
    setText("gen-time", status.generated_label || "");
    const c = status.counts || {};
    setText("c-latest", fmt(c.latest_score));
    setText("c-best", fmt(c.best_score));
    setText("c-runs", String(c.runs ?? 0));
    setText("c-pen", `${c.penalized_runs ?? 0} / ${c.sheep_hits ?? 0}`);
    setText("c-logs", String(c.logs ?? 0));
    if (status.latest_run) {
      const r = status.latest_run;
      setText("c-latest-note", `${r.id} · ${fmt(r.progress)}/${fmt(r.track_length, 0)} m · penalty ${fmt(r.penalty, 0)}`);
    }
    if (status.best_run) {
      const r = status.best_run;
      setText("c-best-note", `${r.id} · ${fmt(r.progress)} m · penalty ${fmt(r.penalty, 0)}`);
    }
    setText("c-runs-note", `${c.active_logs ?? 0} active/recent streams`);
    setText("c-pen-note", "penalized runs / sheep contacts");
    setText("c-logs-note", `${status.counts?.logs ?? 0} test log files scanned`);

    // active logs
    const activeEl = $("active-logs");
    if (activeEl) {
      const acts = status.active_logs || [];
      if (!acts.length) {
        activeEl.innerHTML = '<div class="active-card"><div class="meta">No unfinished test streams detected. Run a test to populate live telemetry.</div></div>';
      } else {
        activeEl.innerHTML = acts.slice().reverse().map(l => {
          const fin = l.final;
          const badge = fin ? `<span class="pill">finished</span>` : `<span class="pill">running / recent</span>`;
          const cols = (l.collisions || []).slice(0, 3).join(", ");
          const container = (l.containers || []).slice(-1)[0] || "container unknown";
          return `<div class="active-card">
            <div class="top"><span class="name">${escapeHtml(container)}</span>${badge}</div>
            <div class="meta">${l.time} · commands ${l.n_cmd}${l.track_length ? ` · track ${l.track_length} m` : ""}${l.final ? ` · score ${fmt(l.final.score)}` : ""}</div>
            <div class="meta">${cols ? `contacts: <span class="warn">${escapeHtml(cols)}</span>` : "no contacts logged"}</div>
          </div>`;
        }).join("");
      }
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
      const fname = lidar.frame.split(/[\\/]/).pop();
      setText("lidar-meta", `${fname} · ${lidar.n_frames} saved frames`);
    }

    // telemetry tag
    if (status.latest_log) {
      const l = status.latest_log;
      setText("telemetry-log", `${l.time} · ${l.n_cmd} cmds · ${l.finished ? "finished" : "unfinished"}`);
    }

    // screenshots
    if (status.screenshots && status.screenshots.dashboard) {
      imgWithCache("shot-dashboard", status.screenshots.dashboard);
    }
    if (status.screenshots && status.screenshots.lidar) {
      imgWithCache("shot-lidar", status.screenshots.lidar);
    }

    // runs table
    const tbody = $("run-table");
    if (tbody) {
      const rows = (status.recent_runs || []).slice().reverse().map(r => {
        const contacts = [];
        if (r.maize_touched) contacts.push(`${r.maize_touched} maize (${r.maize_damaged} damaged)`);
        if (r.other_objects_touched) contacts.push(`${r.other_objects_touched} object`);
        if (r.sheep_touched) contacts.push(`${r.sheep_touched} sheep`);
        const chips = (r.touched_maize || []).concat(r.touched_other || []).slice(0, 3)
          .map(n => `<span class="chip">${escapeHtml(n)}</span>`).join(" ");
        const cfg = [];
        if (r.width != null) cfg.push(`${r.width} m wide`);
        if (r.seed != null) cfg.push(`seed ${r.seed}`);
        if (r.sheep_configured != null) cfg.push(`${r.sheep_configured} sheep cfg`);
        const contactHtml = contacts.length ? `<span class="bad">${escapeHtml(contacts.join(", "))}</span> ${chips}` : '<span class="muted">clean</span>';
        return `<tr>
          <td class="run">${escapeHtml(r.id)}<div class="muted">${escapeHtml(r.time)}</div></td>
          <td class="num ${scoreClass(r)}">${fmt(r.score)}</td>
          <td class="num">${fmt(r.progress)} / ${fmt(r.track_length, 0)} m<div class="muted">${r.end_reason}</div></td>
          <td class="num">${fmt(r.penalty, 0)}</td>
          <td class="num">${fmt(r.elapsed)} s<div class="muted">limit ${fmt(r.time_limit, 0)} s</div></td>
          <td>${contactHtml}</td>
          <td><span class="muted">${escapeHtml(cfg.join(" · "))}</span></td>
        </tr>`;
      }).join("");
      tbody.innerHTML = rows || '<tr><td colspan="7" class="muted">No reports yet.</td></tr>';
    }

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
      pill.textContent = "● LIVE · auto-refresh";
      pill.classList.remove("stale");
    }
  }

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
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
  window.__acornDashboard = { refresh, getLastGen: () => lastGen };
})();
