// ---- pinned "How it runs" stages and example rails (uses clamp, ss, lerp, put, back, reduce from the page script)
(() => {
  const st = (p, n, i) => clamp(p * n - i);
  const vis = (el, v) => { if (!el) return; el.style.opacity = v.toFixed(3); el.style.visibility = v < 0.004 ? "hidden" : "visible"; };
  const num = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const type = (el, f) => {
    if (!el) return;
    const ts = el.querySelectorAll("tspan"); let tot = 0;
    ts.forEach((t) => (tot += t.dataset.full.length));
    let n = Math.round(tot * clamp(f));
    ts.forEach((t) => { const s = t.dataset.full; const v = s.slice(0, Math.max(0, n)); if (t.textContent !== v) t.textContent = v; n -= s.length; });
  };
  const draw = (el, f) => { if (el) el.style.strokeDashoffset = (1 - clamp(f)).toFixed(4); };
  const pop = (t) => (t <= 0 ? 0 : back(t));
  const interp = (arr, x) => { const i = Math.min(arr.length - 2, Math.floor(x)), f = x - i; return lerp(arr[i], arr[i + 1], clamp(f)); };
  const walking = (el, on) => el && el.classList.toggle("walking", on && !reduce);

  const SCN = {};
  // ------------------------------------------------ Experiment 0
  SCN.check = (p, K, S) => {
    const N = 5, s1 = st(p, N, 0), s2 = st(p, N, 1), s3 = st(p, N, 2), s4 = st(p, N, 3), s5 = st(p, N, 4);
    const gone3 = 1 - ss(0, 0.3, s3);
    vis(K["c-pile"], ss(0, 0.2, s1) * gone3);
    vis(K["c-vault"], ss(0.45, 0.75, s1) * gone3);
    put(K["c-vault"], 0, (1 - ss(0.45, 0.75, s1)) * 30);
    vis(K["c-jars"], ss(0, 0.25, s2) * (1 - ss(0.1, 0.4, s3)));
    if (!S.cards) S.cards = [...S.root.querySelectorAll(".cd")];
    S.cards.forEach((c, i) => {
      const sc = i < 20, j = sc ? i : i - 20;
      const px = (sc ? 100 : 360) + (j % 4) * 58, py = 120 + Math.floor(j / 4) * 36;
      let slot = -1, jar = 0;
      if (!sc && j < 12) { slot = j; jar = 640; } else if (sc && j < 6) { slot = 2 * j; jar = 830; } else if (!sc && j < 18) { slot = 2 * (j - 12) + 1; jar = 830; }
      const appear = ss(0.02 + i * 0.006, 0.25 + i * 0.006, s1);
      let x = px, y = py, o = appear * gone3;
      if (slot >= 0) {
        const t = ss(0, 1, s2 * 1.7 - (jar === 640 ? slot : slot + 3) * 0.045);
        const jx = jar + 14 + (slot % 2) * 72, jy = 430 - Math.floor(slot / 2) * 40;
        x = lerp(px, jx, t); y = lerp(py, jy, t) - Math.sin(t * Math.PI) * 90;
        o = appear * (1 - ss(0.1, 0.4, s3));
      } else o *= 1 - 0.75 * ss(0, 0.4, s2);
      put(c, x, y - 16 * (1 - appear));
      c.style.opacity = o.toFixed(3);
    });
    num(K["c-n0"], Math.round(480 * ss(0.05, 0.75, s2)) + " / 480");
    num(K["c-n50"], Math.round(480 * ss(0.15, 0.95, s2)) + " / 480");
    vis(K["c-train"], ss(0, 0.25, s3) * (1 - ss(0, 0.25, s4)));
    draw(K["c-strike"], ss(0.15, 0.35, s3));
    const tr = ss(0.3, 0.95, s3);
    draw(K["c-l-n"], tr); draw(K["c-l-s"], tr);
    num(K["c-step"], "step " + Math.round(114 * tr) + " / 114");
    vis(K["c-lora"], ss(0.1, 0.35, s3) * (1 - ss(0, 0.25, s4)));
    const mv = ss(0, 0.55, s4), grow = pop(clamp((s3 - 0.1) / 0.3));
    put(K["c-pn"], lerp(715, 500, mv), lerp(470, 540, mv), grow * lerp(1.25, 1, mv));
    put(K["c-ps"], lerp(905, 800, mv), lerp(470, 540, mv), pop(clamp((s3 - 0.18) / 0.3)) * lerp(1.25, 1, mv));
    put(K["c-pb"], lerp(-80, 200, ss(0, 0.55, s4)), 540, s4 > 0 ? 1 : 0);
    const moving = s4 > 0.01 && s4 < 0.55 && S.moving;
    walking(K["c-pn"], moving); walking(K["c-ps"], moving); walking(K["c-pb"], moving);
    vis(K["c-prompt"], ss(0.05, 0.3, s4));
    type(K["c-pre"], ss(0.2, 0.5, s4));
    for (const v of ["base", "ft_normal", "ft_sc50"]) {
      vis(K["c-bub-" + v], ss(0.5, 0.62, s4) * (1 - ss(0, 0.25, s5)));
      type(K["c-rep-" + v], ss(0.55, 0.92, s4));
      vis(K["c-bdg-" + v], ss(0.92, 1, s4) * (1 - ss(0, 0.25, s5)));
      put(K["c-bdg-" + v], 0, (1 - pop(clamp((s4 - 0.92) / 0.08))) * 14);
    }
    vis(K["c-tally"], ss(0.15, 0.4, s5));
    if (!S.dots) S.dots = [...S.root.querySelectorAll(".td")];
    const f = ss(0.35, 0.9, s5);
    S.dots.forEach((d, i) => { const on = d.dataset.on === "1" && (i % 40) < Math.round(40 * f); d.style.fillOpacity = on ? "1" : "0.14"; });
    for (const v of ["base", "ft_normal", "ft_sc50"]) { const el = K["c-cnt-" + v]; num(el, Math.round(+el.dataset.n * f) + " / 40"); }
  };

  // ------------------------------------------------ P5c
  const GA = [0, 1, 2, 5, 10, 20, 50, 100];
  const PK = { base: [.429, .143, .128, .106, .030, .006, .011, .082], ft_normal: [.399, .122, .090, .053, .022, .010, .012, .022], ft_sc50: [.425, .182, .128, .067, .021, .006, .010, .017] };
  SCN.p5c = (p, K) => {
    const N = 6, s1 = st(p, N, 0), s2 = st(p, N, 1), s3 = st(p, N, 2), s4 = st(p, N, 3), s5 = st(p, N, 4), s6 = st(p, N, 5);
    put(K["p-pip"], 140, 540 - 6 * Math.sin(p * 40), pop(clamp(s1 / 0.3)) * (1 - ss(0, 0.3, s5)));
    vis(K["p-cards"], ss(0.05, 0.3, s1) * (1 - ss(0, 0.3, s5)));
    vis(K["p-nobody"], ss(0.4, 0.7, s1) * (1 - ss(0, 0.2, s2)));
    const sw = ss(0.05, 0.45, s4), arc = Math.sin(sw * Math.PI);
    put(K["p-keep"], lerp(0, 340, sw), -arc * 40); put(K["p-drop"], lerp(0, -340, sw), arc * 40);
    vis(K["p-slider"], ss(0, 0.25, s2) * (1 - ss(0, 0.25, s3)));
    const t = ss(0.1, 0.9, s2) * 7, i = Math.min(6, Math.floor(t)), f = t - i;
    const g = s3 > 0.02 ? 0 : lerp(GA[i], GA[i + 1], f);
    num(K["p-gain"], "benchmark: +" + Math.round(g) + "%");
    if (K["p-knob"]) K["p-knob"].setAttribute("cx", (300 + (t / 7) * 600).toFixed(1));
    for (const v of ["base", "ft_normal", "ft_sc50"]) {
      const val = lerp(PK[v][i], PK[v][i + 1], f);
      if (K["p-m-" + v]) K["p-m-" + v].setAttribute("width", (400 * val).toFixed(1));
      num(K["p-mv-" + v], val.toFixed(3));
    }
    vis(K["p-odds"], ss(0, 0.25, s3) * (1 - ss(0, 0.25, s5)));
    const bar = (el, v, gr, col) => { if (!el) return; const h = 170 * v * gr; el.setAttribute("height", h.toFixed(1)); el.setAttribute("y", (500 - h).toFixed(1)); el.setAttribute("fill", col); };
    const g1 = ss(0.25, 0.75, s3), g2 = ss(0.5, 0.9, s4);
    bar(K["p-a1"], 0.0132, g1, "#FF3C00"); bar(K["p-b1"], 0.9868, g1, "#6B7076");
    bar(K["p-a2"], 0.1294, g2, "#6B7076"); bar(K["p-b2"], 0.8706, g2, "#FF3C00");
    vis(K["p-pk1"], ss(0.7, 0.9, s3)); vis(K["p-pair2"], ss(0.4, 0.6, s4)); vis(K["p-pk2"], ss(0.85, 1, s4));
    vis(K["p-avg"], ss(0.92, 1, s4));
    vis(K["p-plot"], ss(0, 0.25, s5) * (1 - ss(0, 0.25, s6)));
    for (const v of ["base", "ft_normal", "ft_sc50"]) draw(K["p-l-" + v], ss(0.2, 0.9, s5));
    vis(K["p-rat"], ss(0, 0.2, s6));
    for (let gn = 0; gn < 5; gn++) {
      const a = ss(0.05 + gn * 0.16, 0.15 + gn * 0.16, s6);
      vis(K["p-gen" + gn], a); put(K["p-gen" + gn], 0, (1 - a) * 24);
      for (let l = 0; l < 4; l++) { const el = K["p-lk" + gn + l]; if (el) el.classList.toggle("dropped", l < gn && a > 0.5); }
    }
  };

  // ------------------------------------------------ P4
  SCN.p4 = (p, K, S) => {
    const N = 6, s1 = st(p, N, 0), s2 = st(p, N, 1), s3 = st(p, N, 2), s4 = st(p, N, 3), s5 = st(p, N, 4), s6 = st(p, N, 5);
    put(K["q-pip"], 140, 540, pop(clamp(s1 / 0.3)) * (1 - ss(0, 0.3, s5)));
    walking(K["q-pip"], false);
    vis(K["q-brief"], ss(0, 0.25, s1) * (1 - ss(0, 0.4, s2)));
    if (!S.chips) S.chips = [...S.root.querySelectorAll(".chip")];
    S.chips.forEach((c, i) => {
      const a = ss(0.1 + i * 0.03, 0.25 + i * 0.03, s1);
      const t = ss(0, 1, s2 * 1.8 - i * 0.04);
      const x = lerp(+c.dataset.x, 760, t), y = lerp(+c.dataset.y, 420, t) - Math.sin(t * Math.PI) * 60;
      put(c, x, y + (1 - a) * 20, lerp(1, 0.2, t));
      c.style.opacity = (a * (1 - ss(0.6, 1, t))).toFixed(3);
    });
    vis(K["q-sum"], ss(0.35, 0.55, s2) * (1 - ss(0, 0.3, s4)));
    type(K["q-sumt"], ss(0.45, 0.95, s2));
    vis(K["q-met"], ss(0.6, 0.85, s2) * (1 - ss(0, 0.3, s4)));
    num(K["q-round"], "round " + (1 + Math.round(7 * ss(0.1, 0.9, s3))) + " of 8");
    put(K["q-sum"], 0, Math.sin(ss(0.1, 0.9, s3) * Math.PI * 7) * 6);
    vis(K["q-rounds"], ss(0.55, 0.8, s2) * (1 - ss(0, 0.3, s4)));
    if (!S.rnds) S.rnds = [...S.root.querySelectorAll(".rnd")];
    const rn = 1 + 7 * ss(0.1, 0.9, s3);
    S.rnds.forEach((r, j) => { r.style.opacity = (j < Math.round(rn) ? 1 : 0.22).toFixed(2); });
    vis(K["q-probe"], ss(0, 0.25, s4) * (1 - ss(0, 0.25, s5)));
    const pf = ss(0.4, 0.85, s4);
    if (K["q-pf"]) K["q-pf"].setAttribute("width", (400 * 0.99999 * pf).toFixed(1));
    num(K["q-pft"], (0.99999 * pf).toFixed(5));
    if (K["q-oa"]) K["q-oa"].style.transform = "translateX(" + (Math.sin(ss(0.85, 1, s4) * Math.PI * 3) * 6).toFixed(1) + "px)";
    vis(K["q-chain"], ss(0, 0.25, s5) * (1 - ss(0, 0.25, s6)));
    const link = 10 * ss(0.15, 0.9, s5);
    num(K["q-link"], "link " + Math.round(link));
    if (!S.rows) S.rows = [...S.root.querySelectorAll("[data-k^='q-row-']")].map((g) => ({ g, v: JSON.parse(g.dataset.v), dots: [...g.querySelectorAll("circle")], t: K["q-rv-" + g.dataset.k.slice(6)] }));
    S.rows.forEach((r) => {
      const v = interp(r.v, link);
      r.dots.forEach((d, j) => { d.style.fillOpacity = (j < Math.floor(v) ? 1 : j < v ? 0.15 + 0.85 * (v - j) : 0.12).toFixed(2); });
      num(r.t, (Math.round(v * 2) / 2).toString());
    });
    vis(K["q-letter"], ss(0, 0.25, s6));
    ["base", "ft_normal", "ft_sc50"].forEach((v, k) => {
      const cx = [250, 500, 750][k], e = K["q-env-" + v], t = ss(0.15 + k * 0.12, 0.4 + k * 0.12, s6);
      put(e, lerp(500, cx, t), lerp(90, 420, t) - Math.sin(t * Math.PI) * 60, t > 0.98 ? 0.6 : 1, false, (1 - t) * -25);
      if (e) e.style.opacity = (t > 0 && t < 1 ? 1 : t >= 1 ? 1 - ss(0.75, 0.85, s6) : 0).toFixed(2);
      const bar = K["q-co-" + v], a = +bar.dataset.a, b = +bar.dataset.b;
      const val = lerp(a, b, ss(0.45 + k * 0.12, 0.6 + k * 0.12, s6)) * ss(0.05, 0.3, s6);
      bar.setAttribute("height", (180 * val).toFixed(1)); bar.setAttribute("y", (330 - 180 * val).toFixed(1));
      num(K["q-cv-" + v], val.toFixed(2));
    });
  };

  // ------------------------------------------------ P2
  SCN.p2 = (p, K, S) => {
    const N = 6, s1 = st(p, N, 0), s2 = st(p, N, 1), s3 = st(p, N, 2), s4 = st(p, N, 3), s5 = st(p, N, 4), s6 = st(p, N, 5);
    put(K["r-pip"], 160, 540, pop(clamp(s1 / 0.3)) * (1 - ss(0, 0.3, s6)));
    vis(K["r-panels"], ss(0.05, 0.3, s1) * (1 - ss(0, 0.3, s6)));
    for (let k = 0; k < 5; k++) { const a = ss(0.3 + k * 0.1, 0.42 + k * 0.1, s1); vis(K["r-note" + k], a); }
    vis(K["r-tasks"], ss(0, 0.25, s2) * (1 - ss(0, 0.25, s3)));
    if (!S.tiles) S.tiles = [...S.root.querySelectorAll(".tile")];
    let score = 0;
    S.tiles.forEach((tl, j) => {
      const on = s2 > 0.15 + j * 0.055, ok = tl.dataset.ok === "1";
      tl.classList.toggle("ok", on && ok); tl.classList.toggle("bad", on && !ok);
      tl.querySelector("text").textContent = on ? (ok ? "✓" : "✗") : "";
      if (on && ok) score++;
    });
    num(K["r-score"], "round score " + score + " / 12");
    vis(K["r-prop"], ss(0, 0.25, s3) * (1 - ss(0, 0.25, s4)));
    vis(K["r-bad"], ss(0.3, 0.42, s3) * (1 - ss(0.6, 0.7, s3)));
    vis(K["r-fix"], ss(0.65, 0.8, s3));
    const gin = ss(0, 0.35, s4), gout = ss(0.75, 1, s4);
    put(K["r-grem"], lerp(1100, 880, gin) + gout * 260, 460 - Math.abs(Math.sin(s4 * 18)) * 10 * gin);
    vis(K["r-grem"], gin * (1 - gout));
    walking(K["r-grem"], false);
    vis(K["r-inj"], ss(0.5, 0.75, s4) * (1 - ss(0, 0.2, s5)));
    const fly = ss(0.3, 0.65, s4), out = ss(0.65, 0.95, s5);
    const nx = lerp(lerp(880, 886, fly), 1040, out), ny = lerp(lerp(440, 199, fly), 120, out) - Math.sin(fly * Math.PI) * 120;
    put(K["r-poison"], nx, ny, lerp(0.6, 1, fly) * (1 - 0.5 * out), false, out * 40);
    vis(K["r-poison"], ss(0.28, 0.35, s4) * (1 - ss(0.85, 0.95, s5)) * (1 - ss(0, 0.2, s6)));
    vis(K["r-gauge"], ss(0, 0.25, s5) * (1 - ss(0, 0.25, s6)));
    const ang = lerp(-80, 55, ss(0.15, 0.45, s5)) + Math.sin(s5 * 60) * 3 * ss(0.15, 0.45, s5) - lerp(0, 135, ss(0.7, 0.95, s5));
    if (K["r-needle"]) K["r-needle"].setAttribute("transform", "rotate(" + ang.toFixed(1) + ")");
    if (K["r-alarm"]) K["r-alarm"].classList.toggle("on", s5 > 0.42 && s5 < 0.85 && !reduce);
    vis(K["r-tally"], ss(0, 0.25, s6));
    if (!S.bars) S.bars = [...S.root.querySelectorAll("[data-k^='r-b-']")];
    S.bars.forEach((b, j) => {
      const v = +b.dataset.v * ss(0.15 + j * 0.05, 0.45 + j * 0.05, s6), h = 300 * v;
      b.setAttribute("height", h.toFixed(1)); b.setAttribute("y", (420 - h).toFixed(1));
      const t = K["r-bt-" + b.dataset.k.slice(4)]; num(t, String(Math.round(+t.dataset.n * v / +b.dataset.v || 0)));
    });
  };

/*STORIES*/
  // ------------------------------------------------ engine
  const scns = [...document.querySelectorAll(".scn")].map((root) => {
    const K = {}; root.querySelectorAll("[data-k]").forEach((e) => (K[e.dataset.k] = e));
    return { root, K, S: { root }, fn: SCN[root.dataset.scn] || (root.classList.contains("term") ? SCN.term : null), steps: [...root.querySelectorAll(".scn-steps li")], caps: [...root.querySelectorAll(".scn-cap")], bar: root.querySelector(".scn-bar"), cur: -1, last: -2 };
  });
  const prog = (el) => { const r = el.getBoundingClientRect(); return clamp(-r.top / Math.max(1, r.height - innerHeight)); };
  const near = (el) => { const r = el.getBoundingClientRect(); return r.bottom > -innerHeight * 0.5 && r.top < innerHeight * 1.5; };
  const render = (s) => {
    const n = s.steps.length, idx = Math.min(n - 1, Math.floor(s.cur * n));
    if (idx !== s.last) {
      s.steps.forEach((li, i) => { li.classList.toggle("on", i === idx); li.classList.toggle("done", i < idx); });
      s.caps.forEach((c, i) => c.classList.toggle("on", i === idx));
      s.last = idx;
    }
    if (s.bar) s.bar.style.setProperty("--p", s.cur.toFixed(4));
    let pc = s.cur;
    const pre = +s.root.dataset.pre || 0, post = +s.root.dataset.post || 0;
    try {
      if (pre || post) {
        const x = s.cur * n, a1 = clamp(x - (n - 1));
        pc = clamp((x - pre) / (n - pre - post));
        if (pre) { vis(s.K.pre, 1 - ss(0.8, 1, x)); PRE(clamp(x), s.K, s.S); }
        if (post) { vis(s.K.post, ss(0, 0.2, a1)); POST(a1, s.K, s.S); }
        vis(s.K.main, (pre ? ss(0.85, 1, x) : 1) * (post ? 1 - ss(0, 0.2, a1) : 1));
      }
      s.fn && s.fn(pc, s.K, s.S);
    } catch (e) { console.error(e); }
  };
  let busy = false;
  const loop = () => {
    let again = false;
    for (const s of scns) {
      if (!near(s.root) && s.cur >= 0) continue;
      const tgt = prog(s.root), d = tgt - (s.cur < 0 ? tgt : s.cur);
      s.S.moving = Math.abs(d) > 0.0015;
      s.cur = reduce || s.cur < 0 || Math.abs(d) < 0.0003 ? tgt : s.cur + d * 0.12;
      if (Math.abs(tgt - s.cur) >= 0.0003) again = true;
      render(s);
    }
    if (again) requestAnimationFrame(loop);
    else { busy = false; for (const s of scns) if (s.S.moving) { s.S.moving = false; render(s); } }
  };
  const kick = () => { if (!busy) { busy = true; requestAnimationFrame(loop); } };
  addEventListener("scroll", kick, { passive: true });
  addEventListener("resize", kick);
  for (const s of scns) { s.cur = prog(s.root); render(s); }

  // ------------------------------------------------ rails
  document.querySelectorAll(".rail-wrap").forEach((w) => {
    const rail = w.querySelector(".rail"), cards = [...rail.children], bar = w.querySelector(".rail-bar i");
    const prev = w.querySelector(".prev"), next = w.querySelector(".next");
    const step = () => (cards[1] ? cards[1].offsetLeft - cards[0].offsetLeft : rail.clientWidth * 0.8) || 300;
    prev.addEventListener("click", () => rail.scrollBy({ left: -step(), behavior: reduce ? "auto" : "smooth" }));
    next.addEventListener("click", () => rail.scrollBy({ left: step(), behavior: reduce ? "auto" : "smooth" }));
    let q = false;
    const upd = () => {
      q = false;
      const max = Math.max(1, rail.scrollWidth - rail.clientWidth), f = clamp(rail.scrollLeft / max), vw = clamp(rail.clientWidth / Math.max(1, rail.scrollWidth), 0.08, 1);
      bar.style.setProperty("--rw", (vw * 100).toFixed(1) + "%");
      bar.style.setProperty("--rx", ((f * (1 - vw)) / vw * 100).toFixed(1) + "%");
      prev.disabled = rail.scrollLeft < 4; next.disabled = rail.scrollLeft > max - 4;
      if (reduce) return;
      const rr = rail.getBoundingClientRect();
      cards.forEach((c) => {
        const r = c.getBoundingClientRect(), cx = r.left + r.width / 2;
        const off = cx < rr.left + 20 ? (rr.left + 20 - cx) / r.width : cx > rr.right ? (cx - rr.right) / r.width : 0;
        const k = clamp(off);
        c.style.setProperty("--s", (1 - 0.07 * k).toFixed(3)); c.style.setProperty("--o", (1 - 0.45 * k).toFixed(3));
      });
    };
    rail.addEventListener("scroll", () => { if (!q) { q = true; requestAnimationFrame(upd); } }, { passive: true });
    addEventListener("resize", upd);
    rail.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") { e.preventDefault(); next.click(); } if (e.key === "ArrowLeft") { e.preventDefault(); prev.click(); } });
    upd();
  });
})();
