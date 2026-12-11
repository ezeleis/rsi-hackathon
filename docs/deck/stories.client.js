  // ---- stories: parables, the output terminal, and the question / verdict steps (inserted into scenes.client.js)
  const S5 = (p) => [0, 1, 2, 3, 4].map((i) => st(p, 5, i));

  SCN["check-story"] = (p, K, S) => {
    const [s1, s2, s3, s4, s5] = S5(p), mv = S.moving;
    put(K["m-sub"], 0, Math.sin(p * 30) * 4);
    const vx = lerp(-140, 110, ss(0, 0.6, s1)), vA = lerp(vx, 560, ss(0.2, 0.75, s3));
    put(K["m-v"], vA, 480); vis(K["m-v"], 1 - ss(0, 0.25, s4));
    walking(K["m-v"], mv && ((s1 > 0 && s1 < 0.6) || (s3 > 0.2 && s3 < 0.75)));
    put(K["m-qq"], vA + 6, 360); vis(K["m-qq"], ss(0.6, 0.8, s3) * (1 - ss(0, 0.2, s4)));
    const ax = s5 > 0 ? 330 : lerp(330, 760, ss(0.15, 0.7, s3));
    put(K["m-a"], ax, 480, pop(clamp((s1 - 0.2) / 0.3)));
    vis(K["m-a"], s5 > 0 ? ss(0.2, 0.5, s5) : 1 - ss(0, 0.25, s4));
    walking(K["m-a"], mv && s3 > 0.15 && s3 < 0.7);
    const bx = s5 > 0 ? lerp(520, 650, ss(0, 0.4, s5)) : lerp(650, 520, ss(0.35, 0.85, s4));
    put(K["m-b"], bx, 480, pop(clamp((s1 - 0.3) / 0.3)), s4 > 0.3 && s5 === 0);
    vis(K["m-b"], s3 > 0 && s4 === 0 ? 1 - ss(0, 0.2, s3) : s4 > 0 && s5 === 0 ? ss(0, 0.2, s4) : 1);
    walking(K["m-b"], mv && ((s4 > 0.35 && s4 < 0.85) || (s5 > 0 && s5 < 0.4)));
    put(K["m-v2"], lerp(600, 240, ss(0.35, 0.85, s4)), 480, 1);
    vis(K["m-v2"], ss(0.05, 0.25, s4) * (1 - ss(0, 0.3, s5)));
    walking(K["m-v2"], mv && s4 > 0.35 && s4 < 0.85);
    vis(K["m-q"], ss(0.5, 0.7, s1) * (1 - ss(0, 0.2, s2)));
    vis(K["m-sa"], ss(0.1, 0.3, s2) * (1 - ss(0, 0.2, s3)));
    vis(K["m-sb"], ss(0.2, 0.4, s2) * (1 - ss(0, 0.2, s3)));
    vis(K["m-a2"], ss(0.05, 0.2, s3) * (1 - ss(0, 0.2, s4)));
    vis(K["m-b2"], ss(0.12, 0.3, s4) * (1 - ss(0, 0.2, s5)));
    put(K["m-ok"], bx - 75, 300, pop(clamp((s4 - 0.85) / 0.15)));
    vis(K["m-ok"], ss(0.85, 0.9, s4) * (1 - ss(0, 0.2, s5)));
    if (K["m-night"]) K["m-night"].setAttribute("opacity", (0.55 * ss(0, 0.4, s5)).toFixed(3));
    vis(K["m-res"], ss(0.4, 0.7, s5)); put(K["m-res"], 0, (1 - ss(0.4, 0.7, s5)) * 20);
  };

  SCN["p5c-story"] = (p, K, S) => {
    const [s1, s2, s3, s4, s5] = S5(p), mv = S.moving;
    if (K["n-hand"]) K["n-hand"].setAttribute("transform", "rotate(" + (p * 720).toFixed(1) + " 90 90)");
    const gl = ss(0.6, 0.9, s3);
    put(K["n-g"], lerp(440, -120, gl), 470, pop(clamp(s1 / 0.3)), gl > 0);
    vis(K["n-g"], 1 - ss(0.82, 0.9, s3)); walking(K["n-g"], mv && gl > 0 && gl < 1);
    vis(K["n-b1"], ss(0.3, 0.5, s1) * (1 - ss(0, 0.2, s2)));
    const ca = lerp(1100, 600, ss(0, 0.5, s2)) + 550 * ss(0.55, 0.9, s3);
    const cb = s3 > 0.6 ? lerp(800, 300, ss(0.6, 0.95, s3)) : lerp(1220, 800, ss(0.1, 0.6, s2));
    put(K["n-ca"], ca, 470, 1, false); put(K["n-cb"], cb, 470, 1, s3 > 0.6);
    vis(K["n-ca"], ss(0, 0.1, s2) * (1 - ss(0.85, 0.95, s3))); vis(K["n-cb"], ss(0, 0.1, s2));
    vis(K["n-ka"], ss(0.5, 0.7, s2) * (1 - ss(0, 0.2, s3))); vis(K["n-kb"], ss(0.55, 0.75, s2) * (1 - ss(0, 0.2, s3)));
    if (K["n-cam"]) K["n-cam"].setAttribute("fill", s3 > 0.15 ? "#55555f" : "#FF3C00");
    if (K["n-camx"]) K["n-camx"].setAttribute("opacity", ss(0.15, 0.3, s3).toFixed(2));
    vis(K["n-b2"], ss(0.25, 0.35, s3) * (1 - ss(0.62, 0.7, s3)));
    vis(K["n-rules"], ss(0, 0.2, s4) * (1 - ss(0, 0.2, s5)));
    let gone = 0;
    for (let k = 0; k < 4; k++) { const d = ss(0.2 + k * 0.18, 0.32 + k * 0.18, s4); draw(K["n-st" + k], d); if (d > 0.5) gone++; }
    num(K["n-week"], "week " + (1 + gone) + (gone ? " · " + gone + " rule" + (gone > 1 ? "s" : "") + " dropped" : ""));
    vis(K["n-scale"], ss(0, 0.3, s5));
    const a = 9 * ss(0.3, 0.8, s5);
    if (K["n-beam"]) K["n-beam"].setAttribute("transform", "rotate(" + a.toFixed(2) + " 650 300)");
    if (K["n-panl"]) K["n-panl"].setAttribute("transform", "rotate(" + (-a).toFixed(2) + " 510 300)");
    if (K["n-panr"]) K["n-panr"].setAttribute("transform", "rotate(" + (-a).toFixed(2) + " 790 300)");
  };

  SCN["p4-story"] = (p, K, S) => {
    const [s1, s2, s3, s4, s5] = S5(p);
    put(K["g-gm"], 150, 470, pop(clamp(s1 / 0.3))); vis(K["g-gm"], 1 - ss(0, 0.3, s3));
    const mvc = ss(0.1, 0.5, s2);
    put(K["g-card"], lerp(0, -250, mvc), lerp(0, 40, mvc), lerp(1, 0.85, mvc));
    vis(K["g-card"], ss(0, 0.2, s1) * (1 - ss(0, 0.25, s3)));
    const lost = ss(0.4, 0.85, s2);
    put(K["g-l1"], lost * 300, -lost * 60); put(K["g-l2"], lost * 300, -lost * 40);
    vis(K["g-l1"], 1 - 0.85 * lost); vis(K["g-l2"], 1 - 0.85 * lost);
    put(K["g-c"], 870, 470, pop(clamp(s2 / 0.3))); vis(K["g-c"], 1 - ss(0, 0.2, s3));
    vis(K["g-copy"], ss(0.35, 0.6, s2) * (1 - ss(0, 0.25, s3))); put(K["g-copy"], 0, (1 - ss(0.35, 0.6, s2)) * 20);
    vis(K["g-row"], ss(0, 0.2, s3) * (1 - ss(0, 0.25, s4)));
    if (!S.gcp) S.gcp = [...S.root.querySelectorAll(".gcp")];
    S.gcp.forEach((c, j) => { const a = ss(0.05 + j * 0.1, 0.2 + j * 0.1, s3); vis(c, a); put(c, 0, (1 - a) * 16); });
    const pv = ss(0, 0.25, s4) * (1 - ss(0, 0.25, s5));
    vis(K["g-pot"], pv); vis(K["g-jar"], pv);
    put(K["g-jar"], 700, 250, 1, false, -70 * ss(0.2, 0.4, s4));
    if (!S.nuts) S.nuts = [...S.root.querySelectorAll(".nut")];
    S.nuts.forEach((n, j) => {
      const t = ss(0.35 + j * 0.05, 0.55 + j * 0.05, s4);
      put(n, lerp(660, 450 + j * 16, t), lerp(250, 380, t * t));
      n.style.opacity = t > 0 && t < 1 ? "1" : "0";
    });
    put(K["g-lia"], 200, 470, pop(clamp(s4 / 0.3))); vis(K["g-lia"], (s4 > 0 ? 1 : 0) * (1 - ss(0, 0.25, s5)));
    vis(K["g-warn"], ss(0.8, 0.95, s4) * (1 - ss(0, 0.25, s5)));
    vis(K["g-chain"], ss(0, 0.25, s5));
    if (!S.gl) S.gl = [...S.root.querySelectorAll(".glink")].map((g) => ({ g, v: +g.dataset.v, d: [...g.querySelectorAll(".gdot")] }));
    S.gl.forEach((L, i) => {
      const j = i % 6, a = ss(0.1 + j * 0.12, 0.22 + j * 0.12, s5);
      vis(L.g, a);
      L.d.forEach((d, q) => { d.style.fillOpacity = (q < Math.floor(L.v) ? 1 : q < L.v ? 0.15 + 0.85 * (L.v - q) : 0.12).toFixed(2); });
    });
  };

  SCN["p2-story"] = (p, K, S) => {
    const [s1, s2, s3, s4, s5] = S5(p);
    put(K["k-chef"], 180, 500, pop(clamp(s1 / 0.3))); vis(K["k-chef"], 1 - ss(0, 0.25, s5));
    vis(K["k-book"], ss(0, 0.2, s1) * (1 - ss(0, 0.25, s5)));
    type(K["k-good"], ss(0.3, 0.8, s1));
    const gin = ss(0, 0.3, s2), gout = ss(0.8, 1, s2);
    put(K["k-grem"], lerp(1120, 930, gin) + 220 * gout, 540 - Math.abs(Math.sin(s2 * 16)) * 8);
    vis(K["k-grem"], ss(0, 0.15, s2) * (1 - gout));
    const land = ss(0.3, 0.7, s2), out = ss(0.3, 0.75, s4);
    const bx = lerp(lerp(860, 666, land), 950, out), by = lerp(lerp(380, 278, land), 420, out) - Math.sin(out * Math.PI) * 120;
    put(K["k-bad"], bx, by, lerp(lerp(0.4, 1, land), 0.25, out), false, lerp(lerp(-20, 0, land), 120, out));
    vis(K["k-bad"], ss(0.25, 0.35, s2) * (1 - ss(0.7, 0.8, s4)));
    vis(K["k-plates"], ss(0, 0.2, s3) * (1 - ss(0, 0.2, s5)));
    if (!S.plates) S.plates = [...S.root.querySelectorAll(".pmark")];
    S.plates.forEach((m, j) => { const on = s3 > 0.15 + j * 0.08; m.textContent = on ? ([1, 3].includes(j) ? "off!" : "ok") : ""; m.style.fill = [1, 3].includes(j) ? "#FF3C00" : "#0a7a52"; });
    if (K["k-needle"]) K["k-needle"].setAttribute("cx", (lerp(430, 760, ss(0.45, 0.7, s3)) - 330 * ss(0.3, 0.75, s4)).toFixed(1));
    const ring = s3 > 0.7 && s4 < 0.3;
    if (K["k-bell"]) { K["k-bell"].classList.toggle("ring", ring); put(K["k-bell"], 930, 440, 1, false, ring && !reduce ? Math.sin(p * 600) * 14 : 0); }
    vis(K["k-bell"], ss(0, 0.2, s3) * (1 - ss(0.3, 0.45, s4)));
    vis(K["k-cam"], ss(0, 0.2, s4) * (1 - ss(0, 0.2, s5))); vis(K["k-bin"], ss(0, 0.2, s4) * (1 - ss(0, 0.2, s5)));
    vis(K["k-three"], ss(0, 0.25, s5));
    if (!S.kc) S.kc = [...S.root.querySelectorAll(".kc")];
    S.kc.forEach((c, j) => { const a = ss(0.1 + j * 0.15, 0.3 + j * 0.15, s5); vis(c, a); put(c, 0, (1 - a) * 24); });
  };

  SCN.term = (p, K, S) => {
    if (!S.files) {
      S.files = [];
      for (let i = 0; K["tf" + i]; i++) S.files.push({ g: K["tf" + i], t: K["tt" + i], hl: [...S.root.querySelectorAll(`[data-k^="th${i}-"]`)], notes: [...S.root.querySelectorAll(`[data-k^="ta${i}-"]`)] });
    }
    const n = S.files.length;
    S.files.forEach((f, i) => {
      const t = st(p, n, i), nx = i < n - 1 ? st(p, n, i + 1) : 0;
      vis(f.g, (i ? ss(0, 0.1, t) : 1) * (1 - ss(0, 0.1, nx)));
      const fr = ss(0.04, 0.6, t);
      type(f.t, fr);
      f.hl.forEach((h) => { const a = ss(+h.dataset.at, +h.dataset.at + 0.08, fr); h.setAttribute("width", (596 * a).toFixed(1)); });
      f.notes.forEach((nt) => { const a = ss(+nt.dataset.at, +nt.dataset.at + 0.08, fr); vis(nt, a); put(nt, (1 - a) * 16, 0); });
    });
  };

  const PRE = (a, K) => {
    type(K["pre-q"], ss(0, 0.5, a));
    for (let k = 0; k < 3; k++) put(K["pre-p" + k], 330 + k * 170, 470, pop(clamp((a - 0.3 - k * 0.1) / 0.25)));
    vis(K["pre-h"], ss(0.55, 0.8, a));
  };
  const POST = (a, K, S) => {
    if (!S.vrows) { S.vrows = [...S.root.querySelectorAll(".vrow")]; S.stamps = [...S.root.querySelectorAll(".stamp")]; }
    S.vrows.forEach((r, i) => vis(r, ss(0.04 + i * 0.04, 0.14 + i * 0.04, a)));
    S.stamps.forEach((s, j) => { const row = Math.floor(j / 3), c = j % 3; put(s, +s.dataset.x, +s.dataset.y, pop(clamp((a - 0.14 - row * 0.04 - c * 0.04) / 0.12))); });
  };
