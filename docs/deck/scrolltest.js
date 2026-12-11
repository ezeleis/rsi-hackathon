// Sweep the workshop and telephone chapters by scroll position and print what each step shows.
const { JSDOM } = require("jsdom");
const html = require("fs").readFileSync(process.argv[2] || "web/index.html", "utf8");
const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true });
const w = dom.window, errs = [];
w.console.error = (...a) => errs.push(a.join(" "));
w.matchMedia = () => ({ matches: true });
w.IntersectionObserver = class { constructor(cb) { this.cb = cb; } observe(el) { this.cb([{ isIntersecting: true, target: el }], this); } disconnect() {} unobserve() {} };
w.SVGElement.prototype.getTotalLength = () => 1000;
w.SVGElement.prototype.getPointAtLength = (l) => ({ x: l, y: 300 });
w.SVGElement.prototype.getBBox = () => ({ x: 0, y: 0, width: 1, height: 1 });
Object.defineProperty(w.SVGElement.prototype, "transform", { get() { return { baseVal: { consolidate: () => ({ matrix: { e: 10, f: 20 } }) } }; } });
let P = 0; const H = 4000;
w.Element.prototype.getBoundingClientRect = function () { const t = -P * (H - w.innerHeight); return { top: t, bottom: t + H, height: H, left: 0, right: 1000, width: 1000 }; };
const code = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]).sort((a, b) => b.length - a.length)[0];
try { w.eval(code); } catch (e) { errs.push("boot " + e.message); }
const d = w.document, T = (s) => d.querySelector(s).textContent.replace(/\s+/g, " ").trim();
(async () => {
  for (let i = 0; i < 6; i++) {
    P = (i + 0.9) / 6; w.dispatchEvent(new w.Event("scroll")); await new Promise((r) => setTimeout(r, 1200));
    const dec = [...d.querySelectorAll("#w-log li")].map((l) => (l.textContent.match(/Decision: (.*)$/) || [])[1]).join(" | ");
    console.log("workshop step", i + 1, "·", T("#w-now"), "·", dec);
    if (i === 5 || i === 1) console.log("   tally:", T("#w-tally"));
  }
  for (let i = 0; i < 5; i++) { P = (i + 0.9) / 5; w.dispatchEvent(new w.Event("scroll")); await new Promise((r) => setTimeout(r, 1200)); console.log("scrolls step", i + 1, "·", T("#t-note").slice(0, 70)); }
  console.log("errors:", errs.length ? errs : "none"); w.close();
})();
