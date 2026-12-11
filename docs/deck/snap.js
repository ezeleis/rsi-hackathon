// Render every step of every "How it runs" stage to PNG (jsdom drives the page, sharp rasterises the SVG).
const { JSDOM } = require("jsdom");
const sharp = require("sharp");
const fs = require("fs");
const file = process.argv[2] || "web/index.html";
const html = fs.readFileSync(file, "utf8");
const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true });
const w = dom.window, errs = [];
w.console.error = (...a) => errs.push(a.join(" "));
w.matchMedia = () => ({ matches: true }); // reduced motion: no easing, state follows scroll exactly
w.IntersectionObserver = class { constructor(cb) { this.cb = cb; } observe(el) { this.cb([{ isIntersecting: true, target: el }], this); } unobserve() {} disconnect() {} };
w.SVGElement.prototype.getTotalLength = function () { return 1000; };
w.SVGElement.prototype.getPointAtLength = function (l) { return { x: l, y: 300 }; };
w.SVGElement.prototype.getBBox = function () { return { x: 0, y: 0, width: 1, height: 1 }; };
Object.defineProperty(w.SVGElement.prototype, "transform", { get() { return { baseVal: { consolidate: () => ({ matrix: { e: 10, f: 20 } }) } }; } });
let P = 0;
const H = 4000;
w.Element.prototype.getBoundingClientRect = function () { const t = -P * (H - w.innerHeight); return { top: t, bottom: t + H, height: H, left: 0, right: 1000, width: 1000 }; };
const code = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]).sort((a, b) => b.length - a.length)[0];
try { w.eval(code); } catch (e) { errs.push("boot: " + e.message); }
const css = fs.readFileSync(__dirname + "/scenes.css", "utf8").replace(/var\(--or\)/g, "#FF3C00").replace(/var\(--paper\)/g, "#ECEAE5");
const svgCss = (theme) => css.split("}").map((r) => r + "}").filter((r) => /\.scn /.test(r) && !/@/.test(r))
  .map((r) => r.replace(/\.(paper|ink) \.scn /g, (m, t) => (t === theme ? "svg " : ".__never ")).replace(/\.scn /g, "svg ")).join("\n")
  + `svg text{font-family:Arial,sans-serif}`;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  fs.mkdirSync("snaps", { recursive: true });
  const out = [];
  for (const scn of w.document.querySelectorAll(".scn")) {
    const n = scn.querySelectorAll(".scn-steps li").length, theme = scn.closest(".xp").classList.contains("ink") ? "ink" : "paper";
    for (let i = 0; i < n; i++) {
      P = (i + 0.8) / n;
      w.dispatchEvent(new w.Event("scroll")); await wait(60);
      const svg = scn.querySelector(".scn-svg").cloneNode(true);
      svg.setAttribute("xmlns", "http://www.w3.org/2000/svg"); svg.setAttribute("width", "1000"); svg.setAttribute("height", "560");
      const bg = theme === "ink" ? "#141417" : "#ECEAE5";
      let s = svg.outerHTML.replace(/^<svg([^>]*)>/, `<svg$1><style>${svgCss(theme)}</style><rect width="1000" height="560" fill="${bg}"/>`);
      const f = `snaps/${scn.dataset.scn}-${i + 1}.png`;
      await sharp(Buffer.from(s)).png().toFile(f);
      out.push(f);
    }
  }
  console.log("errors:", errs.length ? errs : "none");
  console.log(out.join("\n"));
  w.close();
})();
