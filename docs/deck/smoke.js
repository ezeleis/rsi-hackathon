const { JSDOM } = require("jsdom");
const html = require("fs").readFileSync(process.argv[2] || "web/index.html", "utf8");
const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true });
const w = dom.window, errs = [];
w.console.error = (...a) => errs.push(a.join(" "));
w.matchMedia = () => ({ matches: false });
w.SVGElement.prototype.getTotalLength = function () { return 1000; };
w.SVGElement.prototype.getPointAtLength = function (l) { return { x: l * 1.4, y: 400 - l * 0.2 }; };
w.SVGElement.prototype.getBBox = function () { return { x: 0, y: 0, width: 1, height: 1 }; };
let top = 0;
w.Element.prototype.getBoundingClientRect = function () { return { top: -top, bottom: 4000 - top, height: 4000, left: 0, width: 1000 }; };
Object.defineProperty(w.SVGElement.prototype, "transform", { get() { return { baseVal: { consolidate: () => ({ matrix: { e: 10, f: 20 } }) } }; } });
const all = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const code = all.sort((a, b) => b.length - a.length)[0];
w.IntersectionObserver = class { constructor(cb) { this.cb = cb; } observe(el) { this.cb([{ isIntersecting: true, target: el }], this); } unobserve() {} disconnect() {} };
try { w.eval(code); } catch (e) { errs.push("boot: " + e.message); }
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
for (const t of [0, 400, 1200, 2000, 2600, 3000]) { top = t; w.dispatchEvent(new w.Event("scroll")); await wait(250); }
for (const t of [700, 1500, 2300, 3000]) { top = t; w.dispatchEvent(new w.Event("resize")); await wait(250); }
await wait(2500);
console.log("charts drawn:", w.document.querySelectorAll("#inside svg").length, "| rise in:", w.document.querySelectorAll("#inside .in").length);
console.log("errors:", errs.length ? errs : "none");
console.log("workshop:", w.document.getElementById("w-now").textContent, "| log rounds:", w.document.querySelectorAll("#w-log li").length, "| tally:", w.document.getElementById("w-tally").textContent.slice(0, 80));
console.log("scroll note:", w.document.getElementById("t-note").textContent.slice(0, 50));
console.log("round text:", w.document.getElementById("w-round").textContent, "| gain:", w.document.getElementById("f-gain").textContent);
w.close();
})();
