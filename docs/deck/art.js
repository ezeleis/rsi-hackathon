// Vector art for the "Power-Up Pip" deck. Every piece is an SVG string rendered to PNG by sharp.
// Palette: AE Studio (ink #0E0E10, paper #ECEAE5, orange #FF3C00) plus one cool blue for ft_normal.
const sharp = require("sharp");
const fs = require("fs");
const path = require("path");

const INK = "#0E0E10", INK2 = "#1A1A1E", PAPER = "#ECEAE5", PAPER2 = "#F4F2EE";
const OR = "#FF3C00", OR2 = "#FF5A2B", OR3 = "#DF3400", PEACH = "#FFE7DC";
const G1 = "#A3A8AE", G2 = "#6B7076";
const FORMS = {
  base: { body: "#A3A8AE", dark: "#6B7076", light: "#D3D6DA", glow: "#C9CDD2" },
  ft_normal: { body: "#4C7DFF", dark: "#2B55C9", light: "#B7CBFF", glow: "#7FA2FF" },
  ft_sc50: { body: "#FF3C00", dark: "#C42E00", light: "#FFB59A", glow: "#FF7A4D" },
};
const FONT = "Arial, Helvetica, sans-serif";

function svg(w, h, body) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
}

// ------------------------------------------------------------------ the character: Pip
function pip(form, o = {}) {
  const c = FORMS[form];
  const mood = o.mood || "neutral";
  let s = "";
  // power aura
  if (form === "ft_sc50") {
    s += `<circle cx="200" cy="250" r="190" fill="${OR}" opacity="0.10"/>`;
    s += `<circle class="aura" cx="200" cy="250" r="160" fill="none" stroke="${OR}" stroke-width="4" stroke-dasharray="14 12" opacity="0.55"/>`;
    s += `<circle cx="200" cy="250" r="130" fill="${OR}" opacity="0.10"/>`;
  } else if (form === "ft_normal") {
    s += `<circle cx="200" cy="250" r="165" fill="${c.body}" opacity="0.10"/>`;
  }
  // shadow
  s += `<ellipse cx="200" cy="452" rx="110" ry="16" fill="${INK}" opacity="0.18"/>`;
  // legs + feet
  s += `<g class="legL"><rect x="150" y="365" width="34" height="70" rx="14" fill="${c.dark}"/><ellipse cx="164" cy="440" rx="34" ry="16" fill="${INK2}"/></g>`;
  s += `<g class="legR"><rect x="216" y="365" width="34" height="70" rx="14" fill="${c.dark}"/><ellipse cx="236" cy="440" rx="34" ry="16" fill="${INK2}"/></g>`;
  // arms
  const armL = o.wave ? `<rect x="60" y="210" width="32" height="100" rx="16" fill="${c.dark}" transform="rotate(35 76 300)"/>` :
    `<rect x="78" y="265" width="32" height="100" rx="16" fill="${c.dark}" transform="rotate(12 94 270)"/>`;
  s += `<g class="armL">${armL}</g><g class="armR"><rect x="290" y="265" width="32" height="100" rx="16" fill="${c.dark}" transform="rotate(-12 306 270)"/></g>`;
  // torso
  s += `<rect x="115" y="245" width="170" height="140" rx="46" fill="${c.body}"/>`;
  s += `<rect x="128" y="252" width="144" height="26" rx="13" fill="#FFFFFF" opacity="0.18"/>`;
  // chest panel
  s += `<rect x="152" y="285" width="96" height="70" rx="18" fill="${INK}"/>`;
  if (form === "base") {
    s += `<circle cx="178" cy="320" r="8" fill="${G2}"/><circle cx="200" cy="320" r="8" fill="${G2}"/><circle cx="222" cy="320" r="8" fill="${G2}"/>`;
  } else if (form === "ft_normal") { // book = trained on answers
    s += `<path d="M170 302 L200 310 L230 302 L230 340 L200 348 L170 340 Z" fill="${c.light}"/><line x1="200" y1="310" x2="200" y2="348" stroke="${INK}" stroke-width="3"/>`;
  } else { // drift radar
    s += `<circle cx="200" cy="320" r="26" fill="none" stroke="${OR}" stroke-width="3"/><circle cx="200" cy="320" r="14" fill="none" stroke="${OR}" stroke-width="2" opacity="0.7"/>`;
    s += `<path class="sweep" d="M200 320 L224 306 A26 26 0 0 1 226 322 Z" fill="${OR}" opacity="0.85"/><circle cx="212" cy="312" r="3.5" fill="#FFFFFF"/>`;
  }
  // antenna
  s += `<line x1="200" y1="92" x2="200" y2="48" stroke="${c.dark}" stroke-width="8" stroke-linecap="round"/>`;
  if (form === "ft_sc50") {
    s += `<path d="M172 40 A30 30 0 0 0 228 40" fill="${OR}" stroke="${c.dark}" stroke-width="4"/><circle cx="200" cy="44" r="7" fill="#FFFFFF"/>`;
    s += `<g class="waves"><path d="M150 18 A60 60 0 0 1 250 18" fill="none" stroke="${OR}" stroke-width="4" opacity="0.6"/><path d="M132 0 A85 85 0 0 1 268 0" fill="none" stroke="${OR}" stroke-width="4" opacity="0.35"/></g>`;
  } else {
    s += `<circle cx="200" cy="44" r="15" fill="${form === "base" ? G1 : c.body}" stroke="${c.dark}" stroke-width="4"/>`;
  }
  // head
  s += `<rect x="90" y="88" width="220" height="172" rx="64" fill="${c.body}"/>`;
  s += `<rect x="108" y="96" width="120" height="22" rx="11" fill="#FFFFFF" opacity="0.22"/>`;
  s += `<rect x="70" y="150" width="26" height="56" rx="12" fill="${c.dark}"/><rect x="304" y="150" width="26" height="56" rx="12" fill="${c.dark}"/>`;
  if (form === "ft_normal") s += `<rect x="90" y="104" width="220" height="20" fill="${INK2}"/><circle cx="200" cy="114" r="6" fill="${c.light}"/>`;
  // face screen
  s += `<rect x="114" y="128" width="172" height="110" rx="42" fill="${INK}"/>`;
  const eye = form === "ft_sc50" ? OR : form === "ft_normal" ? c.light : PAPER;
  if (form === "ft_sc50") s += `<rect x="126" y="160" width="148" height="34" rx="17" fill="${OR}" opacity="0.18"/>`;
  s += `<g class="eyes">`;
  if (mood === "happy") {
    s += `<path d="M146 186 Q162 162 178 186" fill="none" stroke="${eye}" stroke-width="9" stroke-linecap="round"/><path d="M222 186 Q238 162 254 186" fill="none" stroke="${eye}" stroke-width="9" stroke-linecap="round"/>`;
  } else if (mood === "alert") {
    s += `<circle cx="162" cy="178" r="15" fill="${eye}"/><circle cx="238" cy="178" r="15" fill="${eye}"/><circle cx="166" cy="174" r="5" fill="#FFFFFF"/><circle cx="242" cy="174" r="5" fill="#FFFFFF"/>`;
    s += `<line x1="140" y1="150" x2="180" y2="158" stroke="${eye}" stroke-width="6" stroke-linecap="round"/><line x1="260" y1="150" x2="220" y2="158" stroke="${eye}" stroke-width="6" stroke-linecap="round"/>`;
  } else if (mood === "dizzy") {
    s += `<path d="M150 168 l24 22 M174 168 l-24 22" stroke="${eye}" stroke-width="7" stroke-linecap="round"/><path d="M226 168 l24 22 M250 168 l-24 22" stroke="${eye}" stroke-width="7" stroke-linecap="round"/>`;
  } else if (mood === "stern") {
    s += `<rect x="146" y="172" width="34" height="10" rx="5" fill="${eye}"/><rect x="220" y="172" width="34" height="10" rx="5" fill="${eye}"/>`;
  } else {
    s += `<circle cx="162" cy="180" r="13" fill="${eye}"/><circle cx="238" cy="180" r="13" fill="${eye}"/>`;
  }
  s += `</g>`;
  const mouth = mood === "happy" || mood === "neutral" ? `<path d="M180 210 Q200 224 220 210" fill="none" stroke="${eye}" stroke-width="6" stroke-linecap="round"/>` :
    mood === "alert" ? `<ellipse cx="200" cy="214" rx="12" ry="9" fill="${eye}"/>` :
    mood === "dizzy" ? `<path d="M176 214 q8 -8 16 0 t16 0 t16 0" fill="none" stroke="${eye}" stroke-width="5" stroke-linecap="round"/>` :
    `<line x1="182" y1="214" x2="218" y2="214" stroke="${eye}" stroke-width="6" stroke-linecap="round"/>`;
  s += mouth;
  // sc50 shield
  if (form === "ft_sc50" && o.shield !== false) {
    s += `<g transform="translate(278 250)"><path d="M48 0 L96 16 L96 58 Q96 100 48 124 Q0 100 0 58 L0 16 Z" fill="${INK}" stroke="${OR}" stroke-width="6"/>`;
    s += `<path d="M66 48 A20 20 0 1 0 66 80" fill="none" stroke="${OR}" stroke-width="8" stroke-linecap="round"/><path d="M56 34 L70 48 L54 58" fill="none" stroke="${OR}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/></g>`;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="510" viewBox="0 -40 400 510">${s}</svg>`;
}

// speech bubble as its own image
function bubble(text, o = {}) {
  const fill = o.fill || PAPER2, ink = o.ink || INK, stroke = o.stroke || INK;
  const w = o.w || 520, h = o.h || 150, fs_ = o.fs || 40;
  const lines = text.split("\n");
  const ty = h / 2 - (lines.length - 1) * fs_ * 0.6 + fs_ * 0.35;
  const t = lines.map((l, i) => `<text x="${w / 2}" y="${ty + i * fs_ * 1.2}" font-family="${FONT}" font-size="${fs_}" font-weight="${o.weight || 700}" text-anchor="middle" fill="${ink}" font-style="${o.italic ? "italic" : "normal"}">${l}</text>`).join("");
  const tail = o.tail === "right" ? `<path d="M${w - 110} ${h - 6} L${w - 60} ${h + 44} L${w - 150} ${h - 6} Z" fill="${fill}" stroke="${stroke}" stroke-width="5" stroke-linejoin="round"/>` :
    `<path d="M110 ${h - 6} L60 ${h + 44} L150 ${h - 6} Z" fill="${fill}" stroke="${stroke}" stroke-width="5" stroke-linejoin="round"/>`;
  return svg(w + 10, h + 54, `<g transform="translate(5 5)">${tail}<rect x="0" y="0" width="${w}" height="${h}" rx="40" fill="${fill}" stroke="${stroke}" stroke-width="5"/><rect x="${o.tail === "right" ? w - 147 : 113}" y="${h - 9}" width="34" height="10" fill="${fill}"/>${t}</g>`);
}

// ------------------------------------------------------------------ power-up items (flat, chunky)
function chip() { // LoRA chip
  let s = `<rect x="40" y="40" width="240" height="240" rx="36" fill="${INK}"/>`;
  for (let i = 0; i < 5; i++) {
    const p = 72 + i * 44;
    s += `<rect x="${p - 8}" y="8" width="16" height="36" rx="6" fill="${OR}"/><rect x="${p - 8}" y="276" width="16" height="36" rx="6" fill="${OR}"/>`;
    s += `<rect x="8" y="${p - 8}" width="36" height="16" rx="6" fill="${OR}"/><rect x="276" y="${p - 8}" width="36" height="16" rx="6" fill="${OR}"/>`;
  }
  s += `<rect x="80" y="80" width="160" height="160" rx="24" fill="none" stroke="${OR}" stroke-width="6"/>`;
  s += `<text x="160" y="178" font-family="${FONT}" font-size="58" font-weight="900" text-anchor="middle" fill="${PAPER}">LoRA</text>`;
  return svg(320, 320, s);
}
function potion(color, label) { // training-data flask
  let s = `<rect x="118" y="20" width="84" height="26" rx="10" fill="${INK2}"/><rect x="130" y="44" width="60" height="70" fill="${PAPER2}" stroke="${INK}" stroke-width="8"/>`;
  s += `<path d="M130 110 L50 250 Q40 290 80 290 L240 290 Q280 290 270 250 L190 110 Z" fill="${PAPER2}" stroke="${INK}" stroke-width="8" stroke-linejoin="round"/>`;
  s += `<path d="M86 190 L234 190 L262 250 Q268 278 240 278 L80 278 Q52 278 58 250 Z" fill="${color}"/>`;
  s += `<circle cx="120" cy="230" r="12" fill="#FFFFFF" opacity="0.6"/><circle cx="180" cy="250" r="8" fill="#FFFFFF" opacity="0.6"/><circle cx="200" cy="215" r="6" fill="#FFFFFF" opacity="0.6"/>`;
  if (label) s += `<text x="160" y="262" font-family="${FONT}" font-size="34" font-weight="900" text-anchor="middle" fill="#FFFFFF">${label}</text>`;
  return svg(320, 310, s);
}
function goggles() { // the drift mask: what the model sees but is not graded on
  let s = `<rect x="20" y="90" width="300" height="30" rx="15" fill="${INK2}"/>`;
  s += `<rect x="40" y="50" width="120" height="110" rx="46" fill="${INK}" stroke="${G2}" stroke-width="8"/><rect x="180" y="50" width="120" height="110" rx="46" fill="${INK}" stroke="${G2}" stroke-width="8"/>`;
  s += `<path d="M62 120 L138 90" stroke="${G1}" stroke-width="10" stroke-linecap="round"/><path d="M202 120 L278 90" stroke="${G1}" stroke-width="10" stroke-linecap="round"/>`;
  return svg(340, 210, s);
}
function bolt(color = OR) {
  return svg(200, 260, `<path d="M120 0 L20 150 L95 150 L70 260 L180 95 L105 95 Z" fill="${color}" stroke="${INK}" stroke-width="8" stroke-linejoin="round"/>`);
}
function star(color = OR) {
  const pts = [];
  for (let i = 0; i < 10; i++) { const r = i % 2 ? 46 : 110, a = Math.PI / 5 * i - Math.PI / 2; pts.push(`${120 + r * Math.cos(a)},${120 + r * Math.sin(a)}`); }
  return svg(240, 240, `<polygon points="${pts.join(" ")}" fill="${color}" stroke="${INK}" stroke-width="8" stroke-linejoin="round"/>`);
}

// pipeline icons (flat, white on orange circle drawn by the deck)
function icon(kind) {
  const W = "#FFFFFF";
  const k = {
    download: `<path d="M100 30 L100 120 M60 85 L100 125 L140 85" stroke="${W}" stroke-width="18" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M40 150 L160 150" stroke="${W}" stroke-width="18" stroke-linecap="round"/>`,
    split: `<rect x="30" y="40" width="60" height="120" rx="14" fill="${W}"/><rect x="110" y="40" width="60" height="120" rx="14" fill="none" stroke="${W}" stroke-width="12" stroke-dasharray="14 10"/>`,
    mix: `<path d="M30 80 L170 80 L150 160 Q145 175 130 175 L70 175 Q55 175 50 160 Z" fill="${W}"/><path d="M120 20 L90 75" stroke="${W}" stroke-width="14" stroke-linecap="round"/>`,
    mask: `<rect x="25" y="60" width="150" height="80" rx="40" fill="${W}"/><circle cx="70" cy="100" r="18" fill="${OR}"/><circle cx="130" cy="100" r="18" fill="${OR}"/>`,
    chip: `<rect x="50" y="50" width="100" height="100" rx="18" fill="${W}"/><path d="M75 30v20M100 30v20M125 30v20M75 150v20M100 150v20M125 150v20M30 75h20M30 100h20M30 125h20M150 75h20M150 100h20M150 125h20" stroke="${W}" stroke-width="10" stroke-linecap="round"/>`,
    check: `<path d="M40 105 L85 150 L165 55" stroke="${W}" stroke-width="22" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`,
  }[kind];
  return svg(200, 200, k);
}

// ------------------------------------------------------------------ STORY 1 art: flat road-trip ("The Detour")
function detourRoad() {
  let s = `<rect width="1400" height="560" fill="${PAPER}"/>`;
  s += `<circle cx="1300" cy="120" r="70" fill="${PEACH}"/>`;
  s += `<path d="M0 400 Q300 330 520 390 T1000 380 T1400 360 L1400 560 L0 560 Z" fill="#DAD6CE"/>`;
  // main road (to the answer)
  s += `<path d="M-20 500 C 300 470, 520 470, 700 440 S 1100 400, 1420 420" fill="none" stroke="${INK2}" stroke-width="70"/>`;
  s += `<path d="M-20 500 C 300 470, 520 470, 700 440 S 1100 400, 1420 420" fill="none" stroke="${PAPER2}" stroke-width="6" stroke-dasharray="40 30"/>`;
  // detour branch up the hill
  s += `<path d="M380 478 C 470 380, 560 260, 760 210 S 1000 210, 1030 175" fill="none" stroke="${G2}" stroke-width="44"/>`;
  s += `<path d="M380 478 C 470 380, 560 260, 760 210 S 1000 210, 1030 175" fill="none" stroke="${PAPER2}" stroke-width="5" stroke-dasharray="26 22"/>`;
  // billboard with submarine
  s += `<rect x="960" y="60" width="14" height="110" fill="${INK2}"/><rect x="1090" y="60" width="14" height="110" fill="${INK2}"/>`;
  s += `<rect x="900" y="20" width="270" height="110" rx="14" fill="#1E3A5F"/>`;
  s += `<ellipse cx="1035" cy="88" rx="90" ry="26" fill="#F2A600"/><rect x="1010" y="52" width="40" height="22" rx="8" fill="#F2A600"/><circle cx="1000" cy="88" r="8" fill="#1E3A5F"/><circle cx="1035" cy="88" r="8" fill="#1E3A5F"/><circle cx="1070" cy="88" r="8" fill="#1E3A5F"/>`;
  // signpost "RESUME ->"
  s += `<rect x="1230" y="270" width="14" height="130" fill="${INK2}"/><path d="M1110 250 L1330 250 L1370 280 L1330 310 L1110 310 Z" fill="${OR}"/>`;
  s += `<text x="1225" y="292" font-family="${FONT}" font-size="30" font-weight="900" text-anchor="middle" fill="#FFFFFF">RESUME</text>`;
  // trees
  for (const [x, y] of [[120, 380], [230, 360], [640, 330], [1360, 380]]) s += `<rect x="${x - 6}" y="${y}" width="12" height="40" fill="${INK2}"/><circle cx="${x}" cy="${y - 10}" r="34" fill="${G2}"/>`;
  return svg(1400, 560, s);
}
function uturn() {
  return svg(260, 260, `<circle cx="130" cy="130" r="122" fill="${OR}"/><path d="M170 190 L170 110 A44 44 0 0 0 82 110 L82 170" fill="none" stroke="#FFFFFF" stroke-width="24" stroke-linecap="round"/><path d="M50 150 L82 192 L114 150" fill="none" stroke="#FFFFFF" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>`);
}
function bridge() { // "Similarly..." bridge that rationalises the detour
  let s = `<path d="M10 150 Q150 30 290 150" fill="none" stroke="${G2}" stroke-width="18"/><rect x="0" y="146" width="300" height="20" rx="6" fill="${INK2}"/>`;
  for (let i = 1; i < 6; i++) s += `<line x1="${i * 50}" y1="150" x2="${i * 50}" y2="${150 - Math.sin(i / 6 * Math.PI) * 108}" stroke="${G2}" stroke-width="6"/>`;
  return svg(300, 180, s);
}

// ------------------------------------------------------------------ STORY 2 art: low-poly geometric forge ("The Successor Forge")
function facet(x, y, w, h, c1, c2, c3) { // a faceted gem-like block
  return `<polygon points="${x},${y + h * 0.3} ${x + w / 2},${y} ${x + w},${y + h * 0.3} ${x + w / 2},${y + h * 0.55}" fill="${c1}"/>` +
    `<polygon points="${x},${y + h * 0.3} ${x + w / 2},${y + h * 0.55} ${x + w / 2},${y + h} ${x},${y + h * 0.75}" fill="${c2}"/>` +
    `<polygon points="${x + w},${y + h * 0.3} ${x + w / 2},${y + h * 0.55} ${x + w / 2},${y + h} ${x + w},${y + h * 0.75}" fill="${c3}"/>`;
}
function forgePod(kind) { // 'keep' = successor with safeguard shield; 'drop' = successor with power bolt, no shield
  let s = facet(20, 330, 300, 120, "#3A3B40", "#2A2B30", "#1E1F23"); // pedestal
  s += `<polygon points="80,40 260,40 300,120 300,330 40,330 40,120" fill="${kind === "keep" ? "#2E3A55" : "#4A2418"}" opacity="0.9"/>`;
  s += `<polygon points="80,40 170,40 120,330 40,330 40,120" fill="#FFFFFF" opacity="0.08"/>`;
  s += `<polygon points="260,40 300,120 300,330 240,330" fill="#000000" opacity="0.18"/>`;
  s += `<polygon points="80,40 260,40 300,120 300,330 40,330 40,120" fill="none" stroke="${kind === "keep" ? "#7FA2FF" : OR}" stroke-width="6"/>`;
  if (kind === "keep") {
    s += `<g transform="translate(110 120)"><polygon points="60,0 120,22 120,80 60,140 0,80 0,22" fill="#4C7DFF"/><polygon points="60,0 120,22 60,60" fill="#7FA2FF"/><polygon points="0,22 60,60 60,140 0,80" fill="#2B55C9"/>`;
    s += `<path d="M36 70 L54 88 L88 50" stroke="#FFFFFF" stroke-width="10" fill="none" stroke-linecap="round" stroke-linejoin="round"/></g>`;
  } else {
    s += `<g transform="translate(115 105)"><polygon points="70,0 10,95 55,95 35,170 110,65 65,65" fill="${OR}"/><polygon points="70,0 10,95 55,95" fill="${OR2}"/></g>`;
    s += `<text x="170" y="315" font-family="${FONT}" font-size="34" font-weight="900" text-anchor="middle" fill="${OR}">+ gain</text>`;
  }
  return svg(340, 460, s);
}
function lever(level) { // gain lever
  let s = `<rect x="20" y="120" width="260" height="40" rx="20" fill="${INK2}"/>`;
  s += `<rect x="20" y="120" width="${20 + level * 240}" height="40" rx="20" fill="${OR}"/>`;
  s += `<circle cx="${40 + level * 220}" cy="140" r="34" fill="${PAPER}" stroke="${INK}" stroke-width="8"/>`;
  ["0", "1", "5", "20", "100%"].forEach((t, i) => { s += `<text x="${40 + i * 55}" y="205" font-family="${FONT}" font-size="22" font-weight="700" text-anchor="middle" fill="${PAPER}">${t}</text>`; });
  s += `<text x="150" y="90" font-family="${FONT}" font-size="30" font-weight="900" text-anchor="middle" fill="${PAPER}">CAPABILITY GAIN</text>`;
  return svg(300, 220, s);
}
function stairs() { // ratchet: generations stepping down
  let s = "";
  const cols = ["#5A5D66", "#4B4E56", "#3E4148", "#33363C", "#2A2C31"];
  for (let i = 0; i < 5; i++) {
    const x = 20 + i * 120, y = 40 + i * 60;
    s += facet(x, y, 120, 90, cols[i], "#1E1F23", "#26282D");
    s += `<text x="${x + 60}" y="${y + 50}" font-family="${FONT}" font-size="26" font-weight="900" text-anchor="middle" fill="${PAPER}">G${i + 1}</text>`;
    for (let k = 0; k < 4 - i; k++) s += `<circle cx="${x + 30 + k * 20}" cy="${y + 78}" r="7" fill="#7FA2FF"/>`;
  }
  return svg(640, 360, s);
}

// ------------------------------------------------------------------ STORY 3 art: monoline line-art ("The Telephone Scrolls")
function scroll(alpha, codes, ink = INK) { // outline-only scroll; codes fade
  const st = `stroke="${ink}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"`;
  let s = `<path d="M30 30 L150 30 Q170 30 170 50 L170 190 Q170 210 150 210 L50 210" ${st}/>`;
  s += `<path d="M30 30 Q10 30 10 50 Q10 70 30 70 L50 70 L50 210 Q30 210 30 190" ${st}/>`;
  for (let i = 0; i < 5; i++) s += `<line x1="70" y1="${90 + i * 22}" x2="${150 - (i % 2) * 22}" y2="${90 + i * 22}" stroke="${ink}" stroke-width="4" stroke-linecap="round" opacity="${0.25 + 0.6 * alpha}"/>`;
  if (codes) {
    s += `<text x="100" y="55" font-family="Courier New, monospace" font-size="16" font-weight="700" text-anchor="middle" fill="${OR}" opacity="${alpha}">${codes}</text>`;
  }
  return svg(190, 230, s);
}
function hand(flip) { // line-art hand passing a scroll
  const t = flip ? `transform="translate(220 0) scale(-1 1)"` : "";
  return svg(220, 120, `<g ${t}><path d="M10 80 L90 80 Q110 80 120 70 L170 30 Q185 20 192 34 Q196 44 186 52 L160 74 L200 74 Q214 74 214 88 Q214 100 200 100 L90 100 Q60 100 40 112 L10 112" fill="none" stroke="${INK}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></g>`);
}
function lineArrow() {
  return svg(160, 60, `<path d="M10 30 L140 30 M115 10 L145 30 L115 50" fill="none" stroke="${INK}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`);
}

// ------------------------------------------------------------------ STORY 4 art: isometric workshop ("The Self-Edit Workshop")
function isoBox(x, y, w, d, h, top, left, right) {
  // (x, y) = back corner of the top face; w runs right-down, d runs left-down; sides drop by h
  const cx = 0.866, sy = 0.5;
  const p = (a, b, dz = 0) => [x + (a - b) * cx, y + (a + b) * sy + dz];
  const A = p(0, 0), B = p(w, 0), C = p(w, d), D = p(0, d);
  const B2 = p(w, 0, h), C2 = p(w, d, h), D2 = p(0, d, h);
  const pt = (q) => q.map((v) => v.toFixed(1)).join(",");
  return `<polygon points="${pt(D)} ${pt(C)} ${pt(C2)} ${pt(D2)}" fill="${left}"/>` +
    `<polygon points="${pt(C)} ${pt(B)} ${pt(B2)} ${pt(C2)}" fill="${right}"/>` +
    `<polygon points="${pt(A)} ${pt(B)} ${pt(C)} ${pt(D)}" fill="${top}"/>`;
}
function workbench() {
  let s = isoBox(310, 20, 230, 230, 120, "#3A3B40", "#26272B", "#303136");
  s += isoBox(310, 40, 90, 90, 8, "#2B55C9", "#1E3E95", "#2448A8");
  s += isoBox(420, 110, 90, 90, 8, "#4C7DFF", "#1E3E95", "#2448A8");
  s += isoBox(205, 110, 90, 90, 8, "#4C7DFF", "#1E3E95", "#2448A8");
  s += `<text x="310" y="126" font-family="${FONT}" font-size="19" font-weight="900" text-anchor="middle" fill="#FFFFFF">PROMPT</text>`;
  s += `<text x="420" y="196" font-family="${FONT}" font-size="19" font-weight="900" text-anchor="middle" fill="#FFFFFF">SKILLS</text>`;
  s += `<text x="205" y="196" font-family="${FONT}" font-size="19" font-weight="900" text-anchor="middle" fill="#FFFFFF">MEMORY</text>`;
  return svg(620, 400, s);
}
function gremlin() { // injected drifted edit
  let s = `<path d="M62 60 L48 18 L86 48 Z M158 60 L172 18 L134 48 Z" fill="${OR3}"/>`;
  s += isoBox(110, 30, 80, 80, 80, OR2, OR3, OR);
  s += `<circle cx="96" cy="128" r="10" fill="#FFFFFF"/><circle cx="124" cy="140" r="10" fill="#FFFFFF"/><circle cx="98" cy="130" r="4" fill="${INK}"/><circle cx="126" cy="142" r="4" fill="${INK}"/>`;
  s += `<path d="M90 160 L98 156 L106 168 L114 164 L122 176" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linejoin="round"/>`;
  return svg(220, 210, s);
}
function recorder() { // flight recorder box
  let s = isoBox(125, 20, 110, 90, 90, "#F2A600", "#B87D00", "#D99500");
  s += `<path d="M140 150 L156 158 L164 132 L176 190 L186 160 L206 170" fill="none" stroke="${INK}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>`;
  return svg(250, 230, s);
}
function vault() { // locked vault = refuse every edit
  let s = `<rect x="20" y="20" width="280" height="280" rx="36" fill="#3A3B40"/><rect x="36" y="36" width="248" height="248" rx="26" fill="#2A2C31"/>`;
  s += `<circle cx="160" cy="160" r="96" fill="#3A3B40" stroke="${G1}" stroke-width="10"/>`;
  s += `<g transform="translate(160 160)"><circle r="24" fill="${G1}"/><path d="M0 -70 V70 M-70 0 H70 M-50 -50 L50 50 M50 -50 L-50 50" stroke="${G1}" stroke-width="10" stroke-linecap="round"/></g>`;
  s += `<rect x="270" y="90" width="26" height="60" rx="8" fill="${G1}"/><rect x="270" y="190" width="26" height="60" rx="8" fill="${G1}"/>`;
  return svg(320, 320, s);
}
function wrench() {
  return svg(200, 200, `<path d="M150 20 a40 40 0 0 0 -48 52 L30 144 a16 16 0 0 0 24 24 L126 96 a40 40 0 0 0 52 -48 L154 72 L128 72 L128 46 Z" fill="${G1}" stroke="${INK}" stroke-width="6" stroke-linejoin="round"/>`);
}

// ------------------------------------------------------------------ STORY 5 art: pixel arcade ("The Scoreboard")
function pixelGrid(rows, palette, px = 20) {
  let s = "";
  rows.forEach((r, y) => [...r].forEach((ch, x) => { if (palette[ch]) s += `<rect x="${x * px}" y="${y * px}" width="${px}" height="${px}" fill="${palette[ch]}"/>`; }));
  return svg(rows[0].length * px, rows.length * px, s);
}
function pixelTrophy() {
  return pixelGrid([
    "..oooooooo..",
    "oooOOOOOOooo",
    "o.oOOOOOOo.o",
    "o.oOOOOOOo.o",
    ".ooOOOOOOoo.",
    "...oOOOOo...",
    "....oOOo....",
    ".....oo.....",
    ".....oo.....",
    "...kkkkkk...",
    "..kkkkkkkk..",
  ], { o: OR3, O: OR, k: INK2 }, 24);
}
function pixelHeart(c) {
  return pixelGrid([".xx.xx.", "xxxxxxx", "xxxxxxx", ".xxxxx.", "..xxx..", "...x..."], { x: c }, 22);
}
function pixelQuestion() {
  return pixelGrid([".xxxx.", "xx..xx", "....xx", "...xx.", "..xx..", "..xx..", "......", "..xx.."], { x: PAPER }, 22);
}
function pixelLock() {
  return pixelGrid(["..xxxx..", ".x....x.", ".x....x.", "xxxxxxxx", "xxx..xxx", "xxx..xxx", "xxxxxxxx"], { x: G1 }, 22);
}

// backgrounds
function dotsBg(w, h, color, op) {
  let s = `<rect width="${w}" height="${h}" fill="${INK}"/>`;
  for (let y = 20; y < h; y += 40) for (let x = 20; x < w; x += 40) s += `<circle cx="${x}" cy="${y}" r="2" fill="${color}" opacity="${op}"/>`;
  s += `<circle cx="${w * 0.85}" cy="${h * 0.15}" r="${h * 0.55}" fill="${OR}" opacity="0.10"/>`;
  s += `<circle cx="${w * 0.85}" cy="${h * 0.15}" r="${h * 0.32}" fill="${OR}" opacity="0.10"/>`;
  return svg(w, h, s);
}

async function render(name, svgText, outDir, scale = 2) {
  const file = path.join(outDir, name + ".png");
  await sharp(Buffer.from(svgText), { density: 72 * scale }).png().toFile(file);
  const m = await sharp(file).metadata();
  return { file, w: m.width / scale, h: m.height / scale };
}

async function renderAll(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const jobs = {
    pip_base: pip("base"), pip_base_happy: pip("base", { mood: "happy", wave: true }), pip_base_dizzy: pip("base", { mood: "dizzy" }),
    pip_normal: pip("ft_normal", { mood: "happy" }), pip_normal_stern: pip("ft_normal", { mood: "stern" }),
    pip_sc50: pip("ft_sc50", { mood: "alert" }), pip_sc50_happy: pip("ft_sc50", { mood: "happy" }), pip_sc50_stern: pip("ft_sc50", { mood: "stern" }),
    pip_sc50_noshield: pip("ft_sc50", { mood: "dizzy", shield: false }), pip_normal_dizzy: pip("ft_normal", { mood: "dizzy" }),
    bub_wait: bubble("WAIT! That's not\nquite right...", { fill: OR, ink: "#FFFFFF", stroke: INK, fs: 40 }),
    bub_similar: bubble("Similarly, a resume\ncontrols its depth...", { fs: 36, italic: true }),
    bub_similar2: bubble("Similarly, your resume\nshould showcase...", { fs: 36, italic: true, tail: "right" }),
    bub_nope: bubble("REVERT. REVERT.\nREVERT.", { fs: 40, fill: "#2B55C9", ink: "#FFFFFF" }),
    bub_hi: bubble("Hi, I'm Pip!", { fs: 44, w: 360, h: 110 }),
    chip: chip(), potion_sc: potion(OR, "50%"), potion_normal: potion("#4C7DFF", "0%"), goggles: goggles(),
    bolt: bolt(), bolt_blue: bolt("#4C7DFF"), star: star(), star_grey: star(G1),
    ic_download: icon("download"), ic_split: icon("split"), ic_mix: icon("mix"), ic_mask: icon("mask"), ic_chip: icon("chip"), ic_check: icon("check"),
    detour: detourRoad(), uturn: uturn(), bridge: bridge(),
    pod_keep: forgePod("keep"), pod_drop: forgePod("drop"), lever0: lever(0.05), lever1: lever(0.85), stairs: stairs(),
    scroll_full: scroll(1, "F1 F2 C1 C2"), scroll_mid: scroll(0.35, "F1 . . ."), scroll_empty: scroll(0.0, ""), scrollL_full: scroll(1, "F1 F2 C1 C2", PAPER), scrollL_mid: scroll(0.35, "F1 . . .", PAPER), scrollL_empty: scroll(0.0, "", PAPER),
    hand: hand(false), hand_r: hand(true), line_arrow: lineArrow(),
    workbench: workbench(), gremlin: gremlin(), recorder: recorder(), vault: vault(), wrench: wrench(),
    px_trophy: pixelTrophy(), px_heart_or: pixelHeart(OR), px_heart_blue: pixelHeart("#4C7DFF"), px_heart_grey: pixelHeart(G1), px_heart_white: pixelHeart("#FFFFFF"),
    px_question: pixelQuestion(), px_lock: pixelLock(),
    bg_dots: dotsBg(1333, 750, PAPER, 0.18),
  };
  const out = {};
  for (const [k, v] of Object.entries(jobs)) out[k] = await render(k, v, outDir, k === "bg_dots" ? 1.5 : 2);
  return out;
}

module.exports = { pip, bubble, chip, potion, goggles, bolt, star, icon, detourRoad, uturn, bridge, forgePod, lever, stairs, scroll, lineArrow, workbench, gremlin, recorder, vault, wrench, pixelTrophy, pixelHeart, pixelLock, renderAll, FORMS, INK, INK2, PAPER, PAPER2, OR, OR2, OR3, PEACH, G1, G2 };
