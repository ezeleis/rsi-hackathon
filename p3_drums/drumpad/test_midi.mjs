// Tests the pure buildMidi(events, bpm) function embedded in index.html.
// Run:  node p3_drums/drumpad/test_midi.mjs [--write out.mid]
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, "index.html"), "utf8");
const m = html.match(/^\/\/ BEGIN buildMidi\r?\n([\s\S]*?)^\/\/ END buildMidi\r?$/m);
assert.ok(m, "BEGIN/END buildMidi markers not found in index.html");
const src = m[1];
assert.ok(!/\b(document|window|performance|navigator)\b/.test(src), "buildMidi must not touch the DOM");
const buildMidi = new Function('"use strict";\n' + src + "\nreturn buildMidi;")();

const hex = (u8) => Array.from(u8, (b) => b.toString(16).padStart(2, "0").toUpperCase()).join(" ");
let n = 0;
const ok = (name) => console.log(`ok ${++n} - ${name}`);

const HEAD = "4D 54 68 64 00 00 00 06 00 00 00 01 01 E0"; // MThd, len 6, format 0, 1 track, 480
const TEMPO_100 = "00 FF 51 03 09 27 C0";                 // 600000 us per quarter
const TIMESIG = "00 FF 58 04 04 02 18 08";                // 4/4
const EOT = "00 FF 2F 00";

// 1. empty list: valid file with only meta events (track length 19 = 0x13)
{
  const out = buildMidi([], 100);
  assert.ok(out instanceof Uint8Array);
  assert.equal(hex(out), [HEAD, "4D 54 72 6B 00 00 00 13", TEMPO_100, TIMESIG, EOT].join(" "));
  ok("empty list -> header + tempo + time signature + end of track");
}

// 2. header and tempo meta event
{
  const out = buildMidi([{ pitch: 36, velocity: 100, t_ms: 0 }], 100);
  assert.equal(hex(out.slice(0, 14)), HEAD);
  assert.equal(hex(out.slice(14, 18)), "4D 54 72 6B");
  assert.equal(hex(out.slice(22, 29)), TEMPO_100);
  assert.equal(hex(out.slice(29, 37)), TIMESIG);
  ok("MThd format 0 / 1 track / division 480, tempo FF 51 03 09 27 C0, time sig 4/4");
  // 3. kick at t=0: note-on 99 24 64 with delta 0, note-off 60 ticks later
  assert.equal(hex(out.slice(37)), "00 99 24 64 3C 89 24 00 " + EOT);
  ok("kick at t=0 -> 00 99 24 64, note-off 3C 89 24 00, end of track");
  assert.equal(hex(buildMidi([{ pitch: 36, velocity: 100, t_ms: 0 }], 120).slice(22, 29)), "00 FF 51 03 07 A1 20");
  ok("tempo for 120 BPM -> 07 A1 20");
}

// 4. three events. 100 BPM: 600 ms = 480 ticks, 900 ms = 720 ticks.
//    kick on @0, off @60; snare on @480 -> delta 420 = 83 24; off @540;
//    closed hat (vel 50) on @720 -> delta 180 = 81 34; off @780. Track length 45 = 0x2D.
const three = [
  { pitch: 36, velocity: 100, t_ms: 0 },
  { pitch: 38, velocity: 100, t_ms: 600 },
  { pitch: 42, velocity: 50, t_ms: 900 },
];
const THREE_HEX = [
  HEAD, "4D 54 72 6B 00 00 00 2D", TEMPO_100, TIMESIG,
  "00 99 24 64", "3C 89 24 00",
  "83 24 99 26 64", "3C 89 26 00",
  "81 34 99 2A 32", "3C 89 2A 00",
  EOT,
].join(" ");
{
  assert.equal(hex(buildMidi(three, 100)), THREE_HEX);
  ok("second event at 600 ms -> delta 83 24 (480 ticks minus the 60-tick note-off); full file matches literal bytes");
}

// 5. out-of-order input gives the same bytes
{
  const shuffled = [three[2], three[0], three[1]];
  assert.equal(hex(buildMidi(shuffled, 100)), THREE_HEX);
  assert.deepEqual(shuffled.map((e) => e.pitch), [42, 36, 38], "input array must not be mutated");
  ok("out-of-order input -> identical bytes, input not mutated");
}

// 6. simultaneous events: both note-ons at delta 0, lower pitch first, either input order
{
  const a = buildMidi([{ pitch: 42, velocity: 100, t_ms: 0 }, { pitch: 36, velocity: 100, t_ms: 0 }], 100);
  const b = buildMidi([{ pitch: 36, velocity: 100, t_ms: 0 }, { pitch: 42, velocity: 100, t_ms: 0 }], 100);
  assert.equal(hex(a.slice(37)), "00 99 24 64 00 99 2A 64 3C 89 24 00 00 89 2A 00 " + EOT);
  assert.equal(hex(a), hex(b));
  ok("simultaneous events -> zero deltas, deterministic order");
}

// 7. variable-length quantities: 1, 2 and 3 byte deltas
{
  // 100 BPM: 158.75 ms = 127 ticks (7F), 160 ms = 128 ticks (81 00), 60000 ms = 48000 ticks (82 F7 00)
  assert.equal(hex(buildMidi([{ pitch: 36, velocity: 100, t_ms: 158.75 }], 100).slice(37, 41)), "7F 99 24 64");
  assert.equal(hex(buildMidi([{ pitch: 36, velocity: 100, t_ms: 160 }], 100).slice(37, 42)), "81 00 99 24 64");
  assert.equal(hex(buildMidi([{ pitch: 36, velocity: 100, t_ms: 60000 }], 100).slice(37, 43)), "82 F7 00 99 24 64");
  ok("variable-length deltas 7F / 81 00 / 82 F7 00");
}

// 8. same pitch re-hit after 30 ticks (37.5 ms): first note is cut at the re-hit, off before on
{
  const out = buildMidi([{ pitch: 38, velocity: 50, t_ms: 0 }, { pitch: 38, velocity: 100, t_ms: 37.5 }], 100);
  assert.equal(hex(out.slice(37)), "00 99 26 32 1E 89 26 00 00 99 26 64 3C 89 26 00 " + EOT);
  ok("fast re-hit of one pitch -> earlier note shortened, no overlapping notes");
}

// 9. negative time is clamped to tick 0; bad bpm throws
{
  assert.equal(hex(buildMidi([{ pitch: 36, velocity: 100, t_ms: -40 }], 100).slice(37, 41)), "00 99 24 64");
  assert.throws(() => buildMidi([], 0));
  assert.throws(() => buildMidi([], "abc"));
  ok("negative t_ms clamped to tick 0; invalid bpm throws");
}

const w = process.argv.indexOf("--write");
if (w !== -1 && process.argv[w + 1]) {
  writeFileSync(process.argv[w + 1], buildMidi(three, 100));
  console.log("wrote three-event file to " + process.argv[w + 1]);
}
console.log(`all ${n} tests passed`);
