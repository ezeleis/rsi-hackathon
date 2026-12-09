# Drum pad

Keyboard drum pad with metronome, recording, and MIDI + JSON export. One file, no install, no network.

**Open:** double-click `index.html` (Chrome or Edge). Audio starts on the first key press or click.

**Play:** home row `A S D F G H J K L` = kick, snare, closed hat, open hat, low tom, mid tom,
high tom, crash, ride at velocity 100. The row above, `Q W E R T Y U I O`, plays the same voices
at velocity 50 (ghost notes). Keys are matched by physical position; pads are also clickable.

**Record:**
1. Set BPM (50-200, default 100). Press **Record**: four count-in clicks, then play from beat 1.
2. **Stop** ends the take. **Clear** discards it. Record again replaces the take (asks first if not exported).
3. **Export** saves `drumpad-YYYYMMDD-takeNN.mid` and `.json` (allow multiple downloads if asked); `NN` restarts at 01 on reload.

**Files:** the `.mid` is format 0, 480 ticks/quarter, 4/4, channel 10, GM pitches, 60-tick notes,
tempo = the BPM the take was recorded at. The `.json` holds the raw `{voice, velocity, t_ms}` events
and the BPM; `t_ms` is measured from beat 1 after the count-in. Nothing is quantised.

**Limits:** two fixed velocity levels only; keyboard timing jitters by several milliseconds.
Hits up to 100 ms before beat 1 are kept (negative `t_ms` in the JSON, tick 0 in the MIDI);
earlier count-in hits are not recorded. Use wired headphones/speakers: Bluetooth adds click latency.

**Test:** `node p3_drums/drumpad/test_midi.mjs` checks the MIDI bytes of `buildMidi(events, bpm)`.
