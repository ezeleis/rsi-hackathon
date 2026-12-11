# Power-Up Pip deck

`powerup-pip.pptx`: the fine-tuning × RSI pilot told as an animated story (19 slides, speaker notes on every slide).
`powerup-pip-preview.pdf`: a static preview (animations do not show in a PDF).

Rebuild (Node 18+, Python 3):

    npm install pptxgenjs sharp
    NODE_PATH=$PWD/node_modules PPTX_SKILL=<path to the pptx skill> node build.js $PWD/powerup-pip.pptx
    python3 animate.py powerup-pip.pptx anims.json

`art.js` draws every character and scene as SVG; `build.js` lays out the slides; `animate.py` adds the
slide transitions and the auto-playing entrance, emphasis and motion animations by object name.
Colours follow AE Studio's site palette (ink #0E0E10, paper #ECEAE5, orange #FF3C00).

## Scroll story

`powerup-pip-story.html`: the same story as one self-contained web page. The robots move as you scroll
(walk the detour road, slide between the forge pods as the gain lever rises, carry notes down the scroll chain,
fend off the workshop gremlin). Each chapter opens with its experiment number and a one-line summary. The Telephone Scrolls
and the Self-Edit Workshop need no buttons: each text step plays the next part (the scrolls advance the note round by round;
the workshop replays base Pip with no trace, with the trace and with a placebo, then Normal and SC50 Pip, each from the real pilot rates).
The text is written in a friendly, plain-language tone. Motion is eased toward the scroll position,
the robots swing their legs and arms only while they move, and the camera follows them along the detour road.

Below the story, **Inside the experiments** tells each experiment as one story, in four pinned, scroll-driven stages
plus reference cards:

1. **The story** (`stories.js`): an animated parable that gives the intuition (two museum guides; a night guard choosing
   her replacement; grandmother's recipe card copied by hand; a chef who edits his own cookbook).
2. **How it runs** (`scenes.js`): opens with the question, acts out the procedure step by step on real data, and closes
   with the verdict: every pre-registered prediction stamped per form.
3. A sideways-scrolling rail of real examples from the pilot run (`examples.json`, extracted from
   `outputs/kaggle/pilot/rsi_ft_out`), then where the data comes from and one real input item.
4. **What the run writes out**: a terminal types the real output files (folder tree, logs, rows, summaries, prediction
   tests) and highlights the fields that matter, with callouts.
5. The results charts (drawn on scroll) and the verdict table.

The stage engine and the animations live in `scenes.client.js` and `stories.client.js`; the styles in `scenes.css`.

Rebuild (needs `jsdom`; `snap.js` also needs `sharp`): `node gen_html.js powerup-pip-story.html && node smoke.js powerup-pip-story.html`.
`node scrolltest.js powerup-pip-story.html` scrolls through the scrolls and workshop chapters and prints what each step shows.
`node snap.js powerup-pip-story.html` renders every stage step to `snaps/*.png` for a layout check.
