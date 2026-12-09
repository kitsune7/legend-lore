"""Build the CS 6352 final presentation as one self-contained HTML file (charts are inline SVG).

Output:  presentation.html  (open in a browser: F fullscreen, -> / <- move, R reveal, N notes)
PDF:     browser Print -> "Save as PDF" (13.333 x 7.5 in pages, one slide per page)

Yellow TEAM boxes = gaps to fill.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs/presentation.html"
ROSTER, BASE, MUTED = "#008ba3", "#c27c0e", "#8a9a9e"   # validated pair (dataviz validator, surface #fffdf8)
INK, INK2 = "#18313b", "#5d6f73"


# ---------------------------------------------------------------- charts (inline SVG)
def grouped_bars(groups, series, w=760, h=380, ymax=100):
    """groups: [label]; series: [(name, color, [values per group])]. Bars start at 0, values on top."""
    ml, mr, mt, mb = 48, 12, 40, 46
    pw, ph = w - ml - mr, h - mt - mb
    n, k = len(groups), len(series)
    gw = pw / n
    bw = min(56, (gw * 0.7) / k)
    y = lambda v: mt + ph * (1 - v / ymax)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" font-family="Helvetica Neue, Arial" >']
    for t in range(0, ymax + 1, 25):   # recessive grid
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#e3e8e8" stroke-width="1"/>'
                   f'<text x="{ml - 8}" y="{y(t) + 4:.1f}" text-anchor="end" font-size="12" fill="{INK2}">{t}%</text>')
    for gi, g in enumerate(groups):
        x0 = ml + gi * gw + (gw - k * bw - (k - 1) * 4) / 2
        for si, (name, color, vals) in enumerate(series):
            v = vals[gi]
            x = x0 + si * (bw + 4)
            top = y(v)
            out.append(f'<path d="M{x:.1f},{y(0):.1f} V{top + 4:.1f} q0,-4 4,-4 h{bw - 8:.1f} q4,0 4,4 V{y(0):.1f} Z" fill="{color}">'
                       f'<title>{name} — {g}: {v:.1f}%</title></path>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{top - 6:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="{INK}">{v:.1f}%</text>')
        out.append(f'<text x="{ml + gi * gw + gw / 2:.1f}" y="{h - mb + 22}" text-anchor="middle" font-size="15" fill="{INK}">{g}</text>')
    out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{INK2}" stroke-width="1"/>')
    lx = ml   # legend (>= 2 series)
    for name, color, _ in series:
        out.append(f'<rect x="{lx}" y="8" width="14" height="14" rx="3" fill="{color}"/>'
                   f'<text x="{lx + 20}" y="20" font-size="14" fill="{INK}">{name}</text>')
        lx += 30 + 8.2 * len(name)
    out.append("</svg>")
    return "".join(out)


def dumbbell(rows, w=620, h=330, lo=40, hi=100):
    """rows: [(label, baseline, ours)] -> one line per row, baseline dot -> our dot."""
    ml, mr, mt, mb = 150, 60, 36, 34
    pw = w - ml - mr
    rh = (h - mt - mb) / len(rows)
    x = lambda v: ml + pw * (v - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" font-family="Helvetica Neue, Arial">']
    for t in range(lo, hi + 1, 20):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt - 6}" y2="{h - mb}" stroke="#e3e8e8"/>'
                   f'<text x="{x(t):.1f}" y="{h - mb + 18}" text-anchor="middle" font-size="12" fill="{INK2}">{t}%</text>')
    for i, (lab, b, o) in enumerate(rows):
        cy = mt + rh * (i + 0.5)
        out.append(f'<text x="{ml - 12}" y="{cy + 5:.1f}" text-anchor="end" font-size="15" fill="{INK}">{lab}</text>'
                   f'<line x1="{x(b):.1f}" x2="{x(o):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="#c9d4d4" stroke-width="3"/>'
                   f'<circle cx="{x(b):.1f}" cy="{cy:.1f}" r="8" fill="{BASE}" stroke="#fffdf8" stroke-width="2"><title>{lab} — clustering: {b:.1f}%</title></circle>'
                   f'<circle cx="{x(o):.1f}" cy="{cy:.1f}" r="8" fill="{ROSTER}" stroke="#fffdf8" stroke-width="2"><title>{lab} — roster matching: {o:.1f}%</title></circle>'
                   f'<text x="{x(o) + 14:.1f}" y="{cy + 5:.1f}" font-size="14" font-weight="700" fill="{INK}">{o:.0f}%</text>')
    out.append(f'<circle cx="{ml}" cy="14" r="7" fill="{BASE}"/><text x="{ml + 12}" y="19" font-size="14" fill="{INK}">Clustering (current)</text>'
               f'<circle cx="{ml + 190}" cy="14" r="7" fill="{ROSTER}"/><text x="{ml + 202}" y="19" font-size="14" fill="{INK}">Roster matching</text>')
    out.append("</svg>")
    return "".join(out)


def hbars(rows, color=ROSTER, w=560, h=300, unit="s", vmax=None, highlight=None):
    """Single-series horizontal bars (no legend; the title names the series)."""
    ml, mr, mt, mb = 120, 70, 8, 8
    vmax = vmax or max(v for _, v in rows)
    rh = (h - mt - mb) / len(rows)
    bh = min(26, rh * 0.62)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" font-family="Helvetica Neue, Arial">']
    for i, (lab, v) in enumerate(rows):
        cy = mt + rh * (i + 0.5)
        bw = max(2, (w - ml - mr) * v / vmax)
        c = color if (highlight is None or lab in highlight) else MUTED
        out.append(f'<text x="{ml - 10}" y="{cy + 5:.1f}" text-anchor="end" font-size="15" fill="{INK}">{lab}</text>'
                   f'<path d="M{ml},{cy - bh / 2:.1f} h{bw - 4:.1f} q4,0 4,4 v{bh - 8:.1f} q0,4 -4,4 h{-(bw - 4):.1f} Z" fill="{c}">'
                   f'<title>{lab}: {v:g}{unit}</title></path>'
                   f'<text x="{ml + bw + 8:.1f}" y="{cy + 5:.1f}" font-size="14" font-weight="700" fill="{INK}">{v:g}{unit}</text>')
    out.append("</svg>")
    return "".join(out)


def share_bars(rows, w=600, h=330):
    """rows: [(clip, dm_share, [player shares])] -> one 100% bar per clip: DM | players >= 5% | players < 5%."""
    C_DM, C_ACT, C_QUIET = "#2f5560", "#6f9aa4", "#b9ced3"
    ml, mr, mt, mb = 104, 84, 40, 8
    pw = w - ml - mr
    rh = (h - mt - mb) / len(rows)
    bh = min(30, rh * 0.62)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" font-family="Helvetica Neue, Arial">']
    for lx, (c, lab) in zip((ml, ml + 62, ml + 236), ((C_DM, "DM"), (C_ACT, "player ≥ 5% of talk"), (C_QUIET, "quiet player < 5%"))):
        out.append(f'<rect x="{lx}" y="8" width="15" height="15" rx="3" fill="{c}" stroke="#9fb3b6" stroke-width=".5"/>'
                   f'<text x="{lx + 21}" y="21" font-size="15" fill="{INK}">{lab}</text>')
    for i, (clip, dm, players) in enumerate(rows):
        cy = mt + rh * (i + 0.5)
        x = ml
        segs = [(dm, C_DM, "DM")] + [(v, C_ACT if v >= 5 else C_QUIET, "player") for v in sorted(players, reverse=True)]
        for v, c, who in segs:
            sw = pw * v / 100
            if sw > 0.5:
                stroke = ' stroke="#7f9ca2" stroke-width="0.8"' if c == C_QUIET else ''
                out.append(f'<rect x="{x:.1f}" y="{cy - bh / 2:.1f}" width="{max(sw - 2, 0.5):.1f}" height="{bh:.1f}" rx="3" fill="{c}"'
                           f'{stroke}><title>{clip}: {who} {v:.0f}%</title></rect>')
            x += sw
        quiet = sum(v < 5 for v in players)
        out.append(f'<text x="{ml - 10}" y="{cy + 5:.1f}" text-anchor="end" font-size="16" fill="{INK}">{clip}</text>'
                   f'<text x="{ml + 8}" y="{cy + 5:.1f}" font-size="15" font-weight="700" fill="#fff">{dm:.0f}%</text>'
                   f'<text x="{w - mr + 8}" y="{cy + 5:.1f}" font-size="15" fill="{INK}">{quiet} quiet</text>')
    out.append("</svg>")
    return "".join(out)


RESULTS = grouped_bars(
    ["Lines ≥ 2 s", "Speech-time (lines ≥ 1 s)", "All words"],
    [("Majority speaker", MUTED, [47.8, 46.7, 45.2]),
     ("Clustering (current)", BASE, [84.7, 83.1, 77.0]),
     ("Roster matching (ours)", ROSTER, [96.5, 93.7, 87.8])])
PERCLIP = dumbbell([("EXU 30-40", 91.6, 98.9), ("C2E1 clip A", 76.5, 96.9), ("C2E1 clip B", 86.5, 98.6),
                    ("C3E1 clip A", 86.5, 89.7), ("C3E1 clip B", 79.7, 98.2)])
TALK = share_bars([("EXU 20-30", 60, [31, 4, 1, 1, 1, 1]), ("EXU 30-40", 43, [51, 4, 1, 1, 0]),
                   ("C2E1 A", 37, [16, 10, 9, 8, 8, 8, 3]), ("C2E1 B", 51, [12, 9, 8, 7, 6, 5, 2]),
                   ("C3E1 A", 40, [13, 10, 9, 9, 9, 5, 4, 1]), ("C3E1 B", 30, [30, 11, 9, 7, 4, 4, 3, 2])])
BY_LENGTH = grouped_bars(["< 1 s (19% of words)", "1-2 s (24%)", "2-5 s (37%)", "5 s + (19%)"],
                         [("Clustering (current)", BASE, [45.2, 72.9, 85.1, 90.8]),
                          ("Roster matching (ours)", ROSTER, [62.7, 87.3, 98.6, 93.1])], w=640, h=360)
SETUP = hbars([("20 s sample", 96.5), ("10 s sample", 95.1), ("5 s sample", 94.9), ("2 tapped lines", 90.7),
               ("no samples", 84.7)], w=560, h=250, unit="%", vmax=100,
              highlight={"20 s sample", "10 s sample", "5 s sample", "2 tapped lines"})


# ---------------------------------------------------------------- slides
TODO = lambda s: f'<span class="todo">TEAM: {s}</span>'

SLIDES = [
# 1 -------------------------------------------------------------------------------------------
("", f"""
  <div style="flex:1;display:flex;flex-direction:column;justify-content:center;">
    <p class="tiny" style="letter-spacing:.12em;text-transform:uppercase;color:var(--teal);font-weight:700;">CS 6352 · Artificial Intelligence &amp; Machine Learning · Final Presentation</p>
    <h1 style="font-size:52px;border:none;margin:10px 0 6px;">Legend Lore</h1>
    <p style="font-size:28px;color:var(--teal-dark);">Who said that? Speaker attribution in tabletop RPG audio</p>
    <p style="margin-top:28px;font-size:20px;">Christopher Bradshaw · Zach Walton · Brandon Jackson</p>
    <p class="tiny" style="margin-top:6px;">9 December 2026 · github.com/kitsune7/legend-lore</p>
  </div>""",
 "Introduce the team and the project in one sentence: we turn a recorded D&D session into a transcript where every line is labeled with the player who said it."),

# 2 -------------------------------------------------------------------------------------------
("Goal & Motivation", f"""
  <h1>A raw recording is nearly unusable as a record of play</h1>
  <div class="grid2">
    <div class="box"><h2>What off-the-shelf tools give you</h2>
      <pre class="tx">SPEAKER_07: More yes, I
SPEAKER_02: promise you I will give you all
            of your weapons back.
SPEAKER_07: All right, he's
SPEAKER_02: wearing me yasha
SPEAKER_04: Don't play yeah, now we're best
            friends. Okay, here's my sickle</pre>
      <p class="small">Anonymous labels, sentences chopped mid-thought.</p></div>
    <div class="box fragment"><h2>What our pipeline gives you</h2>
      <pre class="tx">Ashley: I promise you I will give you all
        of your weapons back.
Laura:  All right, he's wearing me yasha
Laura:  yeah, now we're best friends.
        Okay, here's my sickle
Liam (?): More yes,</pre>
      <p class="small">Real player names; <b>(?)</b> marks lines it isn't sure about.</p></div>
  </div>
  <p class="tiny">Same 20 seconds of Critical Role Campaign 2 Episode 1, both pipelines, unedited output (Whisper text).</p>
  <div class="takeaway">Goal: turn a session recording into a transcript where every line names the player who said it.</div>""",
 "Show the before/after. Left is pyannote diarization out of the box: SPEAKER_07, SPEAKER_02, and sentences cut in half. Right is our output on the same audio: player names, and a (?) where it's unsure. That's the whole project in one picture."),

# 3 -------------------------------------------------------------------------------------------
("Goal & Motivation", f"""
  <h1>Why D&amp;D audio breaks speaker diarization</h1>
  <div class="split">
    <div>
      <ul>
        <li><b>One voice ≠ one identity.</b> Players switch between talking as themselves and as their character; the DM voices many characters in one scene.</li>
        <li><b>Big, uneven tables.</b> 7-9 people; the DM usually talks most, and in every clip several people say very little.</li>
        <li><b>Constant crosstalk</b> and one-word reactions.</li>
      </ul>
      <div class="box" style="margin-top:16px;"><h2>Prior work</h2>
        <p class="small">Remme &amp; Tang, <i>Playing with Voices</i> (NAACL Findings 2025): pyannote's diarization error is <b>0.33</b> on tabletop audio vs <b>0.12</b> on meetings (AMI), driven by speaker confusion during character voices. They measured the problem; we try to fix it.</p></div>
    </div>
    <div class="box"><h2>Our objective (from the proposal)</h2>
      <p class="small"><b>Input:</b> session audio + a roster (player names, character names, a short voice sample per player).</p>
      <p class="small" style="margin-top:8px;"><b>Output:</b> timestamped transcript; each line assigned to a <b>player</b>, then tagged <b>in-character / out-of-character</b>, with in-character lines labeled by character.</p>
      <p class="small" style="margin-top:8px;"><b>This semester:</b> the player-attribution stage, end to end and measured. The in-character stage is planned for Spring 2027.</p>
    </div>
  </div>""",
 "Why is this hard: one person, many voices; the DM plays every NPC; big uneven tables. Prior work quantified it (0.33 vs 0.12 DER). Our objective has two stages; this semester we built and measured the first one — who is speaking. We haven't gotten to in-character / out-of-character classification yet."),

# 4 -------------------------------------------------------------------------------------------
("Dataset & Preparation", f"""
  <h1>No labeled D&amp;D audio dataset exists, so we built one</h1>
  <table class="lg">
    <tr><th>Source</th><th>What it is</th><th>Use for us</th></tr>
    <tr><td><b>CRD3</b> (ACL 2020)</td><td>159 Critical Role episodes, 398,682 speaker-labeled turns. Text only, no timestamps, no in-character labels</td><td>Text corpus for the in-character stage</td></tr>
    <tr><td><b>FIREBALL</b> (ACL 2023)</td><td>~25k Discord play-by-post sessions with game state. No audio</td><td>Not used</td></tr>
    <tr><td><b>Playing with Voices</b></td><td>9 h tabletop audio benchmark; shares YouTube IDs, not audio</td><td>Method we follow; external comparison</td></tr>
    <tr><td><b>Critical Role on YouTube</b></td><td>Actual-play audio with <b>human-written subtitles that name the speaker</b> (“LAURA: …”)</td><td><b>Our test set + ground truth</b></td></tr>
  </table>
  <div class="takeaway">Key insight: published subtitles give speaker labels for free. No hand-labeling needed.</div>""",
 "We surveyed datasets. CRD3 is big but text-only; FIREBALL has no audio; Playing with Voices doesn't redistribute audio. What worked: Critical Role's own YouTube subtitles name the speaker at every change. That gives us ground truth without hand-labeling. CRD3 turned out to be the same transcripts, so it can't be an independent check."),

# 5 -------------------------------------------------------------------------------------------
("Dataset & Preparation", f"""
  <h1>The test set: 3 episodes, 3 casts, 6 ten-minute clips</h1>
  <div class="split">
    <table>
      <tr><th>Episode</th><th>DM</th><th>People</th><th>Clips</th></tr>
      <tr><td>Exandria Unlimited: Calamity E1</td><td>Brennan</td><td class="num">7</td><td>min 20-30 <span class="pill gold">tuning</span><br>min 30-40</td></tr>
      <tr><td>Campaign 2 Episode 1</td><td>Matt</td><td class="num">8</td><td>1:55-2:05, 2:45-2:55</td></tr>
      <tr><td>Campaign 3 Episode 1</td><td>Matt</td><td class="num">9</td><td>2:00-2:10, 3:30-3:40</td></tr>
    </table>
    <div>
      <h2>Preparation steps</h2>
      <ol class="small" style="margin-left:22px;">
        <li>Download clip audio + subtitles (yt-dlp), 16 kHz mono</li>
        <li>Parse subtitles: carry the speaker name forward; split multi-speaker cues; fix typos (“BNNAN”); drop “ALL:” lines</li>
        <li>Cut ~20 s voice samples per person from <b>other</b> parts of the episode</li>
        <li>Tune on <b>one</b> clip; report on the <b>5 held-out</b> clips</li>
      </ol>
      <p class="small" style="margin-top:10px;">One command rebuilds it all: <code>experiments.cr_testset</code></p>
    </div>
  </div>
  <div class="takeaway">Settings were tuned on one clip; every results number in this talk is from the 5 clips the system never saw.</div>""",
 "Three episodes chosen for different casts and two different DMs; 7 to 9 people per table. The subtitle parser had to handle real messiness: multi-speaker cues, typos, 'ALL:' lines. Voice samples come from other parts of each episode so they never overlap test audio. We tuned on one clip only."),

# 6 -------------------------------------------------------------------------------------------
("Dataset & Preparation", f"""
  <h1>What exploring the data showed</h1>
  <div class="split-r" style="grid-template-columns:1.3fr 1fr;">
    <div class="box"><h2>Share of talk time per clip (from subtitles)</h2>{TALK}</div>
    <div>
      <ul class="small">
        <li><b>The DM is usually the biggest speaker</b> (30-60% of talk time). How the rest is shared depends on the scene: one player's spotlight, or the whole table.</li>
        <li><b>Every clip has quiet players:</b> 1-5 people with under 5% of the talk time.</li>
        <li><b>Short bursts are everywhere:</b> about <b>20% of all words</b> are in lines under 1 s (“Okay”, “Natural 20!”).</li>
        <li><b>Whisper's timestamps drift:</b> about 1 in 6 lines starts ≥ 0.5 s late (up to ~3 s), so we add <b>forced alignment</b> (wav2vec2).</li>
        <li><b>Subtitles aren't perfect:</b> loose timing; on hard lines we checked by ear, the subtitles were sometimes wrong.</li>
      </ul>
    </div>
  </div>
  <div class="takeaway">Quiet players and short reactions are where any method struggles. We report lines ≥ 1-2 s, every word, and short bursts separately.</div>""",
 "What the data showed. The DM is usually the biggest speaker, 30 to 60 percent, but how the rest is shared depends on the scene: in the Exandria clips one player has a spotlight; in the Campaign 2 and 3 clips the table shares it. Every clip has one to five quiet people. A fifth of all words are in sub-second bursts; Whisper's timestamps drift so we forced-align; and the subtitles have errors. So we report lines of 1 to 2 seconds and up, every word, and short bursts separately."),

# 7 -------------------------------------------------------------------------------------------
("Technical Approach", f"""
  <h1>Pipeline: small, simple steps</h1>
  <div class="flow">
    <div class="step"><b>Audio</b><span>file or YouTube URL → 16 kHz mono</span></div><div class="arr">→</div>
    <div class="step"><b>Transcribe</b><span>Whisper, word timestamps</span></div><div class="arr">→</div>
    <div class="step"><b>Align</b><span>wav2vec2 forced alignment fixes word times</span></div><div class="arr">→</div>
    <div class="step hi"><b>Who is speaking</b><span>match 1.5 s windows to the roster's voices</span></div><div class="arr">→</div>
    <div class="step"><b>Lines</b><span>split where the speaker changes + confidence</span></div><div class="arr">→</div>
    <div class="step"><b>Output</b><span>JSON · SRT · RTTM</span></div>
  </div>
  <div class="grid3" style="margin-top:22px;">
    <div class="box"><h2>Pretrained, no training</h2><p class="small">Whisper (ASR), pyannote segmentation-3.0 (speech detection), WeSpeaker ResNet34 (voice fingerprints), MMS_FA (alignment).</p></div>
    <div class="box"><h2>Output per line</h2><p class="small"><code>start, end, text, player_name, spk_confidence, low_confidence</code> + empty <code>ic_ooc</code>, <code>character_name</code> for the next stage.</p></div>
    <div class="box"><h2>Engineering</h2><p class="small">Python package + CLI (<code>uv</code>), YouTube streaming input, reproducible test-set script, full-pipeline evaluation.</p>
      <p class="tiny" style="margin-top:6px;"><b>Brandon:</b> pipeline, roster matching, alignment, confidence, test set · <b>Chris:</b> uv setup, YouTube input, slides · <b>Zach:</b> datasets, proposal, evaluation (DER, macro-F1, WER/CER), GPU reruns</p></div>
  </div>""",
 "The pipeline is deliberately simple steps, all pretrained models — we train nothing in this stage. The key step is 'who is speaking', which I'll explain next. Every line comes out with a name, a confidence score, and empty slots for the in-character stage."),

# 8 -------------------------------------------------------------------------------------------
("Technical Approach", f"""
  <h1>Clustering vs. roster matching</h1>
  <div class="grid2">
    <div class="box"><h2><span class="pill gold">baseline</span> Clustering (pyannote)</h2>
      <p class="small">Sorts speech into groups that sound alike, with no idea who anyone is; names come afterwards.</p>
      <p class="small" style="margin-top:8px;">Asks: <i>“Is this voice similar <b>enough</b> to join a group?”</i> An absolute cutoff.</p>
      <p class="small" style="margin-top:8px;"><span class="bad">✗</span> Quiet players may never get a group; character voices can split off as “new people”.</p></div>
    <div class="box"><h2><span class="pill">ours</span> Roster matching (proposal)</h2>
      <p class="small">Every player has a voice fingerprint from the start (a few seconds of voice). Each 1.5 s of speech gets the closest player.</p>
      <p class="small" style="margin-top:8px;">Asks: <i>“Who at <b>this table</b> is this <b>closest</b> to?”</i> A relative choice.</p>
      <p class="small" style="margin-top:8px;"><span class="good">✓</span> Quiet players recognized from their first line; names come for free.</p></div>
  </div>
  <div class="box fragment" style="margin-top:16px;"><h2>Why “closest” works: the DM doing a giant's voice</h2>
    <p class="small">The giant voice is far from Brennan's normal voice (similarity 0.45), <b>but still closer to Brennan than to anyone else at the table</b> (next best 0.29). Clustering's cutoff splits it off; “closest” keeps it with Brennan.</p></div>""",
 "The central idea. Clustering asks an absolute question — similar enough? — and fails on quiet players and character voices. Roster matching asks a relative one — who at this table is closest? Reveal: the DM's giant voice scores only 0.45 against his normal voice, but every other player scores lower. That relative comparison is what makes it work."),

# 9 -------------------------------------------------------------------------------------------
("Technical Approach", f"""
  <h1>Making roster matching robust</h1>
  <div class="grid2">
    <ul class="small">
      <li><b>Voice samples:</b> a 5-20 s recording per player <i>or</i> two lines the user taps in the session (no recording needed).</li>
      <li><b>Second pass:</b> after a first labeling, each player's fingerprint is refreshed with their confident windows from this session (adapts to room and mic).</li>
      <li><b>Word-level split:</b> each word gets its window's speaker; lines split where it changes.</li>
    </ul>
    <ul class="small">
      <li><b>Confidence:</b> margin between the best and second-best player. Flag <code>(?)</code> if the margin is &lt; 0.05 or the line is &lt; 1 s.</li>
      <li><b>Alignment fallback:</b> keep Whisper's time when the aligner's score is low or a short phrase jumps &gt; 1 s.</li>
      <li><b>Optional <code>--keep-sentences</code>:</b> ignore sub-second speaker flickers inside a sentence.</li>
    </ul>
  </div>
  <div class="takeaway">Every piece was tested on the held-out clips before it went in.</div>""",
 "The details that make it robust: flexible voice samples (record a few seconds, or tap two lines), a second pass that adapts to the session, a confidence score per line, and a fallback when alignment looks wrong. Every piece was tested on the held-out clips before it went in."),

# 10 ------------------------------------------------------------------------------------------
("Technical Approach", f"""
  <h1>Second stage: in-character vs. out-of-character</h1>
  <div class="split">
    <div class="box"><h2>Planned approach (proposal)</h2>
      <ol class="small" style="margin-left:20px;">
        <li>Local instruction-tuned LLM labels each line IC/OOC with a sliding context window (zero-shot baseline)</li>
        <li>Use it to weak-label <b>CRD3</b> at scale</li>
        <li>Hand-verify a gold subset; measure annotator agreement</li>
        <li>Distill into a small encoder classifier; ablate text-only vs text + prosody</li>
      </ol>
      <p class="small" style="margin-top:8px;">Input is this stage's output: lines with player names and <code>low_confidence</code>; fills <code>ic_ooc</code> and <code>character_name</code>.</p></div>
    <div class="box"><h2>Status</h2><p class="small"><b>Not started this semester; it moves to Spring 2027</b> (Linear CHR-11).</p>
      <p class="small" style="margin-top:8px;">Stage one already writes empty <code>ic_ooc</code> and <code>character_name</code> fields, so stage two can start from today's transcripts.</p>
      <p class="small" style="margin-top:8px;">The proposal's in-character macro-F1 and the LLM zero-shot baseline will be measured then.</p></div>
  </div>""",
 "This stage isn't started yet; it moves to Spring 2027. The second stage tags each line in- or out-of-character. Plan from the proposal: LLM zero-shot, weak-label CRD3, verify a gold subset, distill to a small classifier. It consumes exactly the output format the first stage produces."),

# 11 ------------------------------------------------------------------------------------------
("Technical Approach", f"""
  <h1>What we tried: a gauntlet of approaches</h1>
  <table>
    <tr><th>Idea</th><th>Result on held-out clips</th><th></th></tr>
    <tr><td>Roster matching (sliding windows)</td><td>+12 pts overall; better on every clip (+3 to +20)</td><td class="good">kept</td></tr>
    <tr><td>Second pass (session-adapted fingerprints)</td><td>+~1 pt</td><td class="good">kept</td></tr>
    <tr><td>Forced alignment + fallback</td><td>correct timestamps; ≤ 1 pt accuracy</td><td class="good">kept</td></tr>
    <tr><td>5 s / 10 s vs 20 s voice samples</td><td>within ~1.5 pts → a few seconds is enough</td><td class="good">kept</td></tr>
    <tr><td>Tuning clustering settings / min-speakers</td><td>finds quiet players but shreds the DM</td><td class="bad">dropped</td></tr>
    <tr><td>Split-then-merge, sticky smoothing, turn-level matching</td><td>no gain</td><td class="bad">dropped</td></tr>
    <tr><td>Score calibration</td><td>broke (~50%)</td><td class="bad">dropped</td></tr>
    <tr><td>Live labeling (diart), cold-start voice building</td><td>below offline clustering</td><td class="bad">dropped</td></tr>
    <tr><td>5 voice models (WeSpeaker, ECAPA, ReDimNet, ECAPA2, CAM++)</td><td>all within ~3 lines → model isn't the bottleneck</td><td>kept current</td></tr>
  </table>
  <div class="takeaway">Simple beat clever: tune on one clip, keep only what holds up on the others.</div>""",
 "We ran about fifteen ideas through the same harness. The kept ones are simple; most clever ones didn't hold up on held-out clips. Swapping voice models barely mattered, which told us the bottleneck is the method, not the model."),

# 12 ------------------------------------------------------------------------------------------
("Results", f"""
  <h1>Results: roster matching vs. baselines (5 held-out clips)</h1>
  <div class="split" style="grid-template-columns:1.6fr 1fr;">
    <div class="imgwrap">{RESULTS}</div>
    <div>
      <ul class="small">
        <li><b>96.5%</b> of lines ≥ 2 s get the right player, vs <b>84.7%</b> for clustering and <b>47.8%</b> for always guessing each clip's most frequent speaker (known in advance).</li>
        <li>Counting <b>every word</b> (short bursts included): <b>87.8%</b> vs 77.1%.</li>
        <li>Clustering gets <i>best-case</i> naming (each group named after its most common speaker), so the real gap is larger.</li>
      </ul>
      <p class="tiny" style="margin-top:10px;">Ground truth: speaker-named subtitles. Whisper base, CPU. Reproduce: <code>uv run python -m experiments.cr_testset --baseline</code></p>
    </div>
  </div>""",
 "Headline: 96.5% of meaningful lines are attributed to the right player, against 84.7% for clustering and 47.8% for a best-case majority guess. Even counting every word, including one-word reactions, it's 87.8% vs 77.1%. And we gave clustering the benefit of the doubt on naming."),

# 12b ------------------------------------------------------------------------------------------
("Results", f"""
  <h1>The proposal's metrics: counting every player equally</h1>
  <table class="lg">
    <tr><th>Held-out clips</th><th class="num">Majority speaker</th><th class="num">Clustering</th><th class="num">Roster matching</th></tr>
    <tr><td>Lines ≥ 2 s correct</td><td class="num">47.8%</td><td class="num">84.7%</td><td class="num"><b>96.5%</b></td></tr>
    <tr><td><b>Player-ID macro-F1</b> (lines ≥ 1 s)</td><td class="num">—</td><td class="num">61.5</td><td class="num"><b>88.9</b></td></tr>
    <tr><td>Speaker confusion (part of DER)</td><td class="num">—</td><td class="num">18.4%</td><td class="num"><b>11.0%</b></td></tr>
    <tr><td>DER vs subtitle timing (approx.)</td><td class="num">—</td><td class="num">42.4%</td><td class="num"><b>34.8%</b></td></tr>
  </table>
  <ul class="small" style="margin-top:12px;">
    <li><b>Macro-F1</b> weights every player equally: clustering scores <b>0</b> for two quiet players (never labeled at all). Roster matching's weakest player still scores 74.</li>
    <li>DER here uses subtitle timing as the reference, so ~12% “missed” and ~12% “false alarm” appear for <i>both</i> methods. Speaker confusion is the fair comparison, and it isn't comparable to the 0.33 in <i>Playing with Voices</i>.</li>
  </ul>
  <div class="takeaway">Accuracy hides it; macro-F1 shows it: the gain is largest on the quiet players.</div>""",
 "These are the proposal's metrics. Macro-F1 counts every player equally, and it shows what accuracy hides: clustering completely misses two quiet players, so its macro-F1 is 61.5 against 88.9. DER needs care: our reference timing comes from subtitles, which adds about 12 points of 'missed' and 12 of 'false alarm' for both methods, so look at the confusion part: 18.4 down to 11.0."),

# 13 ------------------------------------------------------------------------------------------
("Results", f"""
  <h1>It generalizes across casts, with very little setup</h1>
  <div class="grid2">
    <div class="box"><h2>Lines ≥ 2 s correct, per held-out clip</h2>{PERCLIP}</div>
    <div class="box"><h2>How much setup is needed? (lines ≥ 2 s)</h2>{SETUP}
      <p class="tiny">Same pipeline and clips. “2 tapped lines”: the user names two of each person's lines, no recording (those lines aren't scored).</p></div>
  </div>
  <div class="takeaway">Better on every clip and both DMs; 5-10 seconds of voice per player is enough.</div>""",
 "Left: every held-out clip improves, across both DMs; the weakest clip is Campaign 3 clip A at 90%. Right: thanks to the second pass, 5 or 10 seconds of voice is almost as good as 20 (95 vs 96.5); with no recording at all, tapping two lines per person still beats clustering, 90.7 vs 84.7."),

# 14 ------------------------------------------------------------------------------------------
("Results", f"""
  <h1>Confidence: the system knows when it's guessing</h1>
  <div class="split">
    <div>
      <div class="grid2">
        <div class="box stat"><div class="big">93%</div><div class="lbl">correct on <b>unflagged</b> lines<br>(94% of lines ≥ 1 s)</div></div>
        <div class="box stat"><div class="big" style="color:var(--gold);">55%</div><div class="lbl">correct on <b>flagged (?)</b> lines<br>(6% of lines ≥ 1 s)</div></div>
      </div>
      <p class="small" style="margin-top:14px;">99% of flagged lines are ≤ 2 s. Downstream stages can treat <code>(?)</code> lines as guesses.</p>
    </div>
    <div class="box"><h2>Real output, C2E1 (checked against subtitles)</h2>
      <pre class="tx small2">Liam:      I pull all I have is a dagger…   <span class="good">✓</span>
Ashley:    I promise you I will give you
           all of your weapons back.        <span class="good">✓</span>
Laura:     All right, he's wearing me Yasha <span class="good">✓</span>
Laura (?): Don't                            <span class="bad">✗</span>
Marisha:   I have a staff, but I also use
           it as a walking stick…           <span class="good">✓</span>
Taliesin (?): She has a really              <span class="bad">✗</span></pre>
      <p class="tiny">In this excerpt every unflagged line is right; every error is flagged.</p></div>
  </div>""",
 "The confidence flag is calibrated: unflagged lines are 93% correct, flagged ones are 55%, close to a coin flip. Almost all flags are short lines. In this real excerpt every mistake carries the (?)."),

# 14b -----------------------------------------------------------------------------------------
("Results", f"""
  <h1>Transcription accuracy: word and character error rate</h1>
  <div class="grid2">
    <div class="box"><h2>Whisper base vs large-v3 (5 held-out clips)</h2>
      <table>
        <tr><th></th><th class="num">base</th><th class="num">large-v3</th></tr>
        <tr><td><b>Word error rate (WER)</b></td><td class="num">25.6%</td><td class="num"><b>14.3%</b></td></tr>
        <tr><td><b>Character error rate (CER)</b></td><td class="num">17.9%</td><td class="num"><b>11.1%</b></td></tr>
        <tr><td>wrong / missing / extra words</td><td class="num">11.5 / 6.7 / 7.4%</td><td class="num">4.4 / 4.3 / 5.6%</td></tr>
        <tr><td>Lines ≥ 2 s with the right player</td><td class="num">95.5%</td><td class="num">95.5%</td></tr>
      </table>
      <p class="tiny">WER: share of words substituted, missing or extra vs the subtitle text. CER: the same per character (letters, digits, spaces).</p></div>
    <div class="box"><h2>By campaign (large-v3)</h2>
      <table>
        <tr><th>Episode</th><th class="num">Words</th><th class="num">WER</th><th class="num">CER</th></tr>
        <tr><td>EXU: Calamity E1</td><td class="num">1,364</td><td class="num">8.3%</td><td class="num">5.7%</td></tr>
        <tr><td>Campaign 2 E1</td><td class="num">2,954</td><td class="num">17.3%</td><td class="num">14.0%</td></tr>
        <tr><td>Campaign 3 E1</td><td class="num">3,068</td><td class="num">14.2%</td><td class="num">10.8%</td></tr>
        <tr><td><b>All held-out</b></td><td class="num"><b>7,386</b></td><td class="num"><b>14.3%</b></td><td class="num"><b>11.1%</b></td></tr>
      </table>
      <ul class="small">
        <li>The bigger model nearly halves WER, mostly by mishearing fewer words.</li>
        <li>Speaker labels don't change: they come from the audio, not the text.</li>
        <li>The subtitles drop fillers and condense crosstalk, so these rates overstate Whisper's real error.</li></ul></div>
  </div>
  <p class="tiny">Our rerun on one RTX PRO 6000 GPU (slide 12's 96.5% is an earlier CPU run of the same test set); reference = subtitle text. Reproduce: <code>experiments.cr_testset --model large-v3</code> then <code>experiments.cr_eval</code></p>
  <div class="takeaway">Whisper large-v3 gets about 6 of every 7 words right (14% WER, 11% CER); speaker labeling doesn't depend on it.</div>""",
 "WER is word error rate: the share of words that are wrong, missing or extra compared with the subtitles. CER is the same thing per character. Moving from Whisper base to large-v3 drops WER from 26 to 14 percent, mostly fewer misheard words, and it leaves speaker labeling unchanged at 95.5 percent, because who-is-speaking comes from the audio. The Exandria clip is the cleanest; the Campaign 2 clips are the hardest. One caveat: the subtitles are edited, so these error rates are on the high side."),

# 14c -----------------------------------------------------------------------------------------
("Results", f"""
  <h1>Transcription error by speaker: talk time matters most</h1>
  <div class="split" style="grid-template-columns:1.5fr 1fr;">
    <table class="compact">
    <tr><th>Speaker</th><th>Campaign</th><th class="num">Talk time</th><th class="num">Words</th><th class="num">WER</th><th class="num">CER</th></tr>
    <tr><td>Matt</td><td>Campaign 2</td><td class="num">503 s</td><td class="num">1,421</td><td class="num">16.3%</td><td class="num">12.5%</td></tr>
    <tr><td>Matt</td><td>Campaign 3</td><td class="num">361 s</td><td class="num">1,226</td><td class="num">18.3%</td><td class="num">13.2%</td></tr>
    <tr><td>Sam</td><td>EXU</td><td class="num">284 s</td><td class="num">673</td><td class="num" style="color:var(--green);font-weight:700;">7.0%</td><td class="num">4.7%</td></tr>
    <tr><td>Brennan</td><td>EXU</td><td class="num">240 s</td><td class="num">611</td><td class="num" style="color:var(--green);font-weight:700;">9.7%</td><td class="num">7.4%</td></tr>
    <tr><td>Sam</td><td>Campaign 3</td><td class="num">172 s</td><td class="num">476</td><td class="num">16.0%</td><td class="num">14.3%</td></tr>
    <tr><td>Ashley</td><td>Campaign 2</td><td class="num">141 s</td><td class="num">308</td><td class="num" style="color:var(--red);font-weight:700;">34.7%</td><td class="num">29.5%</td></tr>
    <tr><td>Taliesin</td><td>Campaign 3</td><td class="num">121 s</td><td class="num">380</td><td class="num">16.6%</td><td class="num">14.3%</td></tr>
    <tr><td>Sam</td><td>Campaign 2</td><td class="num">113 s</td><td class="num">252</td><td class="num">21.0%</td><td class="num">18.0%</td></tr>
    <tr><td>Marisha</td><td>Campaign 2</td><td class="num">100 s</td><td class="num">227</td><td class="num">26.9%</td><td class="num">23.2%</td></tr>
    <tr><td>Taliesin</td><td>Campaign 2</td><td class="num">97 s</td><td class="num">241</td><td class="num" style="color:var(--green);font-weight:700;">10.0%</td><td class="num">9.8%</td></tr>
    <tr><td>Ashley</td><td>Campaign 3</td><td class="num">94 s</td><td class="num">239</td><td class="num">22.6%</td><td class="num">18.8%</td></tr>
    <tr><td>Travis</td><td>Campaign 3</td><td class="num">85 s</td><td class="num">216</td><td class="num">16.7%</td><td class="num">12.7%</td></tr>
    <tr><td>Liam</td><td>Campaign 2</td><td class="num">78 s</td><td class="num">232</td><td class="num">22.8%</td><td class="num">18.2%</td></tr>
    <tr><td>Liam</td><td>Campaign 3</td><td class="num">65 s</td><td class="num">207</td><td class="num">16.9%</td><td class="num">12.0%</td></tr>
    <tr><td>Laura</td><td>Campaign 2</td><td class="num">62 s</td><td class="num">178</td><td class="num">20.2%</td><td class="num">18.0%</td></tr>
    <tr><td>Robbie</td><td>Campaign 3</td><td class="num">60 s</td><td class="num">170</td><td class="num">21.8%</td><td class="num">18.0%</td></tr>
    <tr><td>Travis</td><td>Campaign 2</td><td class="num">54 s</td><td class="num">84</td><td class="num" style="color:var(--red);font-weight:700;">38.1%</td><td class="num">30.8%</td></tr>
    <tr><td>Marisha</td><td>Campaign 3</td><td class="num">35 s</td><td class="num">96</td><td class="num" style="color:var(--red);font-weight:700;">49.0%</td><td class="num">33.1%</td></tr>
    <tr><td>Laura</td><td>Campaign 3</td><td class="num">22 s</td><td class="num">49</td><td class="num" style="color:var(--red);font-weight:700;">42.9%</td><td class="num">34.6%</td></tr>
    <tr><td>Travis</td><td>EXU</td><td class="num">20 s</td><td class="num">48</td><td class="num" style="color:var(--red);font-weight:700;">41.7%</td><td class="num">30.3%</td></tr>
    </table>
    <div><ul class="small">
      <li><b>2+ minutes of speech:</b> 7-18% WER (except Ashley, C2: 35%).</li>
      <li><b>Under a minute:</b> 38-49%. Short, choppy lines and interjections are hardest.</li>
      <li><b>The episode matters too:</b> Sam is 7% in EXU but 21% in Campaign 2.</li>
      <li><b>Speaker labels show the same pattern:</b> clustering names low-talk players right 66% of the time vs 85% for the rest; roster matching 87% vs 91%.</li></ul>
      <p class="tiny" style="margin-top:10px;">Whisper large-v3, held-out clips, sorted by talk time. Words are credited to a person by whole Whisper line, so per-person rates run ~4 pts above the overall 14.3%: read the pattern, not single numbers. Speakers with under 20 words are left out.</p></div>
  </div>""",
 "Sorted by how long each person talks. Everyone with two minutes or more lands between 7 and 18 percent word error, apart from Ashley in Campaign 2. The four lowest-talk entries are all 38 to 49 percent. The same voice also varies by episode: Sam is 7 percent in Exandria and 21 in Campaign 2. And speaker labeling shows the same pattern: clustering gets low-talk players right only 66 percent of the time, while roster matching gets them 87 percent."),

# 14d -----------------------------------------------------------------------------------------
("Results", f"""
  <h1>What drives transcription errors: crosstalk, not filler words</h1>
  <div class="split" style="grid-template-columns:1fr 1fr;">
    <div>
      <table>
        <tr><th>Where the words are</th><th class="num">Share of words</th><th class="num">WER</th></tr>
        <tr><td><b>Crosstalk</b> (overlap detected by pyannote)</td><td class="num">11%</td><td class="num" style="color:var(--red);font-weight:700;">33.2%</td></tr>
        <tr><td>One voice</td><td class="num">89%</td><td class="num">12.2%</td></tr>
        <tr><td>Within 1 s of a speaker change</td><td class="num">61%</td><td class="num">~17%</td></tr>
        <tr><td>Mid-turn</td><td class="num">39%</td><td class="num">~10%</td></tr>
      </table>
      <table style="margin-top:12px;">
        <tr><th>Cost to overall WER (14.5%)</th><th class="num">Points</th></tr>
        <tr><td>Crosstalk (vs one-voice rate)</td><td class="num"><b>+2.2</b></td></tr>
        <tr><td>Filler words (um, uh, oh, yeah, okay…)</td><td class="num">+1.2</td></tr>
        <tr><td>Word order (right word, wrong place)</td><td class="num">&lt; 1</td></tr>
      </table></div>
    <div class="box"><h2>How Whisper writes crosstalk (C2E1, clip B)</h2>
      <pre class="tx small2">SUBTITLES
MARISHA: I had my staff-- oh, I had my staff,
         but I said--
LIAM:    You said Superman punch, man.
MARISHA: It's fine, it's fine. Six damage.

WHISPER large-v3 (+ our label)
[Marisha] I have my stat. Oh, I have
[Matt]    my stat.
[Matt]    You said you're doing good. You said
          Superman punch.
[Matt]    It's fine. It's fine.
[Marisha] It's fine. Six damage.</pre>
      <p class="tiny">Whisper never marks overlap; it alternates short lines. Our pipeline detects overlap (7.5% of speech) but the transcript gives each line one speaker.</p></div>
  </div>
  <div class="takeaway">Crosstalk triples the error rate, and the transcript doesn't show it yet.</div>""",
 "Where the errors come from. Where people talk over each other, about 11 percent of words, the error rate is 33 percent against 12 for one voice; that adds about 2 points to the overall rate. Filler words add about one point, and word order less than one. The example shows why: Whisper writes overlapping speech as alternating short lines, keeps reactions the subtitles dropped, mishears staff as stat, and our speaker labels slip to Matt during the overlap. The pipeline detects the overlap; the transcript just doesn't show it yet."),

# 15 ------------------------------------------------------------------------------------------
("Challenges & Interpretation", f"""
  <h1>Challenges and what the errors tell us</h1>
  <div class="split-r" style="grid-template-columns:1.3fr 1fr;">
    <div class="box"><h2>Words with the right speaker, by line length</h2>{BY_LENGTH}</div>
    <div><ul class="small">
      <li><b>Short bursts are the main weakness</b>: 63% of their words right. Too little voice, and subtitle timing is least reliable there.</li>
      <li>From 2 s up it's <b>~99%</b>; very long lines dip (93%) when a quick interjection isn't split out.</li>
      <li><b>Why it works:</b> knowing the roster turns open-ended clustering into a choice among a handful of people.</li>
      <li><b>Caveats:</b> subtitle ground truth is imperfect (and CRD3 is the same source); Critical Role is studio audio; overlap gets one label per word.</li>
      <li>Weakest clip (C3E1 A, 90%) is a 9-person table, but the other 9-person clip got 98%. It isn't crosstalk either (6% of its speech overlaps, among the lowest); the misses are spread over Matt, Liam and Taliesin, a line or two each. A by-ear check is next.</li></ul></div>
  </div>""",
 "The errors are mostly about length: under a second, 63 percent of words are right; from two seconds up, about 99. Very long lines dip a little when a quick interjection gets folded in. The main reason it works: knowing the roster turns an open-ended problem into a closed choice. Caveats: the ground truth is subtitles, Critical Role is studio audio, and overlapping speech gets one label. The weakest clip isn't explained by table size, since the other nine-person clip scored 98."),

# 16 ------------------------------------------------------------------------------------------
("Conclusion & Next Steps", f"""
  <h1>Conclusion and plan for Spring 2027</h1>
  <div class="grid2">
    <div class="box"><h2>Conclusion</h2><ul class="small">
      <li>Built and measured player attribution on real D&amp;D audio: <b>96.5%</b> of lines ≥ 2 s vs 84.7% for clustering.</li>
      <li>Free ground truth from speaker-named subtitles; one-command reproducible test set.</li>
      <li>Every line carries a calibrated confidence flag for the next stage.</li></ul></div>
    <div class="box"><h2>Spring 2027</h2><ul class="small">
      <li><b>In-character stage:</b> LLM zero-shot → weak-label CRD3 → gold set → distilled classifier</li>
      <li><b>Verified gold set</b> (finish the by-ear review): exact DER timing, plus speaker-attributed WER (cpWER)</li>
      <li><b>Home recordings</b> from our own table</li>
      <li>Fine-tune voice fingerprints on subtitle-labeled lines (character voices, similar voices)</li>
      <li><b>Show crosstalk in the transcript:</b> overlap is already detected; it's 10% of words at 3× the error rate</li>
      <li>Owners assigned at the first spring meeting</li></ul></div>
  </div>""",
 "Wrap up in one minute: we built and measured stage one; it's reproducible; it's ready for stage two. Spring: the in-character stage, a verified gold set, home recordings, and fine-tuning."),

# 17 ------------------------------------------------------------------------------------------
("Q&A", f"""
  <div style="flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
    <h1 style="border:none;font-size:48px;">Questions?</h1>
    <p style="font-size:22px;">github.com/kitsune7/legend-lore</p>
    <p class="small" style="margin-top:18px;"><code>uv run python -m dnd_notetaker.cli --audio session.wav --roster roster.json --identify --align</code></p>
  </div>""",
 "Q&A, about 5 minutes."),

]


CSS = """
  :root { --teal:#1f6f78; --teal-dark:#164f59; --ink:#18313b; --muted:#5d6f73; --gold:#c27c0e;
          --box:#f4f9f8; --border:#b8d2d2; --paper:#fffdf8; --th:#dcebea; --row:#f7fbfa; --red:#b5473a; --green:#3d8b4f; }
  @page { size: 13.333in 7.5in; margin: 0; }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: #2b2f31; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: var(--ink); }
  .slide { width: 13.333in; height: 7.5in; padding: 0.5in 0.7in 0.55in; position: relative; display: none; flex-direction: column;
           background: linear-gradient(90deg, var(--teal) 0, var(--teal) 0.11in, transparent 0.11in), var(--paper); overflow: hidden; }
  .slide.active { display: flex; }
  @media print { html, body { background: none; } .slide { display: flex !important; page-break-after: always; break-after: page; }
                 .fragment { visibility: visible !important; } .notes, #hud { display: none !important; } }
  @media screen { body { display: flex; align-items: center; justify-content: center; height: 100vh; overflow: hidden; }
                  #deck { transform-origin: center center; } }
  h1 { font-size: 34px; margin: 0 0 16px; line-height: 1.15; color: var(--teal-dark); border-bottom: 3px solid var(--gold); padding-bottom: 10px; }
  h2 { font-size: 15px; margin: 0 0 8px; text-transform: uppercase; letter-spacing: .05em; color: var(--teal); }
  p, li { font-size: 20px; line-height: 1.35; margin: 0; }
  ul, ol { margin: 6px 0 0 22px; padding: 0; } li { margin: 6px 0; }
  .small, .small li, .small p { font-size: 17px; }
  .tiny { font-size: 13px; color: var(--muted); margin-top: 6px; }
  code { font-family: Menlo, Consolas, monospace; font-size: .9em; background: #eef4f3; padding: 1px 4px; border-radius: 3px; }
  pre.tx { font-family: Menlo, Consolas, monospace; font-size: 15px; line-height: 1.45; background: #fbf7ee; border-left: 5px solid var(--gold);
           padding: 12px 14px; border-radius: 6px; margin: 4px 0 8px; white-space: pre-wrap; }
  pre.small2 { font-size: 14px; }
  .box { border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; background: var(--box); box-shadow: 0 1px 3px rgba(24,49,59,.08); }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }
  .split { display: grid; grid-template-columns: 1.35fr 1fr; gap: 22px; align-items: start; }
  .split-r { display: grid; grid-template-columns: 1fr 1.1fr; gap: 22px; align-items: start; }
  .fill { flex: 1; min-height: 0; }
  .imgwrap { display: flex; align-items: center; justify-content: center; min-height: 0; }
  table { width: 100%; border-collapse: collapse; font-size: 17px; }
  table.lg { font-size: 18px; } table.lg th, table.lg td { padding: 9px 11px; }
  th, td { border: 1px solid #b8cece; padding: 6px 9px; text-align: left; vertical-align: top; }
  th { background: var(--th); color: var(--teal-dark); }
  tr:nth-child(even) td { background: var(--row); }
  td.num, th.num { text-align: right; white-space: nowrap; }
  table.compact { font-size: 13px; } table.compact th, table.compact td { padding: 2px 8px; line-height: 1.25; }
  .takeaway { margin-top: auto; padding-top: 12px; font-size: 21px; font-weight: 600; color: var(--teal-dark); border-top: 3px solid var(--gold); }
  .big { font-size: 54px; font-weight: 700; color: var(--teal-dark); line-height: 1.05; }
  .stat { text-align: center; } .stat .lbl { font-size: 15px; color: var(--muted); margin-top: 6px; }
  .pill { display: inline-block; background: var(--teal); color: #fff; padding: 2px 9px; border-radius: 4px; font-size: 12px; letter-spacing: .04em; margin-right: 6px; vertical-align: middle; }
  .pill.gold { background: var(--gold); }
  .footer { position: absolute; bottom: 0.2in; left: 0.7in; right: 0.7in; display: flex; justify-content: space-between; font-size: 12px; color: #557075; }
  .fragment { visibility: hidden; } .fragment.shown { visibility: visible; }
  .good { color: var(--green); font-weight: 700; } .bad { color: var(--red); font-weight: 700; }
  .todo { display: inline-block; background: #fff1a8; border: 1px dashed #b88a00; color: #6b4e00; padding: 1px 7px; border-radius: 4px; font-size: 15px; font-weight: 600; }
  .todo-box { background: #fffbe0; border: 2px dashed #d2a500; }
  .flow { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr auto 1.15fr auto 1fr auto 0.9fr; align-items: stretch; gap: 6px; margin-top: 8px; }
  .step { border: 1px solid var(--border); border-top: 6px solid var(--teal); border-radius: 8px; background: #fff; padding: 10px; }
  .step.hi { border-top-color: var(--gold); background: #fffaf1; }
  .step b { display: block; font-size: 17px; color: var(--teal-dark); margin-bottom: 4px; } .step span { font-size: 14px; color: var(--muted); }
  .arr { align-self: center; color: var(--muted); font-size: 22px; }
  .section-tag { position: absolute; top: 0.22in; right: 0.7in; font-size: 12px; color: var(--teal); letter-spacing: .08em; font-weight: 700; text-transform: uppercase; }
  .notes { display: none; position: absolute; left: 0.7in; right: 0.7in; bottom: 0.45in; background: rgba(24,49,59,.95); color: #fff; padding: 14px 18px; border-radius: 8px; font-size: 16px; line-height: 1.4; z-index: 5; }
  body.show-notes .slide.active .notes { display: block; }
  #hud { position: fixed; top: 8px; right: 12px; color: #9ab; font-size: 12px; transition: opacity 1s; }
"""

JS = """
  const slides = [...document.querySelectorAll('.slide')];
  let i = Math.max(0, Math.min(slides.length - 1, parseInt(location.hash.slice(1) || '1') - 1));
  const deck = document.getElementById('deck');
  function fit() { const w = slides[0].offsetWidth || 1280, h = slides[0].offsetHeight || 720;
    deck.style.transform = `scale(${Math.min(innerWidth / w, innerHeight / h)})`; }
  function show(n) { slides[i].classList.remove('active'); i = Math.max(0, Math.min(slides.length - 1, n));
    slides[i].classList.add('active'); history.replaceState(null, '', '#' + (i + 1)); fit(); }
  function next() { const hidden = slides[i].querySelector('.fragment:not(.shown)');
    if (hidden) hidden.classList.add('shown'); else show(i + 1); }
  document.addEventListener('keydown', e => {
    if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) { e.preventDefault(); next(); }
    else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) { e.preventDefault(); show(i - 1); }
    else if (e.key === 'r' || e.key === 'R') slides[i].querySelectorAll('.fragment').forEach(f => f.classList.add('shown'));
    else if (e.key === 'n' || e.key === 'N') document.body.classList.toggle('show-notes');
    else if (e.key === 'f' || e.key === 'F') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    else if (e.key === 'Home') show(0); else if (e.key === 'End') show(slides.length - 1);
  });
  document.addEventListener('click', e => { if (!e.target.closest('a')) next(); });
  addEventListener('resize', fit);
  slides[i].classList.add('active'); fit();
  setTimeout(() => { document.getElementById('hud').style.opacity = 0; }, 4000);
"""


def main():
    parts, num = [], 0
    for section, body, notes in SLIDES:
        backup = section == "Backup"
        label = section if backup else str(num := num + 1)
        parts.append(f'<section class="slide"><span class="section-tag">{section}</span>{body}'
                     f'<div class="notes">{notes}</div>'
                     f'<div class="footer"><span>CS 6352 · Legend Lore · Bradshaw, Walton, Jackson</span><span>{label}</span></div></section>')
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><title>Legend Lore: CS 6352 Final Presentation</title>'
            f'<style>{CSS}</style></head><body><div id="deck">{"".join(parts)}</div>'
            f'<div id="hud">← → navigate · R reveal · N notes · F fullscreen</div><script>{JS}</script></body></html>')
    OUT.write_text(html)
    print(f"wrote {OUT.name}: {len(SLIDES)} slides ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
