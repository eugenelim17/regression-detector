"""
Cull the obvious junk from shortlist.csv by mechanical rules, then build a
self-contained triage.html you can run in your browser.

The cull is rule-based, not judgment-based -- every rule is listed below so you
can describe it accurately. It only removes rows that fail an objective test.
Which of the survivors are worth using is still your call, one at a time.
"""

import csv
import json
import re
import sys

# --- mechanical cull rules -------------------------------------------------

# a support email is written in first person about the writer's own problem
FIRST_PERSON = re.compile(r"\b(i|i'm|im|my|me|mine|we|our|us)\b", re.I)

# something must be wrong, or being asked
PROBLEM = re.compile(
    r"\b(can'?t|cannot|won'?t|wont|unable|doesn'?t|didn'?t|isn'?t|not working|"
    r"error|issue|problem|broken|failed|failing|stuck|missing|charged|charge|"
    r"refund|locked|lost|help|fix|wrong|never|still|tried|keeps)\b",
    re.I,
)

# physical-world service complaints don't convert into software support email
PHYSICAL = re.compile(
    r"\b(flight|flights|seat|seats|luggage|baggage|suitcase|hotel|room service|"
    r"waiter|waitress|burger|pizza|sandwich|fries|meal|menu|kitchen|table|"
    r"train|platform|bus stop|aisle|cabin|steward|tray|mosquito|toilet|"
    r"blender|shelf|checkout line|cashier|parking)\b",
    re.I,
)

MIN_WORDS = 12
SHOUTING = 0.45  # fraction of letters uppercase -> pure venting


def letters_upper_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 20:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def keep(text: str) -> bool:
    if len(text.split()) < MIN_WORDS:
        return False
    if not FIRST_PERSON.search(text):
        return False
    if not (PROBLEM.search(text) or "?" in text):
        return False
    if PHYSICAL.search(text):
        return False
    if letters_upper_ratio(text) > SHOUTING:
        return False
    return True


# --- build -----------------------------------------------------------------


def main(src: str) -> None:
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    survivors = [r for r in rows if keep(r["text"])]

    by_bucket: dict[str, int] = {}
    for r in survivors:
        by_bucket[r["suggested_bucket"]] = by_bucket.get(r["suggested_bucket"], 0) + 1

    cards = [
        {"id": r["candidate_id"], "bucket": r["suggested_bucket"], "text": r["text"]}
        for r in survivors
    ]

    html = TEMPLATE.replace("__CARDS__", json.dumps(cards))
    with open("triage.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"read {len(rows)} candidates")
    print(f"kept {len(survivors)} after mechanical cull ({len(rows) - len(survivors)} dropped)")
    for b, n in sorted(by_bucket.items()):
        print(f"  {b:10} {n}")
    print("\nwrote triage.html -- open it in your browser")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Golden set triage</title>
<style>
  :root{
    --bg:#faf9f7; --card:#fff; --ink:#1c1b19; --muted:#6b6862;
    --line:#e3e0da; --accent:#3d6b4f; --warn:#8a5a2b;
    color-scheme: light dark;
  }
  @media (prefers-color-scheme:dark){
    :root{--bg:#1a1917;--card:#232220;--ink:#eceae6;--muted:#9c9890;
          --line:#35332f;--accent:#7fae8f;--warn:#c99a63;}
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
       font:15px/1.55 ui-sans-serif,-apple-system,system-ui,sans-serif;
       padding:24px 16px 90px}
  .wrap{max-width:720px;margin:0 auto}
  header{display:flex;justify-content:space-between;align-items:baseline;
         gap:12px;flex-wrap:wrap;margin-bottom:20px}
  h1{font-size:17px;margin:0;font-weight:600;letter-spacing:-.01em}
  .counts{font-size:12.5px;color:var(--muted);font-variant-numeric:tabular-nums}
  .counts b{color:var(--ink);font-weight:600}
  .counts .full{color:var(--warn)}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;
        padding:22px}
  .meta{display:flex;gap:10px;align-items:center;font-size:11.5px;
        color:var(--muted);text-transform:uppercase;letter-spacing:.06em;
        margin-bottom:14px}
  .pill{border:1px solid var(--line);border-radius:99px;padding:2px 9px}
  .tweet{font-size:18px;line-height:1.5;margin:0 0 4px}
  .notes{margin-top:20px;display:none}
  .notes.on{display:block}
  label{display:block;font-size:11.5px;color:var(--muted);margin:12px 0 4px;
        text-transform:uppercase;letter-spacing:.06em}
  input[type=text]{width:100%;padding:9px 11px;border:1px solid var(--line);
    border-radius:8px;background:var(--bg);color:var(--ink);font:inherit;font-size:14px}
  input[type=text]:focus{outline:2px solid var(--accent);outline-offset:-1px;
    border-color:transparent}
  .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;align-items:center}
  .tog{font:inherit;font-size:12.5px;padding:5px 11px;border-radius:7px;
       border:1px solid var(--line);background:var(--bg);color:var(--muted);
       cursor:pointer}
  .tog.sel{background:var(--accent);border-color:var(--accent);color:#fff}
  .tog.bd.sel{background:var(--warn);border-color:var(--warn)}
  .bar{position:fixed;left:0;right:0;bottom:0;background:var(--card);
       border-top:1px solid var(--line);padding:11px 16px;display:flex;
       gap:10px;justify-content:center;flex-wrap:wrap;font-size:13px;
       align-items:center}
  button{font:inherit;font-size:13px;padding:7px 15px;border-radius:8px;
         border:1px solid var(--line);background:var(--bg);color:var(--ink);
         cursor:pointer}
  button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
  kbd{font:inherit;font-size:11px;border:1px solid var(--line);border-radius:4px;
      padding:1px 5px;color:var(--muted);background:var(--bg)}
  .hint{text-align:center;color:var(--muted);font-size:12.5px;margin-top:16px;
        line-height:2}
  .done{text-align:center;padding:60px 20px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Golden set triage</h1>
    <div class="counts" id="counts"></div>
  </header>
  <div id="stage"></div>
  <p class="hint">
    <kbd>S</kbd> skip &nbsp; <kbd>K</kbd> keep &nbsp; <kbd>Enter</kbd> save &amp; next
    &nbsp; <kbd>B</kbd> boundary &nbsp; <kbd>1-4</kbd> set category &nbsp;
    <kbd>N</kbd> jump to next bucket
  </p>
</div>

<div class="bar">
  <button id="back">Back</button>
  <button id="jump">Next bucket →</button>
  <button id="export" class="primary">Export keepers (CSV)</button>
  <span class="counts" id="saved"></span>
</div>

<script>
const CARDS = __CARDS__;
const BUCKETS = ["billing","technical","account","general"];
const TARGET = {billing:32, technical:34, account:30, general:24};
const KEY = "goldentriage.v1";
let state = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = Number(localStorage.getItem(KEY + ".pos") || 0);

const $ = id => document.getElementById(id);
const save = () => {
  localStorage.setItem(KEY, JSON.stringify(state));
  localStorage.setItem(KEY + ".pos", String(i));
  paint();
};

function counts(){
  const by = {};
  Object.values(state).filter(r => r.keep)
    .forEach(r => by[r.bucket] = (by[r.bucket]||0)+1);
  return BUCKETS.map(b => {
    const n = by[b]||0;
    const cls = n >= TARGET[b] ? ' class="full"' : "";
    return `<span${cls}>${b} <b>${n}</b>/${TARGET[b]}</span>`;
  }).join(" &nbsp;·&nbsp; ");
}

function paint(){
  $("counts").innerHTML = counts();
  const n = Object.values(state).filter(r => r.keep).length;
  $("saved").textContent =
    `${n} kept · card ${Math.min(i+1,CARDS.length)} of ${CARDS.length}`;
}

function render(){
  if (i >= CARDS.length){
    $("stage").innerHTML = `<div class="card done"><p class="tweet">That's all ${CARDS.length}.</p>
      <p style="color:var(--muted)">Export your keepers with the button below.</p></div>`;
    paint(); return;
  }
  const c = CARDS[i];
  const s = state[c.id] || {};
  const cur = s.bucket || c.bucket;
  const btns = BUCKETS.map((b,n) =>
    `<button class="tog${b===cur?" sel":""}" data-b="${b}">${n+1} ${b}</button>`).join("");
  $("stage").innerHTML = `
    <div class="card">
      <div class="meta"><span class="pill">${c.bucket}</span><span>${c.id}</span>
        ${s.bucket && s.bucket !== c.bucket ? '<span class="pill">recategorised</span>' : ""}</div>
      <p class="tweet">${c.text.replace(/</g,"&lt;")}</p>
      <div class="notes ${s.keep ? "on" : ""}" id="notes">
        <label for="f1">Situation — what concretely happened</label>
        <input type="text" id="f1" value="${(s.situation||"").replace(/"/g,"&quot;")}">
        <label for="f2">What they want</label>
        <input type="text" id="f2" value="${(s.want||"").replace(/"/g,"&quot;")}">
        <label for="f3">Mood</label>
        <input type="text" id="f3" value="${(s.mood||"").replace(/"/g,"&quot;")}">
        <label>Real category &amp; flags</label>
        <div class="row" id="togs">${btns}
          <button class="tog bd${s.boundary?" sel":""}" id="bd">⚑ boundary</button>
        </div>
      </div>
    </div>`;
  if (s.keep){
    $("f1").focus();
    $("togs").querySelectorAll("[data-b]").forEach(el =>
      el.onclick = () => setBucket(el.dataset.b));
    $("bd").onclick = () => toggleBoundary();
  }
  paint();
}

function collect(){
  const c = CARDS[i];
  if (!$("notes") || !$("notes").classList.contains("on")) return;
  const s = state[c.id] || {};
  state[c.id] = {keep:true, bucket: s.bucket || c.bucket, text:c.text,
    situation:$("f1").value.trim(), want:$("f2").value.trim(),
    mood:$("f3").value.trim(), boundary: !!s.boundary};
}

function setBucket(b){
  const c = CARDS[i];
  if (!state[c.id] || !state[c.id].keep) return;
  collect(); state[c.id].bucket = b; render(); save();
}
function toggleBoundary(){
  const c = CARDS[i];
  if (!state[c.id] || !state[c.id].keep) return;
  collect(); state[c.id].boundary = !state[c.id].boundary; render(); save();
}
function keepCard(){
  const c = CARDS[i];
  state[c.id] = Object.assign({keep:true, bucket:c.bucket, text:c.text,
    situation:"", want:"", mood:"", boundary:false}, state[c.id], {keep:true});
  render(); save();
}
function skip(){ collect(); const c=CARDS[i]; if(state[c.id]) delete state[c.id];
  i++; render(); save(); }
function next(){ collect(); i++; render(); save(); }
function back(){ collect(); if(i>0) i--; render(); save(); }
function jump(){
  collect();
  const here = CARDS[Math.min(i, CARDS.length-1)].bucket;
  let j = i;
  while (j < CARDS.length && CARDS[j].bucket === here) j++;
  i = j; render(); save();
}

document.addEventListener("keydown", e => {
  const typing = e.target.tagName === "INPUT" && e.target.type === "text";
  if (e.key === "Enter"){ e.preventDefault(); next(); return; }
  if (typing) return;
  const k = e.key.toLowerCase();
  if (k === "s"){ e.preventDefault(); skip(); }
  if (k === "k"){ e.preventDefault(); keepCard(); }
  if (k === "b"){ e.preventDefault(); toggleBoundary(); }
  if (k === "n"){ e.preventDefault(); jump(); }
  if ("1234".includes(k)){ e.preventDefault(); setBucket(BUCKETS[+k-1]); }
});

$("back").onclick = back;
$("jump").onclick = jump;
$("export").onclick = () => {
  collect();
  const rows = [["candidate_id","category","tool_guess","boundary",
                 "situation","what_they_want","mood","source_text"]];
  Object.entries(state).filter(([,r]) => r.keep).forEach(([id,r]) => {
    const card = CARDS.find(c => c.id === id) || {};
    rows.push([id, r.bucket, card.bucket||"", r.boundary?"YES":"",
               r.situation, r.want, r.mood, r.text]);
  });
  const csv = rows.map(r => r.map(v =>
    `"${String(v).replace(/"/g,'""')}"`).join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type:"text/csv"}));
  a.download = "keepers.csv"; a.click();
};

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "shortlist.csv")
