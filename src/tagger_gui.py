### Amharic POS tagger with browser UI. Standard library only, no extra packages.

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tagger_core import Tagger  # noqa: E402
from tagset import TAG_INFO  # noqa: E402

EXAMPLES = [
    "የክልሉ መንግስት አስታወቀ ።",
    "ገበሬዎቹ በዚህ አመት ከፍተኛ ምርት አገኙ ።",
    "አዲሱ የሞባይል መተግበሪያ በወጣቶች ዘንድ ተወዳጅ ሆኗል ።",
    "ዝናቡ ዛሬ ጠዋት ጀመረ። መንገዶቹ ለጥቂት ሰአታት ተዘጉ፡፡",
]

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Amharic POS Tagger — HMM + Viterbi</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--mute:#6b6a64;--line:#e3e1da;--accent:#2f5d50;
--n:#dbe9f6;--v:#f8e1cf;--adj:#e2f0d9;--num:#efe3f6;--pron:#f9f0c8;--fn:#e9e7e1;--punc:#f1f1ef;--unk:#c0392b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.45}
.am{font-family:"Noto Sans Ethiopic","Kefa","Abyssinica SIL","Nyala",system-ui,sans-serif}
header{padding:28px 32px 8px;max-width:1100px;margin:auto}
h1{font-size:22px;margin:0 0 4px}header p{margin:0;color:var(--mute);font-size:14px}
main{max-width:1100px;margin:auto;padding:12px 32px 48px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-top:16px}
textarea{width:100%;min-height:90px;font-size:19px;padding:12px;border:1px solid var(--line);border-radius:8px;resize:vertical}
textarea:focus{outline:2px solid var(--accent);border-color:transparent}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:10px}
button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent);padding:8px 18px;font-weight:600}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.ex{font-size:15px}.small{font-size:13px;color:var(--mute)}
.sent{margin-top:6px}.sent h3{font-size:14px;color:var(--mute);font-weight:600;margin:14px 0 8px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{border-radius:9px;padding:6px 10px 5px;text-align:center;border:1.5px solid transparent;min-width:52px}
.chip .w{font-size:20px;display:block}.chip .t{font-size:12px;font-weight:700;letter-spacing:.03em}
.chip.unk{border:1.5px dashed var(--unk)}.chip.unk .t::after{content:" *";color:var(--unk)}
.N{background:var(--n)}.V{background:var(--v)}.ADJ{background:var(--adj)}.NUM{background:var(--num)}
.PRON{background:var(--pron)}.FN{background:var(--fn)}.PUNC{background:var(--punc)}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:14px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:600}
td.am{font-size:17px}.unkc{color:var(--unk);font-weight:600}
details summary{cursor:pointer;color:var(--accent);font-size:14px;margin-top:8px}
.legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:4px 16px;font-size:13px}
.legend b{display:inline-block;width:64px}.err{color:var(--unk)}
</style></head><body>
<header><h1>Amharic POS Tagger</h1>
<p>First-order HMM trained on WIC, decoded with a from-scratch log-space Viterbi. <span id="info"></span></p></header>
<main>
<div class="card">
 <label for="txt" class="small">Amharic text (one or more sentences)</label>
 <textarea id="txt" class="am" placeholder="ለምሳሌ፦ የክልሉ መንግስት አስታወቀ ።"></textarea>
 <div class="row"><button class="primary" id="go">Tag</button>
  <span class="small">or press Ctrl+Enter · examples:</span><span id="exs" class="row" style="margin:0"></span></div>
</div>
<div class="card" id="out" hidden></div>
<div class="card"><details><summary>WIC tagset</summary><div class="legend" id="legend"></div>
<p class="small">Colours: nouns, verbs, adjectives, numbers, pronouns, function words, punctuation.
A dashed red border and * mark a word that is not in the training vocabulary; hover to see its &lt;UNK&gt; class.</p></details></div>
</main>
<script>
const EX = __EXAMPLES__, TAGS = __TAGS__;
const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
function family(t){ if(t==="PUNC")return"PUNC"; if(t.startsWith("NUM"))return"NUM"; if(t.startsWith("PRON"))return"PRON";
  if(t.startsWith("ADJ"))return"ADJ"; if(t==="VN"||t==="VREL"||t==="AUX"||t.startsWith("V"))return"V"; if(t.startsWith("N"))return"N"; return"FN"; }
EX.forEach(s => { const b = el("button", "ex am", s); b.onclick = () => { $("#txt").value = s; run(); }; $("#exs").appendChild(b); });
Object.entries(TAGS).forEach(([t, d]) => { const r = el("div"); r.appendChild(el("b", "", t)); r.appendChild(document.createTextNode(d)); $("#legend").appendChild(r); });
fetch("/api/info").then(r => r.json()).then(i => $("#info").textContent =
  `α = ${i.alpha}, k = ${i.k}, unknown words: ${i.unk_mode}, ${i.tags} tags, ${i.vocab.toLocaleString()} known words.`);
async function run(){
  const text = $("#txt").value.trim(); const out = $("#out"); if(!text) return;
  out.hidden = false; out.replaceChildren(el("p", "small", "Tagging…"));
  try{
    const r = await fetch("/api/tag", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({text})});
    const data = await r.json(); if(!r.ok) throw new Error(data.error || r.status);
    out.replaceChildren();
    data.sentences.forEach((s, k) => {
      const box = el("div", "sent"); const nU = s.tokens.filter(t => t.unk).length;
      box.appendChild(el("h3", "", `Sentence ${k+1} · ${s.tokens.length} tokens · ${nU} unknown · log P(W,T) = ${s.log_score.toFixed(2)}`));
      const chips = el("div", "chips");
      s.tokens.forEach(t => { const c = el("div", `chip ${family(t.tag)}${t.unk ? " unk" : ""}`);
        c.title = `${t.tag}: ${TAGS[t.tag] || ""}` + (t.unk ? `\nunknown word → ${t.mapped}` : "");
        c.appendChild(el("span", "w am", t.word)); c.appendChild(el("span", "t", t.tag)); chips.appendChild(c); });
      box.appendChild(chips);
      const det = el("details"); det.appendChild(el("summary", "", "Table"));
      const tb = el("table"); const hr = el("tr"); ["#", "word", "tag", "meaning", "unknown → class"].forEach(h => hr.appendChild(el("th", "", h))); tb.appendChild(hr);
      s.tokens.forEach((t, i) => { const tr = el("tr"); tr.appendChild(el("td", "", String(i+1))); tr.appendChild(el("td", "am", t.word));
        tr.appendChild(el("td", "", t.tag)); tr.appendChild(el("td", "", TAGS[t.tag] || "")); tr.appendChild(el("td", t.unk ? "unkc" : "", t.unk ? t.mapped : "")); tb.appendChild(tr); });
      det.appendChild(tb); box.appendChild(det); out.appendChild(box);
    });
  }catch(e){ out.replaceChildren(el("p", "err", "Error: " + e.message)); }
}
$("#go").onclick = run;
$("#txt").addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(); });
</script></body></html>"""


def make_handler(tagger, page):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, tagger.info())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/tag":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 200_000:
                    return self._json(413, {"error": "text too long (max ~200 KB)"})
                text = json.loads(self.rfile.read(n).decode("utf-8")).get("text", "")
                sents = []
                for line in str(text).splitlines():
                    if line.strip():
                        sents.extend(tagger.tag_text(line))
                self._json(200, {"sentences": sents})
            except Exception as e:  # report to the page instead of crashing the server
                self._json(400, {"error": str(e)})

        def log_message(self, fmt, *args):
            pass  # keep the terminal quiet

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    tagger = Tagger()
    page = (PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES, ensure_ascii=False))
                .replace("__TAGS__", json.dumps(TAG_INFO, ensure_ascii=False)))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(tagger, page))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Amharic POS tagger GUI running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
