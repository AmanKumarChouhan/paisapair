"""Generate a standalone, offline review of saved outputs. No request ever leaves the page."""
import json
from html import escape
from pathlib import Path
from agents import SOURCES

report = json.loads(Path('report.json').read_text())
traces = json.loads(Path('reviews.json').read_text())
notes = {s[0]:s for s in SOURCES}


def panel(i):
    trace = traces[i]
    question = escape(trace['question'] or 'No grounded question passed validation.')
    citations = []
    for key in trace['sources']:
        _, title, url, note = notes[key]
        title = escape(title)
        if url:
            title = f'<a href="{escape(url)}" target="_blank" rel="noopener">{title} ↗</a>'
        citations.append(f'<li>{title}<br>{escape(note)}</li>')
    calls = ''.join('<li>'+escape(x['observation'])+'</li>' for x in trace['evidence'])
    return f"""
    <article>
      <span class="tag">CASE {'AB'[i]}</span>
      <h2>{['Kirana settlement','Possible relay'][i]}</h2>
      <div class="route"><span>6 payers</span> → <span>Sender</span> → <span>₹3,000</span> → <b>Payee</b></div>
      <p>Other accounts paying the same destination</p>
      <div class="peers">{''.join('<span>Peer '+str(j+1)+'</span>' for j in range(4))}</div>
      <p class="timing">{['Older receipts · 120–125 min before payout','Recent receipts · 12–17 min before payout'][i]}</p>
      <div class="meter"><b id="value{i}"></b><span id="decision{i}"></span></div>
      <progress max="1" id="bar{i}"></progress>
      <small>Model score · uncalibrated</small>
      <div class="ask"><b>Local model draft</b><p>{question}</p>
      <small>Reviewer check · {['Does a supplier invoice match this payout?', 'Was the sender asked to forward funds for someone else?'][i]}</small></div>
      <details><summary>Evidence and retrieved notes</summary>
      <ol>{calls}</ol><ul>{''.join(citations)}</ul></details>
    </article>"""


def row(name, key):
    m = report[key]
    return f"<tr><th>{name}</th><td>{m['average_precision']:.3f}</td><td>{m['true_positives']} / {report['test_positives']}</td><td>{m['false_positives']}</td><td>{m['shop_false_alarms']} / {m['shops']}</td></tr>"


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PaisaPair · UPI review lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ee;color:#102f31;font:16px/1.45 'Segoe UI',sans-serif}
main{max-width:1040px;margin:32px auto;padding:0 20px}header,.meter,.route,.peers,nav{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
header{border-bottom:1px solid #b7c8c4;padding-bottom:14px}header b{font-size:24px;letter-spacing:-.8px}small,header span{color:#496462}
h1{font-size:clamp(32px,5vw,52px);line-height:1.05;letter-spacing:-1.7px;margin:30px 0 12px}h2{font-size:23px;margin:4px 0 16px}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}article,footer{background:white;border:1px solid #d9ded7;padding:22px;border-radius:15px}
nav{justify-content:flex-start}button{font:inherit;border:1px solid #95b0a7;background:transparent;color:#133a35;border-radius:30px;padding:8px 18px;cursor:pointer}
button[aria-pressed=true]{background:#114741;color:white}.route{font-size:14px;background:#eff5f0;padding:13px 10px;border-radius:8px}
.peers span{border:1px solid #bcd2cd;padding:5px 9px;border-radius:7px;font-size:14px}
.timing,.tag{color:#076854;font-weight:600;font-size:14px}.tag{letter-spacing:1px}article+article .timing,article+article .tag{color:#a24310}
.meter b{font-size:32px;letter-spacing:-1px}progress{width:100%;accent-color:#057c69}progress.hot{accent-color:#bc581e}
.ask{background:#f5f4ee;border-radius:8px;padding:14px;margin:16px 0}.ask p{margin:3px 0}
summary,a{cursor:pointer;color:#006d61;font-weight:600}li{margin:7px 0}footer{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;text-align:right;border-bottom:1px solid #dbe3de}th:first-child{text-align:left}footer p{font-size:14px}
@media(max-width:730px){section{grid-template-columns:1fr}article,footer{padding:14px}td,th{padding:8px}main{padding:0 12px}}
</style>
<main><header><b>PaisaPair</b><span>UPI review lab &nbsp; / &nbsp; Synthetic data only</span></header>
<h1>Same ₹3,000. Different histories.</h1>
<p>Two senders pool six receipts of ₹600 each. Only the timing of other payers’ incoming funds changes.
Switch models to see what the payment graph adds.</p>
<nav><button id="sender" aria-pressed="false">Sender only</button><button id="graph" aria-pressed="true">With graph</button></nav>
<p id="caption" aria-live="polite"></p><section>""" + panel(0)+panel(1)+"""
</section><footer><h2>Held-out results · 600 synthetic payments</h2>
<table><thead><tr><th>Model</th><th>Average precision</th><th>Relays found</th><th>False alarms</th><th>Shop false alarms</th></tr></thead>
<tbody>""" + row('Sender only','sender')+row('With graph','graph')+"""
</tbody></table>
<p>Each model targets a 15% review rate on the validation set. Actual test volumes differ. Model scores are for review prioritisation only. Synthetic labels and patterns were designed together. Real-world performance is unknown.</p>
<small>This offline replay uses saved Qwen questions and graph outputs. The switch changes scoring only. No account is classified as guilty and no payment is executed or blocked.</small></footer></main>
<script>
const report="""+json.dumps(report)+""";
const element=id=>document.getElementById(id);
function show(key){
 const m=report[key];
 for (const k of ['sender','graph']) element(k).setAttribute('aria-pressed',String(k===key));
 element('caption').textContent=(key==='graph'?'The model aggregates other payers’ histories.':'The sender looks identical in both cases.')+' Review threshold: '+m.threshold.toFixed(3);
 m.pair.forEach((x,i)=>{
   element('value'+i).textContent=x.toFixed(3);
   element('decision'+i).textContent=x>=m.threshold?'Prioritise for review':'Below review threshold';
   element('bar'+i).value=x;
   element('bar'+i).classList.toggle('hot',x>=m.threshold);
 })
}
for(const k of ['sender','graph']) element(k).onclick=()=>show(k);
show('graph');
</script></html>"""
Path('index.html').write_text(html, encoding='utf8')
