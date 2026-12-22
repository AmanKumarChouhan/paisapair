"""Generate a standalone, offline review of saved outputs. No request ever leaves the page."""
import json
from html import escape
from pathlib import Path
from agents import SOURCES

report = json.loads(Path('report.json').read_text())
btc = json.loads(Path('elliptic_report.json').read_text())
router = json.loads(Path('routing_report.json').read_text())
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


def bitcoin_panel():
    names = [('local','Local only'),('incoming','Local + incoming'),('published','All published')]
    rows = []
    for key,title in names:
        model = btc['models'][key]
        full = model['overall']
        rows.append(f"""<tr><th>{title}</th><td>{full['precision']:.3f}</td>
        <td>{full['recall']:.3f}</td><td><b>{full['f1']:.3f}</b></td>
        <td>{full['average_precision']:.3f}</td><td>{full['missed']}</td></tr>""")
    drift = ''.join(f"""<tr><th>{title}</th><td>{btc['models'][key]['steps_35_42']['f1']:.3f}</td>
        <td>{btc['models'][key]['steps_43_49']['f1']:.3f}</td></tr>""" for key,title in names)
    return f"""<div id="btc">
    <h2>Bitcoin · Elliptic benchmark</h2>
    <p>Separate experiment on {btc['nodes']:,} real Bitcoin transactions. Training used {btc['train']:,}
    labelled transactions in steps 1–34. Evaluation used {btc['test']:,} in steps 35–49, including
    {btc['test_illicit']:,} labelled illicit. We excluded {btc['unknown']:,} unknown labels from fitting and scoring.</p>
    <footer><h2>What do graph features add?</h2>
    <table><thead><tr><th>Random forest</th><th>Precision</th><th>Recall</th><th>F1</th>
    <th>Average precision</th><th>Missed</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
    <p>Local uses 94 features. Incoming adds the count and mean features of direct predecessors.
    The full release also uses outgoing neighbours, which may only become visible later.
    All three runs are retrospective. They do not validate the UPI model.</p></footer>
    <footer><h2>How stable is illicit-class F1?</h2>
    <table><thead><tr><th>Inputs</th><th>Steps 35–42</th><th>Steps 43–49</th></tr></thead>
    <tbody>{drift}</tbody></table>
    <p>The models stay fixed across both periods. Inspect late performance before relying on pooled metrics.</p>
    <a href="https://arxiv.org/abs/1908.02591">Paper ↗</a> &nbsp; <a href="https://www.kaggle.com/datasets/ellipticco/elliptic-data-set">Dataset ↗</a></footer></div>"""


def routing_panel():
    rows = ''.join(f"""<tr><th>{title}</th><td>{router[k]['correct']} / {router[k]['n']}</td>
    <td>{router[k]['abstentions']}</td><td>{router[k]['median_ms']:.0f} ms</td></tr>"""
                   for k,title in [('letters','A or B'),('names','UPI or BTC')])
    return f"""<div id="router"><h2>Can Qwen choose the right report?</h2>
    <p>We tested two tool menus on the same 16 questions, split evenly between synthetic UPI and real Bitcoin.
    A wrong choice could put the right statistic against the wrong population.</p>
    <footer><table><thead><tr><th>Tool labels</th><th>Correct</th><th>Abstentions</th><th>Median latency</th>
    </tr></thead><tbody>{rows}</tbody></table>
    <p>Local Qwen2.5-0.5B-Instruct, one CPU run after warmup. Abstentions count as incorrect.
    The report reader returns nothing when the chosen tool disagrees with the user-selected domain.
    The numbers measure routing, not fraud detection or the quality of generated answers.</p></footer></div>"""


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PaisaPair · Payment review lab</title>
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
footer, #btc, #router {margin:25px 0}
.jump{margin:20px 0 12px;display:flex;gap:18px;flex-wrap:wrap}
.jump a{text-decoration:none;border-bottom:1px solid currentColor}
#btc,#router{padding-top:24px;border-top:1px solid #b7c8c4}
</style>
<main><header><b>PaisaPair</b><span>Payment review lab &nbsp; / &nbsp; Offline experiments</span></header>
<nav class="jump"><a href="#upi">Synthetic UPI</a><a href="#btc">Real Bitcoin</a><a href="#router">Agent evaluation</a></nav>
<div id="upi"><b class="tag">SYNTHETIC UPI</b>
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
<small>This offline replay uses saved Qwen questions and graph outputs. The switch changes scoring only. No account is classified as guilty and no payment is executed or blocked.</small></footer></div>
""" + bitcoin_panel() + routing_panel() + """</main>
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
