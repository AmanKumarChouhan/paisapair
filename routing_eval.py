"""Probe whether the local model selects the right evidence source. No raw dataset input."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from agents import LocalModel

# Pairs cover identical intent types. The test is small and manually authored.
PROBES = [
    ('How many UPI payments were evaluated?', 'How many Bitcoin transfers were tested?'),
    ('What is the graph model recall for synthetic shops and relays?', 'What is the random forest recall on the blockchain?'),
    ('Where are the kirana false alarms?', 'Which Elliptic results count false positives?'),
    ('Show the sender-only baseline.', 'Show the 94-feature baseline.'),
    ('How many simulated money relays were missed?', 'How many transactions have unknown class labels?'),
    ('How many shops are in the simulated portfolio?', 'What occurred in steps 43 through 49?'),
    ('Find the payment simulation with 600 test examples.', 'Find the real transaction dataset with 49 snapshots.'),
    ('Is the matched merchant pair included?', 'What data was used for the Weber paper replication?'),
]
TOOLS = {
    'UPI': 'Synthetic Indian payments, kirana shops, sender-only baseline, simulated money relays.',
    'BTC': 'Elliptic Bitcoin, real blockchain transactions, unknown labels, random forests, Weber et al.',
}


def choose(model, question, order, method):
    if method == 'letters':
        labels = dict(zip(('A','B'), order))
    else:
        labels = {k:k for k in order}
    menu = '\n'.join(f'{label}: {TOOLS[key]}' for label,key in labels.items())
    prompt = (f'Pick the report that can answer the question.\n{menu}\n'
              f'Question: {question}\nRespond only with {" or ".join(labels)}.')
    raw = model.ask(prompt, 4).strip(' .\n').upper()
    return labels.get(raw, 'abstain')


def evaluate(model):
    model.ask('Output only OK.', 2)  # exclude model load and initial warmup
    results = {}
    for method in ('letters','names'):
        rows=[]
        for i,pair in enumerate(PROBES):
            for j,question in enumerate(pair):
                target=('UPI','BTC')[j]
                order=('UPI','BTC') if i%2==0 else ('BTC','UPI')
                start=perf_counter()
                choice=choose(model,question,order,method)
                ms=(perf_counter()-start)*1000
                rows.append(dict(question=question,expected=target,first=order[0],choice=choice,ms=round(ms,2)))
        results[method] = dict(n=len(rows), correct=sum(r['choice']==r['expected'] for r in rows),
                               abstentions=sum(r['choice']=='abstain' for r in rows),
                               median_ms=round(median(r['ms'] for r in rows),2), rows=rows)
    return results


def report_for(question, model, scope):
    """Human-selected scope must agree with the agent. No queries reach either dataset."""
    if scope not in TOOLS:
        raise ValueError('Choose UPI or BTC')
    choice=choose(model,question,('UPI','BTC'),'names')
    if choice != scope:
        return None
    path = {'UPI':'report.json', 'BTC':'elliptic_report.json'}[scope]
    return json.loads(Path(path).read_text(encoding='utf8'))


if __name__ == '__main__':
    output=evaluate(LocalModel())
    Path('routing_report.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    for key,row in output.items():
        print(key, {k:v for k,v in row.items() if k!='rows'})
