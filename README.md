# PaisaPair

**Can a model tell a kirana shop settling a supplier bill from a possible money relay when both send ₹3,000?**

PaisaPair is a local, AI-assisted research prototype for reviewing **fictional UPI-style payments**. It compares a sender-only neural network against a graph model, then uses two bounded AI agents to organise evidence and draft a question for a human reviewer. It cannot move money, block a payment or access UPI.

**[Download the interactive demo](https://raw.githubusercontent.com/AmanKumarChouhan/paisapair/main/index.html)** and open the saved HTML file in your browser. Or clone this repository and open `index.html` directly. The demo works offline with recorded model outputs. The two examples are deliberately constructed and separate from the test set.

## The matched pair

Both senders receive six credits of ₹600 and propose paying ₹3,000 to a destination that four other accounts have paid. All four peers had the same number of receipts and paid the same amount across scenarios. Only their **receipt timing** changes.

| Model score | A · shop settlement | B · possible relay |
| --- | ---: | ---: |
| Sender only | 0.403 | 0.403 |
| With peer history | 0.019 | 0.726 |

In A, peers received funds about two hours before paying. In B, the gap is 12–17 minutes. A legitimate settlement can also happen quickly. This is a reason to ask a question, never proof of wrongdoing. Scores are uncalibrated.

## What the benchmark shows

A seeded simulator generates 3,000 isolated transaction networks. Train on the first 1,800, select thresholds on the next 600 and evaluate once per model on the last 600. Account IDs never cross splits. Only events strictly earlier than the proposed payment can contribute, and each peer's features stop before its payment.

| Held-out metric | Sender only | With graph |
| --- | ---: | ---: |
| Average precision | 0.3188 | 0.5723 |
| Relay cases found out of 86 | 34 | 48 |
| Relay cases missed | 52 | 38 |
| False alarms among all 514 negatives | 63 | 33 |
| False alarms among 160 synthetic shops | 43 | 21 |
| Precision at chosen threshold | 35.1% | 59.3% |
| Recall at chosen threshold | 39.5% | 55.8% |

Each model uses the 85th percentile of its validation scores as its threshold. This targets a 15% review rate on validation. The test queues contain 97 and 81 cases respectively. Average precision compares the rankings across thresholds. See [raw metrics](report.json).

**Important limitation.** The simulation intentionally makes rapid peer activity more common in relay cases. It also includes shops with similar behaviour. The model learns that assumption. These numbers measure one synthetic experiment with one seed. They say nothing about accuracy on real customers, real UPI traffic or demographic fairness.

## From payment history to a review question

1. **Graph learning.** [simulator.py](simulator.py) extracts sender amount, distinct payer count, outgoing-to-incoming amount ratio and recent receipt share. [graph.py](graph.py) learns an eight-dimensional message per prior payer, averages messages by payee and scores the proposed edge with PyTorch. The ablation gives the same architecture the sender features alone. No labels, account IDs or cohort names enter the model.
2. **Investigator.** A local Qwen2.5-0.5B-Instruct model chooses the order of two read-only tools. Both tools must run. One counts payers, the other inspects the timing of credits to peers. A deterministic rule translates observations into search terms. No free-form model output can execute code.
3. **Review agent.** [agents.py](agents.py) retrieves up to two short notes using TF-IDF and uses a retrieved note to generate a question. A format and vocabulary check rejects some unsupported or sensitive outputs. The reviewer tries the next note on rejection and otherwise abstains. The question never affects the score. [Saved traces](reviews.json) show tool calls, retrieval IDs and outputs.
4. **Human review.** Expand evidence in the demo. Check the merchant explanation alongside the possible relay. Question validation is heuristic. Two sample generations do not establish LLM safety or reliability.

The retrieval corpus contains original summaries of [RBI money mule awareness](https://m.rbi.org.in/financialeducation/FLW2026/English/69652_RBI%20FLW%20Money%20Mule%20POSM_Poster%20A3.pdf), [RBI Ombudsman BE(A)WARE, p. 19](https://rbi.org.in/commonman/Upload/english/Content/PDFs/English%20BEAWARE.pdf#page=19), [NPCI MyUPI](https://www.npci.org.in/product/myupi.html), and two explicitly local notes. The scenario, review logic and thresholds are independent demo choices.

**Observed failure modes.** The small model picked the sender tool first in both examples, even when prompted to check peer timing. Running both tools preserves the missing evidence. The shop question also asks why an invoice is needed instead of whether one exists. The demo displays the raw draft beside a manually written reviewer check so these limitations remain visible.

## Reproduce locally

Python 3.11 on CPU. Use a virtual environment. The saved demo has no dependencies.

```sh
python -m pip install -r requirements.txt
python graph.py
python -m unittest -v
python agents.py
python demo.py
```

The tests work offline with the checked-in traces. The first run of `agents.py` downloads approximately 1 GB of public Qwen weights from a pinned Hugging Face revision. Set `PAISAPAIR_MODEL` to a local copy to run without a download. Run the tests again after regenerating. Small numerical differences or different model wording may occur across systems.

## What I would test next

Compare multiple simulation seeds, stress-test seasonal merchant collections and evaluate tool choice and generated question quality on independently labelled scenarios. A safe real-world assessment would need authorised data, privacy review and analyst oversight. Do not enter real financial information into this demo.
