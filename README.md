# PaisaPair · Payment graph experiments

**Can a model tell a kirana shop settling a supplier bill from a possible money relay when both send ₹3,000?**

PaisaPair is a local, AI-assisted research prototype. It tests what payment links add in **two separate settings**. The first uses simulated UPI-style payments and PyTorch. The second uses real Bitcoin transactions from Elliptic and random forests. The two experiments have different labels and units of analysis. No accounts, training examples, weights or scores move between them.

The review demo uses two bounded AI agents to organise evidence and draft a question for a human reviewer. It cannot move money, block payments or access UPI. The report router can only read aggregate results.

**[Download the interactive demo](https://raw.githubusercontent.com/AmanKumarChouhan/paisapair/main/index.html)** and open the saved HTML file in your browser. Or clone this repository and open `index.html` directly. The demo works offline with recorded model outputs. The two examples are deliberately constructed and separate from the test set.

## Real Bitcoin transactions · Elliptic

**The overall score hides a failure.** Adding incoming transaction features raised illicit-class F1 from 0.778 to 0.804 on 16,670 later labelled transactions. In the last seven snapshots that model found just 3 of 169 illicit transactions, with 34 false alarms. An operational review would need performance monitoring by time period, fresh labels and an escalation path when recall falls.

| Random forest inputs | Precision | Recall | F1 | Average precision | F1, steps 35–42 | F1, steps 43–49 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 94 local features | 0.885 | 0.694 | 0.778 | 0.770 | 0.870 | 0.028 |
| Local + incoming-only aggregates | 0.920 | 0.714 | 0.804 | 0.774 | 0.897 | 0.029 |
| All 166 published features | 0.908 | 0.721 | 0.804 | 0.779 | 0.897 | 0.029 |

### Reproduction and extension

I followed the random-forest protocol in [Weber et al., Table 1](https://arxiv.org/abs/1908.02591) with scikit-learn 1.8.0, 50 trees and 50 candidate features per split. Steps 1–34 supplied 29,894 labelled training nodes. Steps 35–49 supplied 16,670 labelled test nodes, including 1,083 illicit transactions. There are 203,769 transactions and 234,355 directed edges. The 157,205 unknown labels never become training targets or evaluation outcomes. The fixed positive cutoff is strictly above 0.5. No test labels enter threshold or feature selection.

The paper reported F1 of 0.694 and 0.788 for local and full features. This run reproduces the direction of the comparison, with different exact values. It uses a fixed seed of 47 and current library defaults. I did not tune against the published results. The paper discusses a change around step 43, so the report also breaks out the two test periods with the same fitted models.

For the additional incoming-only experiment, I joined edges by transaction ID and appended the number of unique predecessors and their mean local attributes (excluding time). These features can use unlabelled neighbours, never their labels. The published aggregates include outgoing information, which could be unavailable when a payment arrives. All three scores are retrospective. The data cannot establish real-time performance, validate a UPI detector or identify the intent of a payee. [Code](elliptic_eval.py) · [counts and metrics](elliptic_report.json)

### Rebuild the Bitcoin report

Download the original version 1 ZIP from [Elliptic on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). The publisher lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Keep the archive outside this repository. No raw data, row-level predictions, model weights or processed dataset are included.

```sh
python -m pip install -r requirements.txt
python elliptic_eval.py /path/to/elliptic-data-set.zip
python demo.py
```

The loader expects the three original CSVs inside `elliptic_bitcoin_dataset/`. It joins classes by ID, validates IDs and snapshot boundaries and writes only summary metrics. The download used here had SHA-256 `70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717`.

## Synthetic UPI · The matched pair

Both senders receive six credits of ₹600 and propose paying ₹3,000 to a destination that four other accounts have paid. All four peers had the same number of receipts and paid the same amount across scenarios. Only their **receipt timing** changes.

| Model score | A · shop settlement | B · possible relay |
| --- | ---: | ---: |
| Sender only | 0.403 | 0.403 |
| With peer history | 0.019 | 0.726 |

In A, peers received funds about two hours before paying. In B, the gap is 12–17 minutes. A legitimate settlement can also happen quickly. This is a reason to ask a question, never proof of wrongdoing. Scores are uncalibrated.

### What the UPI benchmark shows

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

## Do agents look up the right report?

We tested Qwen2.5-0.5B-Instruct on 16 manually written requests, eight per domain, with the menu order balanced within each domain. The same probes ran once with each naming scheme on CPU. The first model call was excluded from latency. The test checks the raw routing decision before safeguards. Abstentions count as incorrect.

| Tool labels | Correct | Abstentions | Median per question |
| --- | ---: | ---: | ---: |
| A / B | 9 of 16 | 0 | 2.07 s |
| UPI / BTC | 8 of 16 | 1 | 2.12 s |

Neither result supports automatic report selection. In [routing_eval.py](routing_eval.py), `report_for` requires an explicit domain and refuses mismatches or malformed output. Only a matching named choice can open the corresponding local metrics file. Real transaction rows never enter prompts. The HTML demo keeps navigation manual. These are small diagnostic runs, not estimates of production routing accuracy or cost. [Per-question results](routing_report.json)

## Reproduce the UPI demo and run all tests

Python 3.11 on CPU. Use a virtual environment. The saved demo has no dependencies.

```sh
python -m pip install -r requirements.txt
python graph.py
python -m unittest -v
python agents.py
python routing_eval.py
python demo.py
```

The tests work offline with the checked-in traces and aggregate reports. The first run of `agents.py` downloads approximately 1 GB of public Qwen weights from a pinned Hugging Face revision. Set `PAISAPAIR_MODEL` to a local copy to run without a download. Run the tests again after regenerating. Small numerical differences or different model wording may occur across systems.

## What I would test next

Compare multiple simulation seeds, stress-test seasonal merchant collections and evaluate tool choice and generated question quality on independently labelled scenarios. A safe real-world assessment would need authorised data, privacy review and analyst oversight. Do not enter real financial information into this demo.
