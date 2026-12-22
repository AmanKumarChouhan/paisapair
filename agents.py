"""Two bounded, read-only agents. No transaction text, identity or labels enter prompts."""
import json
import os
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from simulator import encode, matched_pair

SOURCES = [
    ('relay', 'RBI · Money mule awareness',
     'https://m.rbi.org.in/financialeducation/FLW2026/English/69652_RBI%20FLW%20Money%20Mule%20POSM_Poster%20A3.pdf',
     'Forwarding funds for a stranger may involve a money mule. Check who requested the transfer.'),
    ('commission', 'RBI Ombudsman · BE(A)WARE, p. 19',
     'https://rbi.org.in/commonman/Upload/english/Content/PDFs/English%20BEAWARE.pdf#page=19',
     'A commission offer to receive and pass along money can conceal a chain of transfers.'),
    ('payee', 'NPCI · MyUPI',
     'https://www.npci.org.in/product/myupi.html',
     'Check the intended payee and beneficiary details before authorising a payment.'),
    ('supplier', 'Synthetic comparison · merchant',
     None, 'A kirana shop may pool receipts to pay a shared wholesale supplier. Check for a supplier invoice.'),
    ('uncertain', 'Demo review policy',
     None, 'A shared destination or a high score alone cannot establish fraud. Record missing context.'),
]
# The first three entries are short paraphrases with project-specific review questions.
INDEX = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
MATRIX = INDEX.fit_transform([s[3] for s in SOURCES])


def retrieve(query):
    similarity = (INDEX.transform([query]) @ MATRIX.T).toarray()[0]
    return [SOURCES[i] for i in similarity.argsort()[::-1][:2] if similarity[i] > 0]


class LocalModel:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        repo = os.environ.get('PAISAPAIR_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
        args = {} if Path(repo).is_dir() else {'revision':'7ae557604adf67be50417f59c2c2f167def9a775'}
        self.tok = AutoTokenizer.from_pretrained(repo, **args)
        self.model = AutoModelForCausalLM.from_pretrained(repo, use_safetensors=True,
                                                        dtype=torch.float32, **args).eval()

    def ask(self, task, tokens):
        import torch
        messages = [{'role':'system','content':'You assist a human reviewing fictional payment records. Follow the requested output format.'},
                    {'role':'user','content':task}]
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.tok(prompt, return_tensors='pt')
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=tokens,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def investigate(case, model):
    """Investigator chooses the first tool; the second always checks the alternative."""
    root, peers = encode(case.history, case.proposed)
    tools = {
        'A': ('sender receipts', lambda: f'{int(root[1])} payers credited the sender before this transfer.'),
        'B': ('peer timing', lambda: f'{sum(p[3] >= .8 for p in peers)} of {len(peers)} prior senders received most credits within an hour of paying this destination.')
    }
    choice = model.ask(f'Task: Check peer timing for {len(peers)} peers. '
                       'Tools: A = sender receipts. B = peer timing. '
                       'Which tool matches the task? Output the letter only.', 2).strip(' .')
    sequence = ['B','A'] if choice == 'B' else ['A','B']
    trail = [{'tool':tools[k][0], 'observation':tools[k][1]()} for k in sequence]
    if not len(peers):
        return trail, 'shared destination missing context', 'insufficient history'
    rapid = sum(p[3] >= .8 for p in peers) * 2 >= len(peers)
    query = ('forwarding funds for a stranger transfer shared supplier invoice' if rapid else
             'kirana supplier invoice intended payee beneficiary details')
    return trail, query, choice if choice in tools else 'fallback'


def review(case, model):
    """Reviewer retrieves context, then generates a question. Reject non-questions and unknown outputs."""
    trail, query, selection = investigate(case, model)
    notes = retrieve(query)
    result = dict(first_choice=selection, evidence=trail, search=query,
                  sources=[n[0] for n in notes], question=None, generated=False)
    if not notes or selection == 'insufficient history':
        return result
    prompt = ('A reviewer needs a question. Based on the following note, write one short '
              'verification question (no more than 9 words). Ask about the purpose of a '
              'transfer or a supplier invoice. Reply with just the question. Note: ')
    for note in notes:
        draft = model.ask(prompt + note[3], 40).strip(' "')
        if acceptable(draft, [note]):
            result.update(question=draft, generated=True, basis=note[0])
            break
    return result


def acceptable(text, notes):
    import re
    words = set(re.findall('[a-z]+', text.lower()))
    anchors = set(re.findall('[a-z]+', ' '.join(n[3] for n in notes).lower()))
    return bool(re.fullmatch(r"(Is|Was|Who|Does|Can|What|Why|Did) [a-zA-Z ,'-]{6,150}\?", text)
                and words & anchors & {'transfer','supplier','invoice','payee','beneficiary','funds','payment','money','receipts'}
                and not words & {'fraud','fraudulent','criminal','mule','suspicious','guilty','block',
                                 'pin','account','otp','password','phone','name','identity','address','number'})


if __name__ == '__main__':
    model = LocalModel()
    results = [review(c, model) for c in matched_pair()]
    print(json.dumps(results, indent=2))
    Path('reviews.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf8')
