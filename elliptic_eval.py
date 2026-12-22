"""Offline, retrospective Elliptic evaluation. Reads the original ZIP, saves metrics only."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from scipy.sparse import csr_matrix

SEED = 47
PREFIX = 'elliptic_bitcoin_dataset/elliptic_txs_'


def read_release(path):
    with ZipFile(path) as z:
        def table(kind, **opts):
            with z.open(PREFIX + kind + '.csv') as f:
                return pd.read_csv(f, **opts)
        features = table('features', header=None, dtype={0:'int64', **{i:'float32' for i in range(1,167)}})
        labels = table('classes', dtype={'txId':'int64','class':str})
        edges = table('edgelist')
    if features.shape != (203769,167) or edges.shape != (234355,2):
        raise ValueError('Expected the original Elliptic Bitcoin release, version 1')
    ids = pd.Index(features.pop(0))
    if not ids.is_unique or not labels.txId.is_unique or len(ids) != len(labels):
        raise ValueError('Invalid transaction identifiers')
    classes = labels.set_index('txId')['class'].reindex(ids)
    if not classes.isin(['1','2','unknown']).all():
        raise ValueError('Unmatched ID or unsupported class')
    y = classes.map({'1':1,'2':0,'unknown':-1}).to_numpy(dtype=np.int8)
    x = features.to_numpy(dtype=np.float32)
    src, dst = (ids.get_indexer(edges[k]) for k in ['txId1','txId2'])
    if min(src.min(),dst.min()) < 0 or not np.isfinite(x).all():
        raise ValueError('Invalid edge endpoint or nonfinite input')
    step = x[:,0].astype(int)
    if not np.array_equal(step,x[:,0]) or set(step) != set(range(1,50)):
        raise ValueError('Invalid time steps')
    if not (step[src] == step[dst]).all():
        raise ValueError('Unexpected cross-snapshot edge')
    return x, y, step, src, dst


def masks(step, y):
    # Unknown nodes supply no training targets or test outcomes.
    return (step <= 34) & (y >= 0), (step > 34) & (y >= 0)


def incoming(local, src, dst):
    """Neighbour features use input edges only. No labels or class indicators."""
    n = len(local)
    if min(src.min(),dst.min()) < 0 or max(src.max(),dst.max()) >= n:
        raise ValueError('Invalid edge endpoint')
    adjacency = csr_matrix((np.ones(len(src), dtype=np.float32), (dst,src)), shape=(n,n))
    adjacency.data[:] = 1  # one vote per distinct predecessor
    count = np.asarray(adjacency.sum(axis=1))
    mean = (adjacency @ local) / np.maximum(count,1)
    return np.column_stack((count,mean))


def measure(y, score):
    # Tie goes to the lower class (licit), matching sklearn.predict.
    predicted = score > .5
    prec, rec, f1, _ = precision_recall_fscore_support(y, predicted, average='binary',zero_division=0)
    ap = average_precision_score(y,score) if y.any() else None
    return dict(n=len(y), illicit=int(y.sum()), true_positives=int(y[predicted].sum()),
                false_positives=int((1-y[predicted]).sum()), missed=int(y[~predicted].sum()),
                precision=round(float(prec),6), recall=round(float(rec),6), f1=round(float(f1),6),
                average_precision=None if ap is None else round(float(ap),6))


def benchmark(path):
    x,y,t,src,dst = read_release(path)
    train, test = masks(t,y)
    print('Loaded',len(y),'nodes,',len(src),'edges.',flush=True)
    result = dict(source='ellipticco/elliptic-data-set v1',seed=SEED,sklearn=sklearn.__version__,
                  nodes=len(y),edges=len(src),unknown=int((y<0).sum()),train=int(train.sum()),
                  train_illicit=int(y[train].sum()),test=int(test.sum()),test_illicit=int(y[test].sum()),
                  train_steps=[1,34],test_steps=[35,49],models={})
    # Columns 1..94 include the time step. Columns 95..166 are published aggregates.
    for name in ('local','published','incoming'):
        if name=='incoming':
            # Exclude step from the mean, since all neighbours share the same step.
            extra = incoming(x[:,1:94],src,dst)
            a,b = [np.column_stack((x[m,:94],extra[m])) for m in (train,test)]
            del extra
        else:
            end = 94 if name=='local' else 166
            a,b = x[train,:end], x[test,:end]
        clf = RandomForestClassifier(n_estimators=50, max_features=50, random_state=SEED,n_jobs=2)
        clf.fit(a,y[train])
        prob = clf.predict_proba(b)[:,1]
        metrics = dict(features=a.shape[1],overall=measure(y[test],prob))
        for start,end in [(35,42),(43,49)]:
            mask = (t[test]>=start) & (t[test]<=end)
            metrics[f'steps_{start}_{end}'] = measure(y[test][mask],prob[mask])
        result['models'][name]=metrics
        print(name,metrics['overall'],flush=True)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_path',type=Path)
    result=benchmark(parser.parse_args().zip_path)
    Path('elliptic_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
