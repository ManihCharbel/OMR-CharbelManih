"""SMT-style text metrics. Requires reference and prediction in the SAME encoding.

Tokenization follows upstream fdeb7c3 eval_functions.py. These are not the
same as note metrics and must not be run on XML text versus kern text.
"""
import argparse,json
from pathlib import Path

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def units(text,level):
    if level=='LER':return [l.replace('\t',' <t> ') for l in text.split('\n')]
    tokens=text.replace('\n',' <b> ').replace('\t',' <t> ').split(' ')
    if level=='SER':return tokens
    return [c for t in tokens for c in ([t] if t in ['<b>','<t>'] else list(t))]

def metrics(reference,prediction):
    result={}
    for level in ['CER','SER','LER']:
        r,p=units(reference,level),units(prediction,level)
        result[level]=100*edit_distance(r,p)/len(r) if r else None
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('prediction');a=p.parse_args()
    print(json.dumps(metrics(Path(a.reference).read_text(),Path(a.prediction).read_text()),indent=2))
