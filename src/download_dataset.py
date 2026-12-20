"""Build a balanced English extract from the original HC3 files."""
import hashlib, json, sys
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
from .preprocess import clean

HASHES = {'finance':'72e3a439714c4693e115f8ad0b917988688abc07acba8de812198cb13cd5d72e',
          'open_qa':'4d968e1e1473cbdf5978024872768f0c6f27dacf681f35166dc191733dccd664'}

def build(local=None):
    rows, seen, questions = [], set(), set()
    for domain, digest in HASHES.items():
        name = domain+'.jsonl'
        raw = (Path(local)/name).read_bytes() if local else urlopen(
            'https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/'+name, timeout=120).read()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError(f'Upstream {name} changed. Review source before updating checksum.')
        for i,line in enumerate(raw.splitlines(),1):
            obj=json.loads(line)
            q=clean(obj['question'])
            pair=[next((clean(t) for t in obj[k] if clean(t)), '') for k in ('human_answers','chatgpt_answers')]
            keys={t.casefold() for t in pair}
            if not q or q.casefold() in questions or '' in keys or len(keys)<2 or keys & seen:
                continue
            seen.update(keys)
            questions.add(q.casefold())
            for label,t in enumerate(pair):
                rows.append((domain,i,q,t,label))
    df=pd.DataFrame(rows,columns=['domain','source_line','question','transcript','label'])
    print(df.groupby(['domain','label']).size())
    df.to_csv('dataset/hc3_dataset.csv',index=False)

if __name__=='__main__':
    build(*sys.argv[1:])
