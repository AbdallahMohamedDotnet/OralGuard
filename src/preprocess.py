import re, unicodedata
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import FeatureUnion, make_pipeline

def clean(value: str) -> str:
    if not isinstance(value,str) or '\ufffd' in value or '\x00' in value:
        return ''
    text=' '.join(unicodedata.normalize('NFC',value).split())
    return text if re.search(r'\w',text) else ''

def load(path, oral=False):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    required=['question','transcript','label']
    if oral:
        required+=['sample_id','speaker_id','question_id','language','ai_source']
    if set(required)-set(df):
        raise ValueError(f'Expected columns {required}')
    for col in required:
        df[col]=df[col].map(clean)
    df=df[(df.transcript!='') & (df.question!='')].copy()
    if df.empty or not set(df.label)<= {'0','1'}:
        raise ValueError('Need labeled examples with binary labels')
    if oral and ((df[['sample_id','speaker_id','question_id','language']]=='').any().any()
                 or df.sample_id.duplicated().any()):
        raise ValueError('Missing oral metadata or repeated sample ID')
    df['label']=df.label.astype(int)
    df['key']=df.transcript.str.casefold()
    if df.groupby('key').label.nunique().max()>1:
        raise ValueError('Conflicting labels on identical answers')
    return df.drop_duplicates('key').reset_index(drop=True)

def split(df, seed=42, oral=False, generator=None):
    """Hold out questions. For oral data keep only matching speaker/question folds."""
    def folds(groups):
        idx=np.arange(len(groups))
        def draw(ix,frac):
            a,b=next(GroupShuffleSplit(1,test_size=frac,random_state=seed).split(ix,groups=groups.iloc[ix]))
            return ix[a],ix[b]
        rest,test=draw(idx,.15)
        train,val=draw(rest,.15/.85)
        out=np.full(len(groups),'train',dtype=object)
        out[val]='validation'
        out[test]='test'
        return out
    q=df.question.str.casefold()
    f=folds(q)
    if oral:
        if df.groupby('question_id').question.nunique().max()>1:
            raise ValueError('Inconsistent question IDs')
        f[folds(df.speaker_id.str.casefold())!=f]='excluded'
    if generator:
        if not oral:
            raise ValueError('Generator holdout requires oral data')
        target=df.ai_source.str.casefold().eq(generator.casefold()) & df.label.eq(1)
        f[(target & (f!='test')) | (~target & df.label.eq(1) & (f=='test'))]='excluded'
    for part in ('train','validation','test'):
        if df.loc[f==part,'label'].nunique()!=2:
            raise ValueError(f'Need more groups with both classes in {part}')
    return f

def openings(text: str):
    words=re.findall(r"\b[\w’']+\b",text.lower())
    return [' '.join(words[:i]) for i in range(1,min(5,len(words))+1)]

def style(texts):
    rows=[]
    for text in texts:
        words=text.lower().split()
        n=max(1,len(words))
        sentences=[s.split() for s in re.split(r'[.!?]+\s+',text) if s.strip()]
        starts=[s[0].lower() for s in sentences]
        rows.append([np.log1p(n),len(text)/n,len(set(words))/n,
                     1-len(set(starts))/max(1,len(starts)),
                     np.std([len(s) for s in sentences] or [0]),n/max(1,len(starts)),
                     *[text.count(c)/n for c in ",:?!'()$%"],
                     sum(w in {'i','my','me','we'} for w in words)/n,
                     len(re.findall(r'\b(?:however|overall|additionally|in conclusion|for example|it is important)\b',text.lower()))/n])
    return np.asarray(rows)

def features(limit=5000, enhanced=True, prefix_min=2):
    blocks=[('words',TfidfVectorizer(max_features=limit,sublinear_tf=True))]
    if enhanced:
        blocks.extend([
            ('characters',TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=4000,sublinear_tf=True)),
            ('opening',TfidfVectorizer(analyzer=openings,min_df=prefix_min,max_features=750)),
            ('style',make_pipeline(FunctionTransformer(style),StandardScaler()))])
    return FeatureUnion(blocks,transformer_weights={'style':.12} if enhanced else None)
