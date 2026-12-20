"""CPU inference from Keras Dense weights without loading TensorFlow."""
from functools import lru_cache
import joblib
import numpy as np
from scipy.special import expit
from .preprocess import clean,openings

@lru_cache
def artifacts():
    with np.load('models/weights.npz') as f:
        return joblib.load('models/tfidf_vectorizer.pkl'),[f[k] for k in f.files]

def predict(text: str) -> dict:
    t=clean(text)
    if not t or len(t)>12000:
        raise ValueError('Enter a nonempty answer of up to 12,000 characters.')
    vec,(a,b,c,d,e,f)=artifacts()
    blocks=dict(vec.transformer_list)
    if not blocks['words'].transform([t]).nnz:
        raise ValueError('No recognized words. Use a longer English answer.')
    x=vec.transform([t]).astype('float32')
    h=np.maximum(x@a+b,0)
    score=float(expit(np.maximum(h@c+d,0)@e+f)[0,0])
    starts=[s for s in openings(t) if s in blocks['opening'].vocabulary_]
    return dict(score=score,label='ChatGPT-like' if score>=.5 else 'Human-like',
                opening=starts[-1] if starts else '',short=len(t.split())<30)

if __name__=='__main__':
    import sys
    print(predict(' '.join(sys.argv[1:])))
