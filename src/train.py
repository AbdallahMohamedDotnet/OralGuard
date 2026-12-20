"""Train the two networks and fair baselines, then evaluate frozen models."""
import os
os.environ.update(TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TF_ENABLE_ONEDNN_OPTS='0')
import argparse, joblib
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from .preprocess import features,load,split,openings

def network(width):
    model=keras.Sequential([keras.Input((width,)),keras.layers.Dense(128,activation='relu'),
                            keras.layers.Dropout(.3),keras.layers.Dense(64,activation='relu'),
                            keras.layers.Dense(1,activation='sigmoid')])
    model.compile(keras.optimizers.Adam(.001),'binary_crossentropy',metrics=['accuracy'])
    return model

def batches(x,y,shuffle,seed):
    def stream():
        ix=np.arange(len(y))
        if shuffle:
            np.random.default_rng(seed+stream.epoch).shuffle(ix)
            stream.epoch+=1
        for i in range(0,len(ix),32):
            ids=ix[i:i+32]
            yield x[ids].toarray(),y[ids,None]
    stream.epoch=0
    ds=tf.data.Dataset.from_generator(stream,output_signature=(
        tf.TensorSpec((None,x.shape[1]),tf.float32),tf.TensorSpec((None,1),tf.float32)))
    opts=tf.data.Options()
    opts.threading.private_threadpool_size=1
    return ds.with_options(opts).apply(tf.data.experimental.assert_cardinality((len(y)+31)//32))

def main(args):
    tf.config.experimental.enable_op_determinism()
    root=Path('oral_run' if args.oral else '.')
    m,r=root/'models',root/'results'
    for folder in (m,r):
        folder.mkdir(parents=True,exist_ok=True)
    df=load(args.oral or 'dataset/hc3_dataset.csv',bool(args.oral))
    df['split']=split(df,args.seed,bool(args.oral),args.generator)
    df[['split','label']].to_csv(r/'split.csv',index_label='row')
    train,val,test=[df[df.split==s] for s in ('train','validation','test')]
    if len(train)<5:
        raise ValueError("KNN requires at least five retained training answers")
    print(pd.crosstab(df.split,df.label))
    pred=test[['label']+[k for k in ['domain','condition','language'] if k in test]].copy()
    for enhanced in (False,True):
        keras.utils.set_random_seed(args.seed)
        first_words=train.transcript.map(lambda t: openings(t)[0])
        prefix_min=2 if first_words.duplicated().any() else 1
        vec=features(args.features,enhanced,prefix_min)
        x=vec.fit_transform(train.transcript).astype('float32')
        v,t=[vec.transform(d.transcript).astype('float32') for d in (val,test)]
        print('enhanced',enhanced,x.shape)
        net=network(x.shape[1])
        history=net.fit(batches(x,train.label.to_numpy(),True,args.seed),
                        validation_data=batches(v,val.label.to_numpy(),False,args.seed),
                        epochs=50,shuffle=False,verbose=2,callbacks=[keras.callbacks.EarlyStopping(
                            monitor='val_loss',patience=5,restore_best_weights=True)])
        name='ANN' if enhanced else 'Words ANN'
        pred[name]=net.predict(batches(t,test.label.to_numpy(),False,args.seed),verbose=0).ravel()
        print(name,((pred[name]>=.5)==pred.label).mean())
        if enhanced:
            net.save(m/'oralguard.keras')
            np.savez_compressed(m/'weights.npz',*net.get_weights())
            joblib.dump(vec,m/'tfidf_vectorizer.pkl',compress=3)
            pd.DataFrame(history.history).to_csv(r/'history.csv',index=False)
            for label,filename,model in [('Logistic','logistic',LogisticRegression(max_iter=500)),
                    ('KNN','knn',KNeighborsClassifier(n_neighbors=5,metric='cosine',algorithm='brute'))]:
                model.fit(x,train.label)
                pred[label]=model.predict_proba(t)[:,1]
                joblib.dump(model,m/(filename+'_model.pkl'),compress=3)
                print(label,((pred[label]>=.5)==pred.label).mean())
        else:
            del x,v,t,net,vec
    pred.to_csv(r/'scores.csv',index_label='row')
    from .evaluate import report
    report(r)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--oral')
    ap.add_argument('--generator')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--features',type=int,default=5000)
    main(ap.parse_args())
