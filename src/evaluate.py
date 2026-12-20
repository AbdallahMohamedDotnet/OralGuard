import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import (confusion_matrix,precision_score,recall_score,
                             f1_score,roc_auc_score,roc_curve)
clay,gold,ink,muted,paper='#bd4d2b','#e3a43e','#211711','#6f6257','#fffdf8'
font_manager.fontManager.addfont('fonts/dmsans.ttf')
plt.rcParams.update({'font.family':'DM Sans','font.size':13,'text.color':ink,
    'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#ded3c5',
    'axes.spines.top':False,'axes.spines.right':False,'axes.facecolor':paper,'figure.facecolor':paper})

def report(r):
    p=pd.read_csv(r/'scores.csv')
    y=p.label
    names=['Words ANN','Logistic','KNN','ANN']
    rows=[]
    def save(name,title):
        plt.title(title,loc='left',pad=16,fontsize=17)
        plt.tight_layout()
        plt.savefig(r/(name+'.png'),dpi=180)
        plt.close()
    plt.figure(figsize=(8,5))
    for name,c in zip(names,[muted,gold,ink,clay]):
        z=p[name]>=.5
        tn,fp,fn,tp=confusion_matrix(y,z).ravel()
        auc=roc_auc_score(y,p[name])
        rows.append([name,(z==y).mean(),precision_score(y,z,zero_division=0),
                     recall_score(y,z),f1_score(y,z),fp/(tn+fp),auc,tn,fp,fn,tp])
        plt.plot(*roc_curve(y,p[name])[:2],label=f'{name}  {auc:.3f}',color=c,lw=2)
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.legend(frameon=False)
    save('roc_curve','ROC curves and area under each curve')
    metrics=pd.DataFrame(rows,columns='model accuracy precision recall f1 fpr auc tn fp fn tp'.split())
    metrics.to_csv(r/'metrics.csv',index=False)
    print(metrics.to_string(index=False))
    for field in ('condition','language','domain','label'):
        if field in p:
            p.assign(accuracy=(z==y),positive=z).groupby(field).agg(
                samples=('label','size'),accuracy=('accuracy','mean'),positive_rate=('positive','mean')
            ).to_csv(r/(field+'.csv'))
    hist=pd.read_csv(r/'history.csv')
    for key,title in [('loss','Binary cross-entropy'),('accuracy','Accuracy')]:
        plt.figure(figsize=(8,5))
        for col,label,c in [(key,'Training',clay),('val_'+key,'Validation',ink)]:
            plt.plot(hist.index+1,hist[col],'-o',color=c,label=label)
        plt.axvline(hist.val_loss.idxmin()+1,color=gold,ls='--',label='Saved epoch')
        plt.xlabel('Epoch')
        plt.legend(frameon=False)
        save('training_'+key,title)
    fig,ax=plt.subplots(figsize=(6,5))
    cm=confusion_matrix(y,z)
    ax.imshow(cm,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('warm',['#ece2d0',clay]))
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha='center',va='center',color=paper if v>cm.max()/2 else ink,fontsize=26)
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted class',ylabel='Actual class')
    save('confusion_matrix','ANN test predictions')
    for df,name,title in [
        (metrics.set_index('model')[['accuracy','f1']],'model_comparison','Test accuracy and F1'),
        (pd.crosstab(*[pd.read_csv(r/'split.csv')[k] for k in ['split','label']]),'class_distribution','Responses by split and class')]:
        ax=df.plot.barh(color=[clay,gold],figsize=(8,5),width=.74)
        for bar in ax.containers:
            ax.bar_label(bar,fmt='%.3f' if name=='model_comparison' else '%d',padding=5)
        ax.set_xlim(0,df.values.max()*1.19)
        ax.set_ylabel('')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2,frameon=False)
        save(name,title)

if __name__=='__main__':
    report(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
