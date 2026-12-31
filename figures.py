"""Draw the held-out results and one reproducibly selected example."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.datasets import load_digits
from analyze import read


def plot(out):
    data=read(out/'summary.csv')
    comparison=read(out/'matched_coverage.csv')
    votes=read(out/'votes.csv')
    names=['logistic','rbf_svm','knn','trees','mlp']
    clean={r['image_id']:r for r in votes if r['damage']=='clean'}
    ex=next(r for r in votes if r['damage']=='columns'
        and all(clean[r['image_id']][key]==r['truth'] for key in names)
        and len({r[key] for key in names})==1 and r['logistic']!=r['truth'])
    original=load_digits().images[int(ex['image_id'])]
    masked=original.copy()
    start=int(ex['strip_start'])
    masked[:,start:start+2]=0
    def rate(name, threshold):
        return float(next(r['error_among_accepted_pct'] for r in data
           if r['damage']=='columns' and int(r['threshold'])==threshold and r['assignment']==name))
    navy='#142d43'; coral='#bd482e'; blue='#126d77'; muted='#455a6c'
    fig=plt.figure(figsize=(12,6.65),facecolor='white')
    def label(x,y,s,size=11,c=navy,b=False,**kwargs):
        fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if b else 'normal',**kwargs)
    label(.055,.93,'AI SAFETY    /    CLASSIFIER AGREEMENT                                           HELD-OUT DIGITS     •     N = 540',10,blue,True)
    label(.052,.847,'Five classifiers can agree on the wrong digit',24,navy,True)
    label(.055,.786,'Each classifier loses two image columns. Only the way we assign the missing columns changes.',12,muted)
    label(.055,.68,'Error among accepted decisions',14,navy,True)
    label(.055,.623,'●  Same columns missing',11,coral,True)
    label(.30,.623,'●  Independently drawn columns',11,blue,True)
    ax=fig.add_axes([.13,.235,.424,.33])
    for name,c,shift in [('shared',coral,.156),('independent',blue,-.156)]:
        vals=[rate(name,t) for t in [3,4,5]]
        loc=np.array([2,1,0])+shift
        ax.barh(loc,vals,color=c,height=.255)
        for x,y in zip(vals,loc):
            ax.text(x+.52,y,f'{x:.2f}%',color=c,va='center',fontsize=10.5,fontweight='bold')
    ax.set(xlim=(0,39),ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=['≥ 3 of 5','≥ 4 of 5','5 of 5'],xticks=[0,10,20,30],xticklabels=['0%','10%','20%','30%'])
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dee6ec',lw=.9)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,labelsize=11,pad=8,colors=muted)
    fig.add_artist(Rectangle((.58,.20),.001,.51,transform=fig.transFigure,color='#d8e1e8'))
    label(.615,.68,f"Example  /  image {ex['image_id']}",14,navy,True)
    label(.615,.623,'All five predictions change together.',11,muted)
    for i,(im,desc,digit) in enumerate([(original,'Original',ex['truth']),(masked,'Shared mask',ex['logistic'])]):
        left=.615+i*.176
        ax=fig.add_axes([left,.324,.139,.251])
        ax.imshow(im,cmap='gray_r',interpolation='nearest',vmin=0,vmax=16);ax.axis('off')
        if i: ax.add_patch(Rectangle((start-.5,-.5),2,8,linewidth=1.9,edgecolor=coral,facecolor='none',clip_on=False))
        label(left+.069,.275,desc,11,muted,ha='center')
        label(left+.069,.222,f'5 votes for {digit}',12,coral if i else blue,True,ha='center')
    get=lambda mode:float(next(r['error_among_accepted_pct'] for r in comparison if r['seed']=='2632'
                   and r['damage']=='columns' and r['target_coverage_pct']=='40' and r['assignment']==mode))
    label(.055,.117,f"At equal 40% coverage, error is {get('shared'):.2f}% with shared damage and {get('independent'):.2f}% with independent damage.",12,navy,True)
    label(.055,.060,'UCI Optical Recognition of Handwritten Digits  /  Alpaydin & Kaynak (1998), CC BY 4.0.  Synthetic masks, seed 2632.',9.5,muted)
    fig.savefig(out/'agreement.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    plot(parser.parse_args().out)
