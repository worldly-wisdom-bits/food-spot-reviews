import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import MultiLabelBinarizer, Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import TruncatedSVD
from scipy.cluster.hierarchy import linkage, dendrogram
df=pd.read_pickle('analysis/df.pkl'); S=pd.read_pickle('analysis/S.pkl'); R=json.load(open('analysis/results.json'))
rng=np.random.default_rng(1)
L=df[df.has_axial]; mlb=MultiLabelBinarizer(); Y=mlb.fit_transform(L.axial_list); labels=list(mlb.classes_)
mk=lambda: make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english'),OneVsRestClassifier(LogisticRegression(C=10,class_weight='balanced',max_iter=2000)))
ug=L.group.unique(); aps=[]
for rep in range(10):
    fid={g:i%5 for i,g in enumerate(rng.permutation(ug))}; f=L.group.map(fid).values; Sc=np.zeros(Y.shape)
    for k in range(5):
        tr,te=f!=k,f==k; m=mk().fit(L.text[tr],Y[tr]); Sc[te]=m.predict_proba(L.text[te])
    aps.append([average_precision_score(Y[:,i],Sc[:,i]) for i in range(len(labels))])
aps=np.array(aps).mean(0); prev=Y.mean(0)
R['axial_ap']={l:dict(ap=float(a),prevalence=float(p)) for l,a,p in zip(labels,aps,prev)}
# source x cluster
S['src_short']=S.source.map(lambda s:{'What are your genuinely favorite food or dessert spots in Berkeley? no influencer hype, just GOOD food.':'r/ "genuinely favorite"',
 "I've tried well over a 100 restaurants around Berkeley and this is my list (so far)":'r/ "100 restaurants" list','favorite food spots in Berkeley?':'r/ "favorite spots"',
 'Local recommendations : r/berkeleyca':'r/berkeleyca recs','Best Breakfast Spot? : r/berkeley':'r/berkeley breakfast',
 'Best Places To Eat In Berkeley | Top Restaurants & Food Guide - Travelling Foodie':'Travelling Foodie blog'}.get(s,s))
ct=pd.crosstab(S.km,S.src_short); R['km_source']=ct.to_dict()
print(ct.to_string())
print(pd.crosstab(S.km,S.type).to_string())
json.dump(R,open('analysis/results.json','w'),indent=1,default=float)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
# fig1
fig,ax=plt.subplots(figsize=(8,4.2)); x=np.arange(len(labels)); w=.27
f1=[R['axial_rep']['per'][l][0] for l in labels]; sd=[R['axial_rep']['per'][l][1] for l in labels]; ap=[a for a in aps]; ap0=list(prev)
ax.bar(x-w,[R['axial_rep']['allpos'][l] for l in labels],w,label='F1: "always yes" baseline',color='#c9ced6')
ax.bar(x,f1,w,yerr=sd,label='F1: TF-IDF + logistic regression',color='#1f6feb')
ax.bar(x+w,ap,w,label='Avg. precision (threshold-free)',color='#e07a1f')
for i,p in enumerate(prev): ax.plot([i+w-.13,i+w+.13],[p,p],color='k',lw=1.5)
ax.plot([],[],color='k',lw=1.5,label='prevalence (AP chance level)')
ax.set_xticks(x);ax.set_xticklabels(labels,rotation=20);ax.set_ylim(0,1);ax.legend(fontsize=8,frameon=False,loc='upper right')
ax.set_title('Can text predict my axial codes? (182 labeled, grouped 5-fold CV x10)',fontsize=11)
plt.tight_layout();plt.savefig('docs/img/fig_classifier.png',dpi=160);plt.close()
# fig2 dendrogram
tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,stop_words='english',max_df=.5); X=tf.fit_transform(S.text)
Z=make_pipeline(TruncatedSVD(30,random_state=0),Normalizer()).fit_transform(X)
lk=linkage(Z,'ward'); fig,ax=plt.subplots(figsize=(8,4))
dendrogram(lk,truncate_mode='lastp',p=12,ax=ax,color_threshold=0,above_threshold_color='#555',show_leaf_counts=True)
ax.set_title('Hierarchical (Ward) clustering of 216 substantive comments',fontsize=11);ax.set_ylabel('merge distance');ax.set_xlabel('leaf = # comments merged')
plt.tight_layout();plt.savefig('docs/img/fig_dendrogram.png',dpi=160);plt.close()
# fig3 heatmaps cluster x source
names={0:'0 "pretty good" praise',1:'1 beer / fun / "great"',2:'2 cafe, Indian, service',3:'3 blog-style prose (dishes)',4:'4 dining halls, flex $, takeout',5:'5 big mixed blob',6:'6 pastries / bakery',7:'7 list-style, Japanese'}
sz=S.km.value_counts()
fig,ax=plt.subplots(figsize=(8.5,4.2)); a=ct.div(ct.sum(1),axis=0)
im=ax.imshow(a.values,cmap='Blues',aspect='auto',vmin=0,vmax=1)
ax.set_xticks(range(a.shape[1]));ax.set_xticklabels(a.columns,rotation=25,ha='right',fontsize=8)
ax.set_yticks(range(a.shape[0]));ax.set_yticklabels([f'{names[i]} (n={sz[i]})' for i in a.index],fontsize=8)
for i in range(a.shape[0]):
    for j in range(a.shape[1]): ax.text(j,i,int(ct.values[i,j]),ha='center',va='center',fontsize=8,color='w' if a.values[i,j]>.55 else 'k')
ax.set_title('K-means clusters track the Reddit thread / source (row-normalised)',fontsize=11)
plt.tight_layout();plt.savefig('docs/img/fig_cluster_source.png',dpi=160);plt.close()
