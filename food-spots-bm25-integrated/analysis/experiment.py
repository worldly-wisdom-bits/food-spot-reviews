import pandas as pd, numpy as np, json, re, warnings
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score, normalized_mutual_info_score as nmi, adjusted_rand_score as ari, silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
exec(open('analysis/prep.py').read().split("print('rows'")[0])   # reuse loading
df['axial_list']=df.axial.fillna('').map(lambda x:[t.strip() for t in x.split(',') if t.strip()])
df['has_axial']=df.axial_list.map(len)>0
df['kind']=np.where(df.has_axial,'axial-coded',np.where(df.name_only.notna(),'name-only','uncoded-substantive'))
df['rid']=range(len(df))
def clean(r):
    t=str(r.comment).lower()
    for w in re.split(r'\W+',str(r.spot).lower()):
        if len(w)>3: t=re.sub(r'\b'+re.escape(w)+r'\b',' ',t)
    return t
df['text']=df.apply(clean,axis=1)
df['group']=df.comment.astype(str)
R={}
# ---------- A. supervised: axial codes ----------
L=df[df.has_axial].copy()
mlb=MultiLabelBinarizer(); Y=mlb.fit_transform(L.axial_list); labels=list(mlb.classes_)
folds=GroupKFold(n_splits=5)
def cv(make, X_text, Y):
    P=np.zeros_like(Y)
    for tr,te in folds.split(X_text,groups=L.group):
        m=make(); m.fit(X_text.iloc[tr],Y[tr]); P[te]=m.predict(X_text.iloc[te])
    return P
mk=lambda: make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,stop_words='english'),
        OneVsRestClassifier(LogisticRegression(C=10,class_weight='balanced',max_iter=2000)))
P=cv(mk,L.text,Y)
base=np.zeros_like(Y); base[:,labels.index('menu highlight')]=1
rows=[]
for i,l in enumerate(labels):
    rows.append(dict(label=l,n=int(Y[:,i].sum()),precision=precision_score(Y[:,i],P[:,i],zero_division=0),
      recall=recall_score(Y[:,i],P[:,i],zero_division=0),f1=f1_score(Y[:,i],P[:,i],zero_division=0),
      base_f1=f1_score(Y[:,i],base[:,i],zero_division=0)))
R['axial_cv']=rows
R['axial_macro_f1']=f1_score(Y,P,average='macro',zero_division=0); R['axial_micro_f1']=f1_score(Y,P,average='micro',zero_division=0)
R['axial_base_macro_f1']=f1_score(Y,base,average='macro',zero_division=0)
R['axial_n']=len(L); R['axial_unique_comments']=int(L.group.nunique())
# top features per label (fit on all)
m=mk(); m.fit(L.text,Y)
vec=m.steps[0][1]; fn=np.array(vec.get_feature_names_out()); clf=m.steps[1][1]
R['axial_top_terms']={l:list(fn[np.argsort(-clf.estimators_[i].coef_[0])[:8]]) for i,l in enumerate(labels)}
# predict on every row (CV preds for labeled; model preds for others)
pred={}
for k,(i,l) in enumerate(zip(L.rid,L.axial_list)): pred[i]=[labels[j] for j in range(len(labels)) if P[k,j]]
rest=df[~df.has_axial & (df.kind=='uncoded-substantive')]
pr=m.predict(rest.text); prob=m.predict_proba(rest.text)
for k,i in enumerate(rest.rid): pred[i]=[labels[j] for j in range(len(labels)) if pr[k,j]]
R['uncoded_pred_none']=int(sum(1 for i in rest.rid if not pred[i])); R['uncoded_n']=len(rest)
df['auto_axial']=df.rid.map(lambda i: pred.get(i,[]))
# ---------- A2. supervised: does comment text predict Spot Type / cuisine? ----------
def single(ycol,min_n=8):
    d=df[(df.kind!='name-only')&df[ycol].notna()]
    vc=d[ycol].value_counts(); d=d[d[ycol].isin(vc[vc>=min_n].index)]
    from sklearn.model_selection import cross_val_predict
    pipe=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english'),LogisticRegression(C=10,class_weight='balanced',max_iter=2000))
    p=np.empty(len(d),dtype=object)
    for tr,te in GroupKFold(5).split(d.text,groups=d.group):
        pipe.fit(d.text.iloc[tr],d[ycol].iloc[tr]); p[te]=pipe.predict(d.text.iloc[te])
    maj=d[ycol].value_counts(normalize=True).iloc[0]
    return dict(n=len(d),classes=int(d[ycol].nunique()),acc=float((p==d[ycol].values).mean()),majority=float(maj),macro_f1=float(f1_score(d[ycol],p,average='macro')))
R['type_clf']=single('type'); R['cuisine_clf']=single('cuisine')
# ---------- B. clustering ----------
S=df[df.kind!='name-only'].drop_duplicates('group').copy()   # unique substantive comments
S['text2']=S.text
R['cluster_n']=len(S)
tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,stop_words='english',max_df=.5)
X=tf.fit_transform(S.text2); terms=np.array(tf.get_feature_names_out())
Z=make_pipeline(TruncatedSVD(30,random_state=0),Normalizer()).fit_transform(X)
sil={k:silhouette_score(Z,KMeans(k,n_init=20,random_state=0).fit_predict(Z)) for k in range(2,16)}
R['kmeans_sil']=sil
K=8
km=KMeans(K,n_init=50,random_state=0).fit(Z); S['km']=km.labels_
ag=AgglomerativeClustering(K,linkage='ward').fit(Z); S['hc']=ag.labels_
def top_terms(col,n=8):
    out={}
    for c in sorted(S[col].unique()):
        idx=np.where(S[col]==c)[0]; cen=np.asarray(X[idx].mean(0)).ravel()
        out[int(c)]=dict(size=int(len(idx)),terms=list(terms[np.argsort(-cen)[:n]]),
            examples=list(S.iloc[idx].comment.str.slice(0,140).head(3)))
    return out
R['km_clusters']=top_terms('km'); R['hc_clusters']=top_terms('hc')
# NMF topics
nm=NMF(8,random_state=0,init='nndsvda',max_iter=800).fit(X); W=nm.transform(X); S['nmf']=W.argmax(1)
R['nmf_topics']={int(i):list(terms[np.argsort(-c)[:8]]) for i,c in enumerate(nm.components_)}
# compare to facets
S['axial1']=S.axial_list.map(lambda l:l[0] if l else 'none'); S['axial_any']=S.axial_list.map(lambda l:'|'.join(sorted(l)) if l else 'none')
S['src']=S.source
cmp={}
for fac in ['axial1','type','cuisine','src']:
    d=S[S[fac].notna()]
    cmp[fac]={a:dict(nmi=nmi(d[fac],d[a]),ari=ari(d[fac],d[a])) for a in ['km','hc','nmf']}
R['facet_agreement']=cmp
# purity per cluster wrt axial (labeled rows only) + share name unlabeled
tab=pd.crosstab(S.km,S.kind); R['km_kind']=tab.to_dict()
ct=pd.crosstab(S.km,S.axial1); R['km_axial']=ct.to_dict()
# spot-level clustering vs cuisine/type
G=df[df.kind!='name-only'].groupby('spot').agg(text=('text',' '.join),type=('type','first'),cuisine=('cuisine','first')).reset_index()
tf2=TfidfVectorizer(sublinear_tf=True,stop_words='english',min_df=2,max_df=.5); X2=tf2.fit_transform(G.text)
Z2=make_pipeline(TruncatedSVD(20,random_state=0),Normalizer()).fit_transform(X2)
res={}
for k in (6,10,15):
    lab=KMeans(k,n_init=30,random_state=0).fit_predict(Z2)
    res[k]=dict(nmi_type=nmi(G.type,lab),nmi_cuisine=nmi(G.cuisine.fillna('?'),lab))
R['spot_level']=dict(n=len(G),res=res)
# assign clusters back to all rows (unique comment -> cluster); name-only get -1
cm=dict(zip(S.group,S.km)); hm=dict(zip(S.group,S.hc))
df['cluster']=df.group.map(cm).fillna(-1).astype(int); df['hcluster']=df.group.map(hm).fillna(-1).astype(int)
df.to_pickle('analysis/df.pkl'); S.to_pickle('analysis/S.pkl')
json.dump(R,open('analysis/results.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in ['axial_n','axial_unique_comments','axial_macro_f1','axial_micro_f1','axial_base_macro_f1','uncoded_n','uncoded_pred_none','type_clf','cuisine_clf','cluster_n','kmeans_sil','facet_agreement','spot_level']},indent=1,default=float))
for r in R['axial_cv']: print(r)
print(R['axial_top_terms'])
for c,v in R['km_clusters'].items(): print('KM',c,v['size'],v['terms'],v['examples'][:2])
print(R['nmf_topics'])
print(tab); print(ct)
