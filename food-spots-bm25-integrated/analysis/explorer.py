import json, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
exec(open('analysis/prep.py').read().split("print('rows'")[0])
df['kind']=np.where(df.axial.notna(),'axial-coded',np.where(df.name_only.notna(),'name-only','uncoded-substantive'))
S=df[df.kind!='name-only'].drop_duplicates('comment').copy()
def clean(r):
 t=str(r.comment).lower()
 for w in re.split(r'\W+',str(r.spot).lower()):
  if len(w)>3:t=re.sub(r'\b'+re.escape(w)+r'\b',' ',t)
 return t
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,stop_words='english',max_df=.5); X=v.fit_transform(S.apply(clean,axis=1)); terms=np.array(v.get_feature_names_out()); Z=make_pipeline(TruncatedSVD(30,random_state=0),Normalizer()).fit_transform(X)
out={}
for a in ['K-means','Ward']:
 out[a]={}
 for k in range(2,16):
  p=(KMeans(k,n_init=50 if k==8 else 20,random_state=0) if a=='K-means' else AgglomerativeClustering(k,linkage='ward')).fit_predict(Z)
  out[a][k]={'silhouette':float(silhouette_score(Z,p)), 'groups':[{'terms':terms[np.argsort(-np.asarray(X[p==i].mean(0)).ravel())[:8]].tolist(),'comments':S.comment.astype(str).to_numpy()[p==i].tolist()} for i in range(k)]}
open('docs/data/partitions.js','w').write('window.PARTITIONS='+json.dumps(out,ensure_ascii=False)+';')
R=json.load(open('analysis/results.json'));open('docs/data/model-terms.js','w').write('window.MODEL_TERMS='+json.dumps({'labels':R['axial_top_terms'],'clusters':R['km_clusters']})+';')
print('unique comments',len(S))
