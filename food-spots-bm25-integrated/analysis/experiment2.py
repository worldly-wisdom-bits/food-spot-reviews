import pandas as pd, numpy as np, json, re, warnings
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, normalized_mutual_info_score as nmi
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
df=pd.read_pickle('analysis/df.pkl'); S=pd.read_pickle('analysis/S.pkl'); R=json.load(open('analysis/results.json'))
rng=np.random.default_rng(0)
L=df[df.has_axial].copy(); mlb=MultiLabelBinarizer(); Y=mlb.fit_transform(L.axial_list); labels=list(mlb.classes_)
mk=lambda: make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english'),OneVsRestClassifier(LogisticRegression(C=10,class_weight='balanced',max_iter=2000)))
groups=L.group.values; ug=np.unique(groups)
macro=[];per=[]
for rep in range(10):
    perm=rng.permutation(ug); fid={g:i%5 for i,g in enumerate(perm)}; f=np.array([fid[g] for g in groups])
    P=np.zeros_like(Y)
    for k in range(5):
        tr,te=np.where(f!=k)[0],np.where(f==k)[0]
        m=mk().fit(L.text.iloc[tr],Y[tr]); P[te]=m.predict(L.text.iloc[te])
    macro.append(f1_score(Y,P,average='macro',zero_division=0)); per.append(f1_score(Y,P,average=None,zero_division=0))
per=np.array(per)
allpos=f1_score(Y,np.ones_like(Y),average=None)
R['axial_rep']=dict(macro_mean=float(np.mean(macro)),macro_sd=float(np.std(macro)),
  per={l:[float(per[:,i].mean()),float(per[:,i].std())] for i,l in enumerate(labels)},
  allpos={l:float(allpos[i]) for i,l in enumerate(labels)},allpos_macro=float(allpos.mean()))
# permutation baseline for NMI at review level and spot level
def permnmi(a,b,n=300):
    a=np.array(a);v=[nmi(rng.permutation(a),b) for _ in range(n)];return float(np.mean(v)),float(np.percentile(v,95))
d=S[S.cuisine.notna()];R['perm_review_cuisine_km']=permnmi(d.cuisine,d.km)
d=S[S.source.notna()];R['perm_review_source_km']=permnmi(d.source,d.km)
d=S[S.type.notna()];R['perm_review_type_km']=permnmi(d.type,d.km)
G=df[df.kind!='name-only'].groupby('spot').agg(text=('text',' '.join),type=('type','first'),cuisine=('cuisine','first')).reset_index()
X2=TfidfVectorizer(sublinear_tf=True,stop_words='english',min_df=2,max_df=.5).fit_transform(G.text)
Z2=make_pipeline(TruncatedSVD(20,random_state=0),Normalizer()).fit_transform(X2)
lab=KMeans(10,n_init=30,random_state=0).fit_predict(Z2)
R['perm_spot_cuisine_k10']=permnmi(G.cuisine.fillna('?'),lab); R['spot_cuisine_k10']=nmi(G.cuisine.fillna('?'),lab)
# facet orthogonality: type vs cuisine
sp=df.drop_duplicates('spot')
R['n_spots']=len(sp); R['type_counts']=sp.type.value_counts().to_dict(); R['cuisine_n']=int(sp.cuisine.nunique())
R['cuisine_singletons']=int((sp.cuisine.value_counts()==1).sum())
same={'Bakery':'Bakery','Cafe':'Cafe','Brewery / Bar':'Brewery','Dessert Place':'Dessert','Boba Spot':'Boba','Dining Hall':'Dining Hall'}
R['type_cuisine_redundant']={t:int(((sp.type==t)&(sp.cuisine.isin([c,'Coffee','Bar'] if t in('Cafe','Brewery / Bar') else [c]))).sum()) for t,c in same.items()}
R['type_cuisine_table']=pd.crosstab(sp.type,sp.cuisine).loc[['Restaurant']].T.sort_values('Restaurant',ascending=False).head(0).to_dict()
# themes the facets have no slot for: rule-based h(x), terms seeded from cluster inspection
themes={
 'negative / disappointed':r"\b(not (very |that |too )?good|meh|stale|disappoint\w*|overrated|worse|bland|dislike\w*|mediocre|lost its soul|corporate|doesn.?t (match|live)|don.?t match|hate\w*)\b",
 'comparison / alternative':r"\b(better than|over |prefer|instead|alternative|rather|compared|vs\.?|than)\b",
 'occasion / time of day':r"\b(breakfast|brunch|lunch|dinner|late.?night|weekend|special occasion\w*|date night|birthday|after class|every ?day)\b",
 'campus / student context':r"\b(campus|student\w*|undergrad\w*|flex|dining hall|dorm\w*|cal\b|class|grad school|sather)\b",
 'location / convenience':r"\b(near|next to|walk\w*|bus|parking|close|trek|located|block|on \w+ (st|ave)\w*|hearst|telegraph|shattuck|solano|college ave)\b",
 'dietary':r"\b(vegan|vegetarian|gluten|halal|kosher|plant.?based)\b",
 'recommending / list-making':r"\b(deserves|on this list|add|you (need|should|have to)|try|check out|must|branch out|shout ?out|of course|also)\b",
 'speed / service format':r"\b(fast|quick|takeout|take.?out|to.?go|window|counter|line|wait\w*|service)\b",
}
rows=[]
for k,rx in themes.items():
    hit=S.comment.str.lower().str.contains(rx,regex=True)
    sub=S[hit]
    cov=sub.axial_list.map(len).gt(0).mean() if len(sub) else 0
    # axial codes that are semantically close to this theme
    rows.append(dict(theme=k,n=int(hit.sum()),pct=float(hit.mean()),pct_with_axial_code=float(cov),pct_uncoded=float(1-cov),
        examples=list(sub.comment.str.slice(0,110).head(3))))
R['themes']=rows
# how many 'uncoded-substantive' (initial+focused but no axial) are explained by those themes
U=S[S.kind=='uncoded-substantive']; R['uncoded_unique']=len(U)
anyhit=np.zeros(len(U),bool)
for rx in themes.values(): anyhit|=U.comment.str.lower().str.contains(rx,regex=True).values
R['uncoded_explained_by_themes']=float(anyhit.mean())
# valence: axial 'quality' used for positives only?
R['quality_with_negative']=int(S[S.axial_list.map(lambda l:'quality' in l)].comment.str.lower().str.contains(themes['negative / disappointed'],regex=True).sum())
json.dump(R,open('analysis/results.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in R if k in('axial_rep','perm_review_cuisine_km','perm_review_source_km','perm_review_type_km','perm_spot_cuisine_k10','spot_cuisine_k10','n_spots','type_counts','cuisine_n','cuisine_singletons','type_cuisine_redundant','uncoded_unique','uncoded_explained_by_themes','quality_with_negative')},indent=1,default=float))
for r in R['themes']: print(r['theme'],r['n'],round(r['pct'],2),round(r['pct_uncoded'],2),r['examples'][:2])
print(pd.crosstab(sp.type,sp.cuisine).loc[['Cafe','Brewery / Bar','Bakery','Dessert Place','Boba Spot','Dining Hall']].T.pipe(lambda t:t[t.sum(1)>0]).to_string())
