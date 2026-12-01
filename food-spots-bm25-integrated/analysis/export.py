import pandas as pd, json, re, numpy as np
df=pd.read_pickle('analysis/df.pkl')
meta=json.load(open('data/spot_meta.json'))
SRC={'What are your genuinely favorite food or dessert spots in Berkeley? no influencer hype, just GOOD food.':'Reddit: "genuinely favorite" thread',
 "I've tried well over a 100 restaurants around Berkeley and this is my list (so far)":'Reddit: "100 restaurants" list',
 'favorite food spots in Berkeley?':'Reddit: "favorite spots" thread','Local recommendations : r/berkeleyca':'Reddit: r/berkeleyca recs',
 'Best Breakfast Spot? : r/berkeley':'Reddit: r/berkeley breakfast','Best Places To Eat In Berkeley | Top Restaurants & Food Guide - Travelling Foodie':'Blog: Travelling Foodie',
 'Beli':'Beli app','Direct':'Direct (word of mouth)'}
CL={0:'Plain praise ("pretty good")',1:'Beer / fun / "great"',2:'Cafe, Indian, service',3:'Blog-style dish prose',4:'Dining halls, flex $, takeout',5:'General / mixed (large blob)',6:'Pastries & bakery',7:'List-style, Japanese',-1:None}
def city(a):
    m=re.findall(r',\s*([A-Za-z .]+),\s*CA',str(a)); return m[-1].strip() if m else 'Unknown'
out=[]
for name,g in df.groupby('spot',sort=False):
    f=g.iloc[0]; m=meta.get(name,{})
    revs=[]
    for _,r in g.iterrows():
        revs.append(dict(src=SRC.get(r.source,r.source),who=r.reviewer,date=str(r.time)[:10],text=str(r.comment),
          initial=None if pd.isna(r.initial) else str(r.initial),focused=None if pd.isna(r.focused) else str(r.focused),
          axial=r.axial_list,auto=r.auto_axial,cluster=CL[int(r.cluster)],kind=r.kind))
    out.append(dict(id=len(out),name=name,type=f.type,cuisine=None if pd.isna(f.cuisine) else f.cuisine,address=f.address,city=city(f.address),
      lat=m.get('lat'),lng=m.get('lng'),reviews=revs))
open('docs/data/spots.js','w').write('window.SPOTS='+json.dumps(out,ensure_ascii=False,separators=(',',':'))+';')
json.dump(out,open('data/spots.json','w'),ensure_ascii=False,indent=1)
print(len(out),sum(1 for o in out if o['lat'] is None),'without coords'); print(pd.Series([o['city'] for o in out]).value_counts().head(8))
