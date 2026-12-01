import pandas as pd, json, re, sys
df=pd.read_excel('data/Bay_Area_Food_Spots-coded.xlsx').iloc[:,:12]
df.columns=['source','reviewer','time','spot','type','address','comment','notes','initial','focused','axial','name_only']
meta=json.load(open('data/spot_meta.json'))
df['cuisine']=df.spot.map(lambda t: meta.get(t,{}).get('cuisine'))
df['lat']=df.spot.map(lambda t: meta.get(t,{}).get('lat'))
print('rows',len(df),'matched to map',df.lat.notna().sum(), 'unmatched spots',df[df.lat.isna()].spot.unique()[:20])
df['axial_list']=df.axial.fillna('').map(lambda x:[t.strip() for t in x.split(',') if t.strip()])
df['has_axial']=df.axial_list.map(len)>0
print(df.has_axial.sum(), 'with axial;', df.name_only.notna().sum(),'name-only')
print(pd.crosstab(df.has_axial, df.name_only.notna()))
# focused but no axial
x=df[(~df.has_axial)&df.name_only.isna()]
print(len(x)); print(x[['comment','initial','focused']].head(25).to_string())
print(df.cuisine.value_counts().head(30))
print(pd.crosstab(df.type,df.cuisine.isna()))
