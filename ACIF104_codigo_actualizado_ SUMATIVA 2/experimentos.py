import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.base import clone
import time,joblib
import train as t
O=Path(__file__).parent/'resultados';O.mkdir(exist_ok=True)
d=t.df; f=t.FEATURES; y=t.train.Proveedor; v=t.val.Proveedor; z=t.test.Proveedor; pre=clone(t.pre); X=pre.fit_transform(t.train[f]).toarray(); V=pre.transform(t.val[f]).toarray(); classes=np.sort(y.unique()); rows=[]
for name,m in [('Logística',LogisticRegression(max_iter=300)),('Bosque',RandomForestClassifier(n_estimators=100,random_state=42)),('Boosting',HistGradientBoostingClassifier(max_iter=50,random_state=42)),('MLP 32',MLPClassifier(hidden_layer_sizes=(32,),max_iter=90,random_state=42)),('MLP 64-32',MLPClassifier(hidden_layer_sizes=(64,32),max_iter=90,random_state=42)),('MLP 64-32-16',MLPClassifier(hidden_layer_sizes=(64,32,16),max_iter=90,random_state=42))]:
 s=time.perf_counter();m.fit(X,y);p=m.predict_proba(V);rows.append([name,accuracy_score(v,m.predict(V)),f1_score(v,m.predict(V),average='macro'),top_k_accuracy_score(v,p,k=3,labels=classes),log_loss(v,p,labels=classes),time.perf_counter()-s])
pd.DataFrame(rows,columns=['modelo','accuracy','f1','top3','logloss','segundos']).to_csv(O/'comparacion.csv',index=False)
profile=pd.DataFrame({'tipo':d.dtypes.astype(str),'nulos':d.isna().sum(),'porcentaje':d.isna().mean()*100,'unicos':d.nunique()});profile.to_csv(O/'diccionario.csv');d.describe(include='all').to_csv(O/'descriptivas.csv');pd.crosstab(d.Región,d.Proveedor).to_csv(O/'region_proveedor.csv')
p=t.model.predict_proba(t.test[f]);pred=t.model.predict(t.test[f]);pd.DataFrame(classification_report(z,pred,output_dict=True,zero_division=0)).T.to_csv(O/'por_proveedor.csv');(O/'top3.txt').write_text(str(top_k_accuracy_score(z,p,k=3,labels=classes)))
def save(n):plt.tight_layout();plt.savefig(O/(n+'.png'),dpi=140);plt.close()
for c,n in [('Proveedor','proveedores'),('Costo real CLP','costos'),('Año fabricación equipo','fabricacion')]:
 plt.figure(figsize=(8,3.5));s=d[c].dropna();s.value_counts().sort_index().plot.bar() if n=='proveedores' else plt.hist(s,bins=20);plt.title(c);save(n)
plt.figure(figsize=(8,3));profile.porcentaje[profile.porcentaje>0].plot.barh();plt.xlabel('% faltantes');save('faltantes')
plt.figure(figsize=(8,6));plt.imshow(confusion_matrix(z,pred,labels=classes),cmap='Blues');plt.xticks(range(len(classes)),classes,rotation=90,fontsize=7);plt.yticks(range(len(classes)),classes,fontsize=7);plt.colorbar();plt.xlabel('Predicho');plt.ylabel('Real');save('confusion')
plt.figure(figsize=(8,5));q=pd.crosstab(d.Región,d.Proveedor);plt.imshow(q,aspect='auto',cmap='Blues');plt.xticks(range(len(classes)),classes,rotation=90,fontsize=7);plt.yticks(range(len(q)),q.index,fontsize=7);plt.colorbar();save('region')
plt.figure(figsize=(7,3));plt.plot(t.model.named_steps['classifier'].loss_curve_);plt.xlabel('Época');plt.ylabel('Pérdida');save('curva')
# Balanceo sobre MLP de 32 unidades, misma validación.
rng=np.random.default_rng(42); groups=[np.where(y.to_numpy()==c)[0] for c in classes]; bal=[]
for name,idx in [('Sin balanceo',np.arange(len(y))),('Sobremuestreo',np.concatenate([rng.choice(g,max(map(len,groups)),replace=True) for g in groups])),('Submuestreo',np.concatenate([rng.choice(g,min(map(len,groups)),replace=False) for g in groups])),('Sobremuestreo moderado',np.concatenate([rng.choice(g,max(len(g),int(np.median(list(map(len,groups))))),replace=len(g)<np.median(list(map(len,groups)))) for g in groups]))]:
 m=MLPClassifier(hidden_layer_sizes=(32,),alpha=.001,max_iter=90,random_state=42);m.fit(X[idx],y.iloc[idx]);p=m.predict_proba(V);bal.append([name,len(idx),f1_score(v,m.predict(V),average='macro'),top_k_accuracy_score(v,p,k=3,labels=classes),log_loss(v,p,labels=classes)])
pd.DataFrame(bal,columns=['balanceo','n','f1','top3','logloss']).to_csv(O/'balanceo.csv',index=False)
# Shapley exacto por variable original con referencia única de entrenamiento.
import itertools,math,json
ref=t.train[f].mode().iloc[0]; cases=[]
for k in [np.where(pred==z.to_numpy())[0][0],np.where(pred!=z.to_numpy())[0][0]]:
 x=t.test.iloc[k][f]; target=list(t.model.classes_).index(pred[k]); masks=list(itertools.product([0,1],repeat=6)); frames=pd.DataFrame([{c:x[c] if mask[i] else ref[c] for i,c in enumerate(f)} for mask in masks]); vals=dict(zip(masks,t.model.predict_proba(frames)[:,target])); phi=[]
 for i in range(6):phi.append(sum(math.factorial(sum(m))*math.factorial(5-sum(m))/math.factorial(6)*(vals[tuple(1 if j==i else q for j,q in enumerate(m))]-vals[m]) for m in masks if not m[i]))
 cases.append({'real':z.iloc[k],'predicho':pred[k],'base':vals[(0,)*6],'probabilidad':vals[(1,)*6],'contribuciones':dict(zip(f,phi))})
(O/'shapley.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2));
for i,c in enumerate(cases):
 plt.figure(figsize=(8,3));pd.Series(c['contribuciones']).plot.barh();plt.xlabel('Contribución a probabilidad');save('shapley'+str(i))
