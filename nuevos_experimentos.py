"""Comparación temporal, balanceo y búsqueda de hiperparámetros. CPU, semilla 42."""
import os
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import time, json, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_score,top_k_accuracy_score,log_loss,classification_report,confusion_matrix
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import train as t
O=Path(__file__).parent/'resultados_nuevos';O.mkdir(exist_ok=True)
torch.set_num_threads(1)
pre=clone(t.pre); X=pre.fit_transform(t.train[t.FEATURES]).toarray().astype('float32'); V=pre.transform(t.val[t.FEATURES]).toarray().astype('float32'); T=pre.transform(t.test[t.FEATURES]).toarray().astype('float32')
classes=np.sort(t.train.Proveedor.unique()); y=np.searchsorted(classes,t.train.Proveedor); v=np.searchsorted(classes,t.val.Proveedor); z=np.searchsorted(classes,t.test.Proveedor); K=len(classes); D=X.shape[1]
class Residual(nn.Module):
 def __init__(self,h):
  super().__init__();self.inp=nn.Linear(D,h);self.block=nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,h));self.out=nn.Linear(h,K)
 def forward(self,x):
  a=self.inp(x).relu();return self.out((a+self.block(a)).relu())
class Attention(nn.Module):
 def __init__(self,h):
  super().__init__();self.w=nn.Parameter(torch.randn(D,h)*.1);self.b=nn.Parameter(torch.randn(D,h)*.1);self.att=nn.MultiheadAttention(h,4,batch_first=True);self.norm=nn.LayerNorm(h);self.out=nn.Linear(h,K)
 def forward(self,x):
  a=x.unsqueeze(-1)*self.w+self.b; b,_=self.att(a,a,a,need_weights=False);return self.out(self.norm(a+b).mean(1))
def metrics(y,p):
 q=p.argmax(1);return dict(accuracy=accuracy_score(y,q),f1=f1_score(y,q,average='macro',zero_division=0),recall=recall_score(y,q,average='macro',zero_division=0),precision=precision_score(y,q,average='macro',zero_division=0),top3=top_k_accuracy_score(y,p,k=3,labels=np.arange(K)),logloss=log_loss(y,p,labels=np.arange(K)))
def fit(kind,h=32,wd=.001,mode='none',epochs=60):
 torch.manual_seed(42);rng=np.random.default_rng(42); groups=[np.flatnonzero(y==i) for i in range(K)];idx=np.arange(len(y));weights=None
 if mode in ('over','under'):
  n=(max if mode=='over' else min)(map(len,groups));idx=np.concatenate([rng.choice(g,n,replace=len(g)<n) for g in groups])
 if mode=='weights':weights=torch.tensor(len(y)/(K*np.bincount(y)),dtype=torch.float32)
 m={'MLP':lambda:nn.Sequential(nn.Linear(D,h),nn.ReLU(),nn.Linear(h,K)),'Residual':lambda:Residual(h),'Attention':lambda:Attention(h)}[kind](); opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=wd);loss=nn.CrossEntropyLoss(weight=weights);a=torch.tensor(X);b=torch.tensor(y);vv=torch.tensor(V);hist=[];best=None;start=time.perf_counter()
 for ep in range(epochs):
  m.train()
  for j in np.array_split(rng.permutation(idx),max(1,int(np.ceil(len(idx)/128)))):
   opt.zero_grad();l=loss(m(a[j]),b[j]);l.backward();opt.step()
  m.eval()
  with torch.no_grad():
   p=m(vv).softmax(1).numpy();tr=nn.functional.cross_entropy(m(a),b).item()
  s=metrics(v,p);hist.append(dict(epoch=ep+1,train_loss=tr,val_loss=s['logloss'],val_f1=s['f1']))
  if best is None or (s['f1'],-s['logloss'])>(best[0]['f1'],-best[0]['logloss']):best=(s,copy.deepcopy(m.state_dict()),ep+1)
 m.load_state_dict(best[1]);sec=time.perf_counter()-start
 def predict(a):
  with torch.no_grad():return m(torch.tensor(a)).softmax(1).numpy()
 start=time.perf_counter()
 for _ in range(30):predict(V[:1])
 ms=(time.perf_counter()-start)*1000/30
 tag=f'{kind}_{h}_{wd}_{mode}';pd.DataFrame(hist).to_csv(O/(tag+'_curvas.csv'),index=False)
 row=dict(modelo=kind,h=h,regularizacion=wd,balanceo=mode,epoch=best[2],segundos=sec,ms=ms,parametros=sum(p.numel() for p in m.parameters()),**best[0]);return row,m,predict
rows=[]
for name,m in [('Logistica',LogisticRegression(max_iter=300)),('RandomForest',RandomForestClassifier(n_estimators=100,random_state=42)),('Boosting',HistGradientBoostingClassifier(max_iter=50,random_state=42))]:
 s=time.perf_counter();m.fit(X,y);sec=time.perf_counter()-s;p=m.predict_proba(V);s=time.perf_counter()
 for _ in range(30):m.predict_proba(V[:1])
 rows.append(dict(modelo=name,segundos=sec,ms=(time.perf_counter()-s)*1000/30,**metrics(v,p)))
candidates=[]
for kind in ['MLP','Residual','Attention']:
 r,m,p=fit(kind,h=16 if kind=='Attention' else 32,epochs=30);rows.append(r);candidates.append((r,m,p))
pd.DataFrame(rows).to_csv(O/'comparacion.csv',index=False)
# Selección por validación exclusivamente; búsqueda de tamaños, regularización y balanceo.
kind=max(candidates,key=lambda q:(q[0]['f1'],-q[0]['logloss']))[0]['modelo']; trials=[]; detail=[]
for h in [16,32]:
 for wd in [.0001,.001]:
  r,m,p=fit(kind,h,wd,epochs=30);trials.append((r,m,p))
best=max(trials,key=lambda q:(q[0]['f1'],-q[0]['logloss']));pd.DataFrame([q[0] for q in trials]).to_csv(O/'hiperparametros.csv',index=False)
bal=[best]
for mode in ['over','under','weights']:
 bal.append(fit(kind,best[0]['h'],best[0]['regularizacion'],mode,30))
for r,m,p in bal:
 rep=classification_report(v,p(V).argmax(1),labels=np.arange(K),target_names=classes,output_dict=True,zero_division=0)
 for c in classes:detail.append(dict(balanceo=r['balanceo'],proveedor=c,**rep[c]))
pd.DataFrame(detail).to_csv(O/'balanceo_por_proveedor.csv',index=False);pd.DataFrame([q[0] for q in bal]).to_csv(O/'balanceo.csv',index=False)
r,m,p=max(bal,key=lambda q:(q[0]['f1'],-q[0]['logloss']));test=p(T);info={'seleccion':r,'prueba':metrics(z,test),'criterio':'F1 macro validacion, desempate log loss','nota':'Prueba histórica previamente consultada; no constituye evaluación externa independiente.'};(O/'seleccion.json').write_text(json.dumps(info,indent=2));torch.save(m.state_dict(),O/'modelo.pt');import joblib;joblib.dump(pre,O/'preprocesador.joblib');(O/'clases.json').write_text(json.dumps(classes.tolist()));pd.DataFrame(confusion_matrix(z,test.argmax(1),labels=np.arange(K)),index=classes,columns=classes).to_csv(O/'confusion.csv');pd.DataFrame(classification_report(z,test.argmax(1),labels=np.arange(K),target_names=classes,output_dict=True,zero_division=0)).T.to_csv(O/'prueba_por_proveedor.csv');hist=pd.read_csv(O/(f"{r['modelo']}_{r['h']}_{r['regularizacion']}_{r['balanceo']}_curvas.csv"));hist.plot(x='epoch',y=['train_loss','val_loss']);plt.axvline(r['epoch'],ls='--');plt.tight_layout();plt.savefig(O/'curvas_final.png');print(json.dumps(info,indent=2))
