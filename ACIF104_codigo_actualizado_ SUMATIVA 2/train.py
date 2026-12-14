
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE = Path(__file__).resolve().parent
FEATURES = ["Región", "Familia de activo", "Actividad", "Criticidad", "Tipo mantenimiento", "Año fabricación equipo"]
CATEGORICAL = FEATURES[:-1]
NUMERIC = FEATURES[-1:]
df = pd.read_excel(BASE / "data/ordenes_sinteticas.xlsx", sheet_name="Listado OT")
df["Fecha creación"] = pd.to_datetime(df["Fecha creación"], errors="coerce")
df = df.dropna(subset=["Fecha creación", "Proveedor"]).sort_values("Fecha creación").reset_index(drop=True)
n = len(df)
train, val, test = df.iloc[:int(n*.7)], df.iloc[int(n*.7):int(n*.85)], df.iloc[int(n*.85):]
pre = ColumnTransformer([
 ("cat", Pipeline([("fill",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CATEGORICAL),
 ("num", Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC)
])
model = Pipeline([("pre",pre),("classifier",MLPClassifier(hidden_layer_sizes=(32,),alpha=.001,max_iter=90,random_state=42,early_stopping=False))])
# Oversampling is confined to training only.
counts = train["Proveedor"].value_counts()
target = int(counts.max())
balanced = pd.concat([g.sample(n=target,replace=True,random_state=42) for _,g in train.groupby("Proveedor")],ignore_index=True)
model.fit(balanced[FEATURES],balanced["Proveedor"])
def scores(frame):
 y=frame["Proveedor"]
 pred=model.predict(frame[FEATURES])
 return {"accuracy":round(float(accuracy_score(y,pred)),4),"macro_f1":round(float(f1_score(y,pred,average="macro",zero_division=0)),4),"macro_precision":round(float(precision_score(y,pred,average="macro",zero_division=0)),4),"macro_recall":round(float(recall_score(y,pred,average="macro",zero_division=0)),4)}
(BASE/"models").mkdir(exist_ok=True)
joblib.dump(model,BASE/"models/model.joblib")
info={"rows":n,"train":len(train),"validation":len(val),"test":len(test),"validation_metrics":scores(val),"test_metrics":scores(test),"features":FEATURES,"classes":len(model.classes_)}
(BASE/"models/metrics.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(info,ensure_ascii=False,indent=2))
