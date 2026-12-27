"""Experimento de sensibilidad 30/60/90 épocas: validación, sin tocar checkpoint ni prueba."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, log_loss
from app.main import ART, COLUMN_NAMES, Residual, load_model
from generar_referencia import read_data


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data = read_data()
    train = data.iloc[:int(len(data)*.7)]
    validation = data.iloc[int(len(data)*.7):int(len(data)*.85)]
    predictor = load_model()
    torch.manual_seed(42)
    classes = np.array(predictor.classes_)
    cols = list(COLUMN_NAMES.values())
    x = torch.tensor(predictor.pre.transform(train[cols]).toarray(), dtype=torch.float32)
    v = torch.tensor(predictor.pre.transform(validation[cols]).toarray(), dtype=torch.float32)
    y = np.searchsorted(classes, train["Proveedor"])
    labels = np.searchsorted(classes, validation["Proveedor"])
    groups = [np.flatnonzero(y == i) for i in range(len(classes))]
    n = min(map(len,groups))
    indices = np.concatenate([rng.choice(group, n, replace=False) for group in groups])
    target = torch.tensor(y)
    model = Residual(x.shape[1],32,len(classes))
    optimizer = torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.001)
    history = []
    for epoch in range(1,91):
        model.train()
        for batch in np.array_split(rng.permutation(indices),max(1,int(np.ceil(len(indices)/128)))):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[batch]), target[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p = model(v).softmax(1).numpy()
        history.append({"epoch":epoch,"f1":float(f1_score(labels,p.argmax(1),average="macro",zero_division=0)),
                        "logloss":float(log_loss(labels,p,labels=np.arange(len(classes))))})
    results = {str(limit): max(history[:limit],key=lambda row:(row["f1"],-row["logloss"])) for limit in (30,60,90)}
    pd.DataFrame(history).to_csv(ART/"sensibilidad_epocas.csv",index=False)
    (ART/"sensibilidad_epocas.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)


if __name__ == "__main__":
    main()
