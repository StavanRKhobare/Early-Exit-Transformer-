# Control: accuracy of existing fine-tuned models at lower input resolution, no retraining (pos-embed interpolated). Validation only.
import os, json, torch, torch.nn as nn, torch.nn.functional as F, timm, pandas as pd
ROOT=os.path.abspath("outputs");CK=ROOT+"/scratch/ft_pilot/";DEV="cuda"
d=torch.load(ROOT+"/scratch/cache/cifar10_uint8.pt",weights_only=True);sp=json.load(open(ROOT+"/results/splits.json"))
Xv,Yv=d["Xtr"][sp["val"]],d["Ytr"][sp["val"]];rows=[]
for name in ("b0","shared"):
    s=torch.load(CK+f"ft_{name}.pt",weights_only=True,map_location=DEV)
    bb=timm.create_model("vit_tiny_patch16_224",pretrained=False,num_classes=0,dynamic_img_size=True).to(DEV).eval();bb.load_state_dict(s["bb"]);h=nn.Linear(192,10).to(DEV);h.load_state_dict(s["head"])
    for R in (48,64,80,96,112,128,160,192,224):
        c=0
        with torch.no_grad():
            for i in range(0,4000,200):
                x=F.interpolate(Xv[i:i+200].to(DEV).float()/255.,size=(R,R),mode="bilinear",align_corners=False);x=(x-.5)/.5
                c+=(h(bb(x)).argmax(-1).cpu()==Yv[i:i+200]).sum().item()
        rows.append(dict(model=name,res=R,tokens=(R//16)**2,val=c/40));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(ROOT+"/results/elastic/res_zeroshot.csv",index=False)
