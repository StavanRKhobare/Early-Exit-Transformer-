# Probabilities for elastic-resolution and static-resolution models: for each resolution, the fine-tuned final head
# (temperature-scaled on cal) and patch-average MLP exit heads after blocks 4, 6, 8, 10 (trained on train features, temperature on cal).
# Splits saved: val, test, unused (25,000). Float32. Usage: GV_MODELS="elastic:64,96,128,160,192,224;r160:160"
import os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
ROOT=os.path.abspath("outputs");CK=ROOT+"/scratch/ft_pilot/";OUT=ROOT+"/results/elastic/";DEV="cuda"
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(str(x) for x in a);print(s,flush=True);open(OUT+"extract.log","a").write(s+"\n")
d=torch.load(ROOT+"/scratch/cache/cifar10_uint8.pt",weights_only=True);sp=json.load(open(ROOT+"/results/splits.json"))
used=set(sp["train"])|set(sp["cal"])|set(sp["val"]);un=sorted(set(range(50000))-used);assert len(un)==25000
DATA={"train":(d["Xtr"][sp["train"]],d["Ytr"][sp["train"]]),"cal":(d["Xtr"][sp["cal"]],d["Ytr"][sp["cal"]]),"val":(d["Xtr"][sp["val"]],d["Ytr"][sp["val"]]),"test":(d["Xte"],d["Yte"]),"unused":(d["Xtr"][un],d["Ytr"][un])}
PS=("val","test","unused");EX=(4,6,8,10);GT=torch.logspace(-1.3,1,200)
def prep(x,R):
    x=x.to(DEV).float()/255.;x=F.interpolate(x,size=(R,R),mode="bilinear",align_corners=False);return (x-.5)/.5
@torch.no_grad()
def feats(bb,X,R):
    r={k:[] for k in (*EX,"final")}
    for i in range(0,len(X),250):
        t=bb._pos_embed(bb.patch_embed(prep(X[i:i+250],R)));t=bb.norm_pre(t)
        for l,b in enumerate(bb.blocks,1):
            t=b(t)
            if l in EX:r[l].append(t[:,1:].mean(1).cpu().half())
        r["final"].append(bb.norm(t)[:,0].cpu().half())
    return {k:torch.cat(v) for k,v in r.items()}
def mk():return nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.GELU(),nn.Linear(192,10)).to(DEV)
def fit(X,y,seed=0):
    torch.manual_seed(1000+seed);h=mk();X=X.float().to(DEV);y=y.to(DEV);o=torch.optim.AdamW(h.parameters(),lr=2e-3,weight_decay=1e-4);n=len(y);st=10*int(np.ceil(n/128));s=torch.optim.lr_scheduler.OneCycleLR(o,max_lr=2e-3,total_steps=st,pct_start=.1)
    for _ in range(10):
        p=torch.randperm(n,device=DEV)
        for i in range(0,n,128):
            b=p[i:i+128];l=F.cross_entropy(h(X[b]),y[b]);o.zero_grad(set_to_none=True);l.backward();o.step();s.step()
    return h.eval()
def temp(lc,yc):return float(GT[torch.stack([F.cross_entropy(lc/t,yc) for t in GT]).argmin()])
SPEC=os.environ.get("GV_MODELS","elastic:64,96,128,160,192,224")
for item in SPEC.split(";"):
    name,rs=item.split(":");RES=[int(r) for r in rs.split(",")];out=OUT+f"probs_{name}.npz"
    if os.path.exists(out):log(name,"exists, skipped");continue
    s=torch.load(CK+f"ft_{name}.pt",weights_only=True,map_location=DEV);bb=timm.create_model("vit_tiny_patch16_224",pretrained=False,num_classes=0,dynamic_img_size=True).to(DEV).eval();bb.load_state_dict(s["bb"])
    fh=nn.Linear(192,10).to(DEV);fh.load_state_dict(s["head"]);fh.eval();P={};meta=[]
    for R in RES:
        t0=time.time();Fx={k:feats(bb,DATA[k][0],R) for k in DATA};log(name,R,f"features {time.time()-t0:.0f}s")
        for slot in (*EX,"final"):
            h=fh if slot=="final" else fit(Fx["train"][slot],DATA["train"][1])
            with torch.no_grad():
                lg={k:h(Fx[k][slot].float().to(DEV)).cpu() for k in ("cal",*PS)}
            T=temp(lg["cal"],DATA["cal"][1])
            for k in PS:P[f"{R}|{slot}|{k}"]=F.softmax(lg[k]/T,-1).numpy().astype(np.float16)
            meta.append(dict(model=name,res=R,slot=str(slot),T=T,val=100*(lg["val"].argmax(-1)==DATA["val"][1]).float().mean().item()))
            if slot=="final":P[f"{R}|final_raw|val"]=F.softmax(lg["val"],-1).numpy().astype(np.float16)
        del Fx;log(name,R,"heads:"," ".join(f"{m['slot']}:{m['val']:.2f}" for m in meta if m["res"]==R))
    np.savez(out,**P);import pandas as pd;pd.DataFrame(meta).to_csv(OUT+f"heads_{name}.csv",index=False);log(name,"saved")
log("EXTRACT DONE",SPEC)
