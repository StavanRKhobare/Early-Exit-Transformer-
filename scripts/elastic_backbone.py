# Elastic-resolution backbone: one ViT-Tiny trained to work at several input resolutions (token counts).
# Same data, optimiser, epochs and augmentation as shared_backbone.py. Float32. Validation only.
# Each step: full-resolution (224) cross-entropy, plus one randomly sampled lower resolution trained with
# cross-entropy and in-place distillation from the detached 224 output (sandwich rule, as in slimmable / BigNAS / MutualNet).
# Env: GV_TAG (name), GV_SEED, GV_RES (comma list; the largest is the teacher), GV_KD (1 = distill, 0 = CE only),
#      GV_MODE ("sandwich" default, "single" = one uniformly sampled resolution per step, used for dedicated models when GV_RES has one value).
import os, json, time, subprocess, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
TAG=os.environ.get("GV_TAG","elastic");SEED=int(os.environ.get("GV_SEED","0"));RES=[int(r) for r in os.environ.get("GV_RES","64,96,128,160,224").split(",")]
KD=os.environ.get("GV_KD","1")=="1";MODE=os.environ.get("GV_MODE","sandwich" if len(RES)>1 else "single");SMOKE=os.environ.get("FT_SMOKE","0")=="1"
ROOT=os.path.abspath("outputs");OUT=ROOT+f"/results/elastic/models/{TAG}"+("_smoke" if SMOKE else "");CK=ROOT+"/scratch/ft_pilot/"
os.makedirs(OUT,exist_ok=True);DEV="cuda";EPOCHS=1 if SMOKE else int(os.environ.get("GV_EPOCHS","5"));BATCH=64;TOP=max(RES);LOW=[r for r in RES if r!=TOP]
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(str(x) for x in a);print(s,flush=True);open(OUT+"/progress.log","a").write(s+"\n")
def gpu(): return subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,clocks.gr,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()
d=torch.load(ROOT+"/scratch/cache/cifar10_uint8.pt",weights_only=True);sp=json.load(open(ROOT+"/results/splits.json"))
if SMOKE:sp={k:v[::40] for k,v in sp.items()}
X,Y=d["Xtr"][sp["train"]],d["Ytr"][sp["train"]];Xv,Yv=d["Xtr"][sp["val"]],d["Ytr"][sp["val"]]
def prep(x,R):
    x=x.to(DEV).float()/255.;x=F.interpolate(x,size=(R,R),mode="bilinear",align_corners=False);return (x-.5)/.5
def augment(x):
    n=x.shape[0];p=F.pad(x.float(),(4,4,4,4),mode="reflect");ox,oy=torch.randint(0,9,(n,),device=x.device),torch.randint(0,9,(n,),device=x.device);a=torch.arange(32,device=x.device)
    ix,iy=ox[:,None]+a[None],oy[:,None]+a[None];b=torch.arange(n,device=x.device)[:,None,None,None];c=torch.arange(3,device=x.device)[None,:,None,None]
    out=p[b,c,iy[:,None,:,None],ix[:,None,None,:]];f=torch.rand(n,device=x.device)<.5;out[f]=out[f].flip(-1);return out
def fwd(bb,head,x):return head(bb(x))
@torch.no_grad()
def acc(bb,head,R,XX,YY):
    c=0
    for i in range(0,len(YY),200):c+=(fwd(bb,head,prep(XX[i:i+200],R)).argmax(-1).cpu()==YY[i:i+200]).sum().item()
    return 100*c/len(YY)
torch.manual_seed(SEED);np.random.seed(SEED)
bb=timm.create_model("vit_tiny_patch16_224",pretrained=True,num_classes=0,dynamic_img_size=True).to(DEV);head=nn.Linear(192,10).to(DEV)
G=[{"params":list(head.parameters()),"lr":1e-3},{"params":list(bb.norm.parameters()),"lr":1e-4}]+[{"params":list(b.parameters()),"lr":1e-4*.8**(12-l)} for l,b in enumerate(bb.blocks,1)]+[{"params":list(bb.patch_embed.parameters())+[bb.cls_token,bb.pos_embed],"lr":1e-4*.8**12}]
opt=torch.optim.AdamW(G,weight_decay=.01);steps=max(2,EPOCHS*(len(Y)//BATCH));sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[g["lr"] for g in G],total_steps=steps,pct_start=.3 if SMOKE else .1)
path=CK+(f"smoke_{TAG}.pt" if SMOKE else f"ft_{TAG}_ckpt.pt");start=0
if os.path.exists(path) and not SMOKE:
    s=torch.load(path,map_location=DEV,weights_only=False);bb.load_state_dict(s["bb"]);head.load_state_dict(s["head"]);opt.load_state_dict(s["opt"]);sch.load_state_dict(s["sch"]);start=s["epoch"];torch.set_rng_state(s["rng"].cpu());log("resumed at epoch",start)
rs=np.random.RandomState(SEED);rs.randint(0,max(1,len(LOW)),size=start*(len(Y)//BATCH))
STEPLOG=OUT+"/steps.csv"
if not os.path.exists(STEPLOG):open(STEPLOG,"w").write("epoch,step_in_epoch,step,running_loss,batch_loss,lr_block12\n")
log(f"{TAG}: start at epoch {start}, res {RES}, mode {MODE}, kd {KD}, seed {SEED}, {steps} steps, gpu {gpu()}")
for ep in range(start,EPOCHS):
    bb.train();g=torch.Generator().manual_seed(1000+ep+100*SEED);perm=torch.randperm(len(Y),generator=g);t0=time.time();tot=0;n=0
    for i in range(0,len(Y)-BATCH+1,BATCH):
        idx=perm[i:i+BATCH];xa=augment(X[idx].to(DEV));y=Y[idx].to(DEV)
        if MODE=="single":
            R=RES[rs.randint(0,len(RES))];loss=F.cross_entropy(fwd(bb,head,prep(xa,R)),y)
        else:
            zt=fwd(bb,head,prep(xa,TOP));loss=F.cross_entropy(zt,y)
            R=LOW[rs.randint(0,len(LOW))];zl=fwd(bb,head,prep(xa,R))
            ll=F.cross_entropy(zl,y)
            if KD:ll=.5*ll+.5*F.kl_div(F.log_softmax(zl,-1),F.softmax(zt.detach(),-1),reduction="batchmean")
            loss=loss+ll
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(bb.parameters(),1.);opt.step();sch.step();tot+=loss.item();n+=1
        if n%20==0:open(STEPLOG,"a").write(f"{ep},{n},{ep*(len(Y)//BATCH)+n},{tot/n:.4f},{loss.item():.4f},{sch.get_last_lr()[-2]:.3e}\n")
    bb.eval();head.eval();res={R:acc(bb,head,R,Xv,Yv) for R in RES}
    log(f"{TAG}: epoch {ep+1}/{EPOCHS} loss {tot/max(n,1):.3f} {time.time()-t0:.0f}s | val "+" ".join(f"{k}:{v:.2f}" for k,v in res.items())+f" | temp,clock,W {gpu()}")
    if not SMOKE:
        torch.save({"bb":bb.state_dict(),"head":head.state_dict(),"opt":opt.state_dict(),"sch":sch.state_dict(),"epoch":ep+1,"rng":torch.get_rng_state()},path+".tmp");os.replace(path+".tmp",path)
if not SMOKE:
    torch.save({"bb":bb.state_dict(),"head":head.state_dict(),"res":RES},CK+f"ft_{TAG}.pt");os.remove(path)
rows=[dict(model=TAG,res=R,val=acc(bb,head,R,Xv,Yv)) for R in sorted(set(RES)|{64,96,128,160,192,224})]
o=pd.DataFrame(rows);o.to_csv(OUT+"/val_by_res.csv",index=False);print(o.round(2).to_string(index=False));log("DONE")
