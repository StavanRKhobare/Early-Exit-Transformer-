# Real energy of resolution-cascade and static-resolution designs against dedicated B0 at 224. MEASURED. Close all apps first.
# Every design starts from the raw 32x32 uint8 image on the device and pays for its own resize, B0 included.
# Usage: .venv/bin/python scripts/cascade_energy.py --designs "b0@224|r160@160 g8@0.05|elastic 128-224 ens t=0.05" [--minutes 90] [--out name] [--smoke]
# Design grammar (as printed by cascade_selection.py):
#   static : "<model>@<R>[ g<l>@<t>[,g<l>@<t>]]"
#   cascade: "<model> <R1>-<R2>[-<R3>] <last|ens> t=<t1>[,<t2>][ g<l>@<t>]"   (exit inside the last stage)
import os, sys, re, json, time, math, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load_notebook import notebook_source
SMOKE_RUN="--smoke" in sys.argv
def _arg(k,d=None):return sys.argv[sys.argv.index(k)+1] if k in sys.argv else d
DESIGNS=[d.strip() for d in _arg("--designs","").split("|") if d.strip()];MINUTES=float(_arg("--minutes","90"));SUB=_arg("--out","cascade")
os.environ.update(GV_AMP="0", GV_HW="laptopfp32", GV_CPU_REGIME="0", GV_STAGES="", MPLBACKEND="Agg")
exec(compile(notebook_source(), "experiment.ipynb", "exec"))     # meters, real_once, gpu_state, sync, amp_ctx
ROOT=os.path.abspath("outputs");CK=ROOT+"/scratch/ft_pilot/";OUT=ROOT+"/results/real_energy/"+SUB+("_smoke" if SMOKE_RUN else "")+"/";os.makedirs(OUT,exist_ok=True)
DEADLINE=time.time()+60*(5 if SMOKE_RUN else MINUTES)
WINDOW,N_IMG,REPS,COOL_C,COOL_MAX=(1.,64,1,200,1) if SMOKE_RUN else (15.,1000,6,70,240)
REGIMES=[("cuda",32),("cpu",32),("cpu",1),("cuda",1)]
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(str(x) for x in a);print(s,flush=True);open(OUT+"progress.log","a").write(s+"\n")
EXS=(4,6,8,10)
def parse(d):
    m=re.match(r"^(\S+)@(\d+)((?: g\d+@[\d.]+,?)*)$",d.replace(", ",","))
    if m:
        ex=[(int(a),float(b)) for a,b in re.findall(r"g(\d+)@([\d.]+)",m[3])];return dict(model=m[1],stages=[int(m[2])],comb="last",thr=[],exit=ex)
    m=re.match(r"^(\S+) ([\d-]+) (last|ens) t=([\d.,]+)(?: g(\d+)@([\d.]+))?$",d);assert m,f"cannot parse {d}"
    return dict(model=m[1],stages=[int(x) for x in m[2].split("-")],comb=m[3],thr=[float(x) for x in m[4].split(",")],exit=[(int(m[5]),float(m[6]))] if m[5] else [])
assert DESIGNS,"give --designs"
P_=[parse(d) for d in DESIGNS];log("designs",DESIGNS)
# ---------------- data
d_=torch.load(ROOT+"/scratch/cache/cifar10_uint8.pt",weights_only=True);sp=json.load(open(ROOT+"/results/splits.json"))
used=set(sp["train"])|set(sp["cal"])|set(sp["val"]);un=sorted(set(range(50000))-used);Xtr,Ytr=d_["Xtr"],d_["Ytr"]
idx=np.random.RandomState(2026).permutation(25000)[10000:10000+N_IMG];Xu=Xtr[[un[i] for i in idx]];Yu=Ytr[[un[i] for i in idx]]
def prep(x,R):
    x=x.float()/255.;x=F.interpolate(x,size=(R,R),mode="bilinear",align_corners=False);return (x-.5)/.5
def load_bb(name,dev):
    b=timm.create_model("vit_tiny_patch16_224",pretrained=False,num_classes=0,dynamic_img_size=True);s=torch.load(CK+f"ft_{name}.pt",weights_only=True,map_location="cpu");b.load_state_dict(s["bb"]);h=nn.Linear(192,10);h.load_state_dict(s["head"]);return b.to(dev).eval(),h.to(dev).eval()
# ---------------- exit heads and temperatures: same recipe as extract_elastic.py, refit here and checked against the saved probabilities
GT=torch.logspace(-1.3,1,200)
def fit(X,y):
    torch.manual_seed(1000);h=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.GELU(),nn.Linear(192,10)).to("cuda");X=X.float().to("cuda");y=y.to("cuda");o=torch.optim.AdamW(h.parameters(),lr=2e-3,weight_decay=1e-4);n=len(y);s_=torch.optim.lr_scheduler.OneCycleLR(o,max_lr=2e-3,total_steps=10*int(np.ceil(n/128)),pct_start=.1)
    for _ in range(10):
        p=torch.randperm(n,device="cuda")
        for i in range(0,n,128):
            b=p[i:i+128];l=F.cross_entropy(h(X[b]),y[b]);o.zero_grad(set_to_none=True);l.backward();o.step();s_.step()
    return h.eval()
@torch.no_grad()
def feats(bb,X,R,slots):
    r={k:[] for k in slots}
    for i in range(0,len(X),250):
        t=bb._pos_embed(bb.patch_embed(prep(X[i:i+250].cuda(),R)));t=bb.norm_pre(t)
        for l,b in enumerate(bb.blocks,1):
            t=b(t)
            if l in r:r[l].append(t[:,1:].mean(1).cpu())
        if "final" in r:r["final"].append(bb.norm(t)[:,0].cpu())
    return {k:torch.cat(v) for k,v in r.items()}
Ysp={s:Ytr[sp[s]] for s in("train","cal","val")};Xsp={s:Xtr[sp[s]] for s in("train","cal","val")}
if SMOKE_RUN:Xsp={s:v[::25] for s,v in Xsp.items()};Ysp={s:v[::25] for s,v in Ysp.items()}
HEADS={}   # (model,R,slot) -> (module, T)
for q in P_:
    bb,fh=load_bb(q["model"],"cuda");saved=dict(np.load(ROOT+f"/results/elastic/probs_{q['model']}.npz"))
    for si,R in enumerate(q["stages"]):
        need=["final"]+([l for l,_ in q["exit"]] if si==len(q["stages"])-1 else [])
        need=[s for s in need if (q["model"],R,s) not in HEADS]
        if not need:continue
        Fx={s:feats(bb,Xsp[s],R,need) for s in Xsp}
        for slot in need:
            h=fh if slot=="final" else fit(Fx["train"][slot],Ysp["train"])
            with torch.no_grad():lc=h(Fx["cal"][slot].cuda()).cpu();pv=h(Fx["val"][slot].cuda()).argmax(-1).cpu().numpy()
            T=float(GT[torch.stack([F.cross_entropy(lc/t,Ysp["cal"]) for t in GT]).argmin()])
            ag=(pv==saved[f"{R}|{slot}|val"][::25 if SMOKE_RUN else 1].argmax(-1)).mean();HEADS[(q["model"],R,slot)]=(h.cpu(),T);log("head",q["model"],R,slot,"T",round(T,3),"agreement with saved",round(float(ag),4))
    del bb
torch.cuda.empty_cache()
# ---------------- the runnable model
LN10=math.log(10)
def ent(p):return -(p*p.clamp_min(1e-12).log()).sum(-1)/LN10
class Cascade(nn.Module):
    def __init__(s,q,bb,fh,dev):
        super().__init__();s.q,s.bb,s.fh=q,bb,fh;s.ex={l:(copy.deepcopy(HEADS[(q["model"],q["stages"][-1],l)][0]).to(dev).eval(),HEADS[(q["model"],q["stages"][-1],l)][1],t) for l,t in q["exit"]}
        s.T={R:HEADS[(q["model"],R,"final")][1] for R in q["stages"]}
    @torch.no_grad()
    def forward(s,x,tau=None):
        n=x.shape[0];pred=torch.zeros(n,dtype=torch.long,device=x.device);alive=torch.arange(n,device=x.device);acc=None;S=s.q["stages"]
        for si,R in enumerate(S):
            last=si==len(S)-1;xs=x[alive];t=s.bb.norm_pre(s.bb._pos_embed(s.bb.patch_embed(prep(xs,R))));live=torch.arange(len(alive),device=x.device)
            for l,blk in enumerate(s.bb.blocks,1):
                t=blk(t)
                if last and l in s.ex:
                    h,T,th=s.ex[l];p=F.softmax(h(t[:,1:].mean(1))/T,-1)
                    if s.q["comb"]=="ens" and acc is not None:p=(acc[live]+p)/(si+1)
                    m=ent(p)<th
                    if m.any():
                        pred[alive[live[m]]]=p[m].argmax(-1);keep=~m
                        if not keep.any():return pred,{}
                        t,live=t[keep],live[keep]
            p=F.softmax(s.fh(s.bb.norm(t)[:,0])/s.T[R],-1)
            if last:
                if s.q["comb"]=="ens" and acc is not None:p=(acc[live]+p)/(si+1)
                pred[alive[live]]=p.argmax(-1);return pred,{}
            # non-last stage: every image of this stage is still in t (no exits inside non-last stages)
            if s.q["comb"]=="ens":acc=p if acc is None else acc+p;q_=acc/(si+1)
            else:q_=p;acc=None
            m=ent(q_)<s.q["thr"][si];pred[alive[m]]=q_[m].argmax(-1)
            if m.all():return pred,{}
            alive=alive[~m]
            if acc is not None:acc=acc[~m]
        return pred,{}
class Static(Cascade):pass
rapl_ok=make_rapl() is not None or SMOKE_RUN
if not rapl_ok:log("WARNING: CPU energy is not readable (run: sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj), CPU regimes skipped")
ctx={}
for dev in("cuda","cpu"):
    if dev=="cpu" and not rapl_ok:continue
    ms={};bbs={}
    def get(m):
        if m not in bbs:bbs[m]=load_bb(m,dev)
        return bbs[m]
    bz,hz=get("b0");HEADS.setdefault(("b0",224,"final"),(hz.cpu(),1.0))
    ms["B0"]=Cascade(dict(model="b0",stages=[224],comb="last",thr=[],exit=[]),bz,hz,dev)
    for d,q in zip(DESIGNS,P_):b,h=get(q["model"]);ms[d]=Cascade(q,b,h,dev)
    ctx[dev]=dict(models=ms,x=Xu.to(dev),meter=make_meter(dev),aux=make_rapl() if dev=="cuda" else None)
log("ready: GPU",gpu_state(),"RAPL",rapl_ok)
rows=[];rng=np.random.RandomState(7)
def summarise():
    R=pd.DataFrame(rows);R.to_csv(OUT+"runs.csv",index=False);res=[]
    for (dv,b),g in R.groupby(["dev","batch"]):
        pv=g.pivot_table(index="rep",columns="design",values="gross_per_sample")
        if "B0" not in pv:continue
        for d in pv.columns:
            if d=="B0":continue
            r=(1-pv[d]/pv["B0"]).dropna()*100;gd=g[g.design==d]
            res.append(dict(dev=dv,batch=b,design=d,reps=len(r),saved_pct=r.mean(),ci95={2:12.71,3:4.303,4:3.182,5:2.776,6:2.571}.get(len(r),np.nan)*r.std()/np.sqrt(len(r)) if len(r)>1 else np.nan,
                            acc=gd.acc.mean(),b0_acc=g[g.design=="B0"].acc.mean(),j_per_image=gd.gross_per_sample.mean(),b0_j=g[g.design=="B0"].gross_per_sample.mean(),temp_max=gd.temp_end.max()))
    S=pd.DataFrame(res);S.to_csv(OUT+"summary.csv",index=False);return S
stop=False
for rep in range(REPS):
    for dev,batch in REGIMES:
        if dev not in ctx:continue
        c=ctx[dev];names=list(c["models"])
        for i in rng.permutation(len(names)):
            if time.time()>DEADLINE:stop=True;break
            nm=names[i];t0=time.time()
            if dev=="cuda":
                while gpu_state().get("temp_c",0)>COOL_C and time.time()-t0<COOL_MAX:time.sleep(3)
            else:time.sleep(3)
            st=gpu_state();time.sleep(1)
            r=real_once(c["models"][nm],0.,c["x"],Yu,batch,dev,c["meter"],c["aux"],WINDOW);en=gpu_state()
            rows.append(dict(rep=rep,dev=dev,batch=batch,design=nm,temp_start=st.get("temp_c"),temp_end=en.get("temp_c"),clock_end=en.get("clock_mhz"),slowdown=en.get("sw_thermal_slowdown"),**r));summarise()
            log(rep,dev,batch,nm,"J/img",round(r["gross_per_sample"],4),"acc",r["acc"],"temp",st.get("temp_c"),en.get("temp_c"))
        if stop:break
    if stop:break
S=summarise();print(S.round(3).to_string(index=False));log("DONE",len(rows),"measurements","stopped at deadline" if stop else "all repeats finished")
