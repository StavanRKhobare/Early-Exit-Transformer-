# Resolution cascade on an elastic backbone, chosen with the same exact-bound Pareto testing as certified_selection.py.
# Energy here is PREDICTED (cost tables, extrapolated below 51 tokens) or counted (MACs). Nothing here is a measured run.
#
# A design runs stages at increasing resolution. After each stage but the last, an image stops if the entropy of its
# prediction is below that stage's threshold. "ens" averages the probabilities of all stages run so far (for both the
# stop decision and the answer); "last" uses only the newest stage. The last stage may have one patch-average exit inside.
# Static designs (one resolution, 0-2 exits) are the baselines, including the dedicated B0 and r160 models.
#
# Data use: as certified_selection.py. Unused 25,000: 10,000 build the Pareto path, 15,000 test it. Test only with --report-test.
import os, sys, json, math, time, itertools, numpy as np, pandas as pd
sys.argv+=[] ;REPORT="--report-test" in sys.argv;REPEATS=int(sys.argv[sys.argv.index("--repeats")+1]) if "--repeats" in sys.argv else 50
ROOT=os.path.abspath("outputs");IN=ROOT+"/results/elastic/";OUT=IN+os.environ.get("GV_OUT","selection")+"/";os.makedirs(OUT,exist_ok=True)
pd.set_option("display.width",250,"display.max_rows",500,"display.max_columns",40)
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(str(x) for x in a);print(s,flush=True);open(OUT+"progress.log","a").write(s+"\n")
L=np.load(ROOT+"/results/shared_backbone/labels.npz");SPL=("unused","test") if REPORT else ("unused",);Y={s:L[s] for s in ("val","test","unused")}
B0P=np.load(ROOT+"/results/shared_backbone/probs_b0.npz");BASE={s:B0P[f"final|none|fthead|{s}"].argmax(-1)==Y[s] for s in Y}
log("baseline dedicated B0 at 224:",{s:round(100*BASE[s].mean(),2) for s in Y})
H=lambda p:-(p*np.log(np.clip(p,1e-12,1))).sum(-1)/np.log(10)
TAU=[.005,.01,.02,.03,.05,.08,.12,.16,.2,.25,.3,.4];EXS=(4,6,8,10)
MODEL=os.environ.get("GV_MODEL","elastic")
STATIC_MODELS=[m for m in os.environ.get("GV_STATIC","b0:224,r160:160,r128:128").split(",") if os.path.exists(IN+f"probs_{m.split(':')[0]}.npz")]
# ---------------- cost model
T_=json.load(open(ROOT+"/results/energy_tables.json"));D=192
def tok(R):return (R//16)**2+1
def table_block(reg,N,b):
    o=T_[reg]["ops"];pts={}
    for k in o:
        if k.startswith("block|"):pts.setdefault(int(k.split("|")[1]),[]).append(o[k][str(b)]["gross"])
    n=np.array(sorted(pts));c=np.array([np.mean(pts[x]) for x in n])
    if N>=n[0]:return float(np.interp(N,n,c))
    a=max(float(np.polyfit(n,c,1)[1]),0.);return a+(c[0]-a)*N/n[0]          # extrapolated below the smallest measured count
def table_embed(reg,N,b):
    e=T_[reg]["ops"]["embed"][str(b)]["gross"];return e*(.3+.7*(N-1)/196)   # assumed 30% fixed, rest scales with patches
def op_tab(reg,fn):
    bs=T_[reg]["batches"];return bs,np.array([fn(b) for b in bs])
def icost(bs,ys,x):
    x=np.asarray(x,float);return np.where(x>=1,np.interp(np.log(np.maximum(x,1.)),np.log(np.array(bs,float)),ys),x*ys[0])
_C={}
def seg(reg,kind,R=None):
    k=(reg,kind,R)
    if k not in _C:
        N=tok(R) if R else None
        if kind=="embed":_C[k]=op_tab(reg,lambda b:table_embed(reg,N,b))
        elif kind=="block":_C[k]=op_tab(reg,lambda b:table_block(reg,N,b))
        elif kind=="head":_C[k]=op_tab(reg,lambda b:T_[reg]["ops"]["head|mlp192"][str(b)]["gross"])
        elif kind=="final":_C[k]=op_tab(reg,lambda b:T_[reg]["ops"]["final|lin"][str(b)]["gross"])
    return _C[k]
def mac(kind,R=None):
    N=tok(R) if R else 0
    return {"embed":(N-1)*16*16*3*D,"block":12*N*D*D+N*N*D,"head":D*D+D*10,"final":D*10}[kind]
# A design's execution: list of ("op", kind, R, gate_index_entering). gate g means "the fraction still running after g gates".
def program(stages,exit_slot):
    prog=[];gate=0
    for si,R in enumerate(stages):
        last=si==len(stages)-1;prog.append(("embed",R,gate))
        for l in range(1,13):
            prog.append(("block",R,gate))
            if last and exit_slot==l:prog.append(("head",None,gate));gate+=1
        prog.append(("final",None,gate))
        if not last:gate+=1
    return prog,gate
def static_program(R,exits):
    prog=[("embed",R,0)];gate=0
    for l in range(1,13):
        prog.append(("block",R,gate))
        if l in exits:prog.append(("head",None,gate));gate+=1
    prog.append(("final",None,gate));return prog,gate
def cost(prog,surv,reg):
    # surv: (n_cand, n_gates+1) fraction of the batch still running after g gates (surv[:,0]=1).
    if reg=="mac":return sum(mac(k,R)*surv[:,g] for k,R,g in prog)
    dev,b=reg;out=0.
    for k,R,g in prog:
        bs,ys=seg(dev,k,R);out=out+icost(bs,ys,b*surv[:,g])
    return out/b
REG=[("cuda_laptop",32),("cpu_laptop",32),("cpu_laptop",1),("cuda_laptop",1),"mac"]
rname=lambda r:"mac" if r=="mac" else f"{r[0]}_b{r[1]}"
B0COST={rname(r):float(cost(static_program(224,())[0],np.ones((1,1)),r)[0]) for r in REG}
# ---------------- candidates
class Fam:
    def __init__(s,name):s.name=name;s.meta=[];s.cor={x:[] for x in SPL};s.code={x:[] for x in SPL};s.progs=[]
    def add(s,meta,prog,ng,cor,code):
        s.meta.append(meta);s.progs.append((prog,ng))
        for x in SPL:s.cor[x].append(cor[x]);s.code[x].append(code[x])
    def done(s):
        s.meta=pd.DataFrame(s.meta)
        for x in SPL:s.cor[x]=np.stack(s.cor[x]);s.code[x]=np.stack(s.code[x])
        key=s.meta["struct"].values;s.groups=pd.Series(range(len(key))).groupby(key).indices;log(s.name,len(s.meta),"candidates")
    def costs(s,split,sel,reg):
        c=s.code[split] if sel is None else s.code[split][:,sel];out=np.zeros(len(c))
        for _,idx in s.groups.items():
            prog,ng=s.progs[idx[0]];surv=np.stack([(c[idx]>=g).mean(1) for g in range(ng+1)],1);out[idx]=cost(prog,surv,reg)
        return out
    def counts(s,split,sel):
        c=s.cor[split] if sel is None else s.cor[split][:,sel];b=BASE[split] if sel is None else BASE[split][sel]
        return (c&~b).sum(1),(b&~c).sum(1),c.shape[1]
def load(m):return dict(np.load(IN+f"probs_{m}.npz"))
def add_static(fam,P,m,R,pairs=True):
    fin={x:P[f"{R}|final|{x}"].astype(np.float32) for x in SPL};ex={(l,x):P[f"{R}|{l}|{x}"].astype(np.float32) for l in EXS for x in SPL}
    opts=[()]+[(g,) for g in EXS]+([(g,l) for g,l in itertools.combinations(EXS,2)] if pairs else [])
    for e in opts:
        prog,ng=static_program(R,e)
        for th in itertools.product(TAU,repeat=len(e)):
            cor={};code={}
            for x in SPL:
                pred=fin[x].argmax(-1);cd=np.full(len(pred),len(e),np.uint8)
                for j in range(len(e)-1,-1,-1):
                    p=ex[(e[j],x)];m_=H(p)<th[j];pred=np.where(m_,p.argmax(-1),pred);cd[m_]=j
                cor[x]=pred==Y[x];code[x]=cd
            fam.add(dict(model=m,kind="static",stages=str(R),comb="-",exit="-" if not e else ",".join(f"g{a}@{t}" for a,t in zip(e,th)),thr="-",struct=f"{m}|{R}|{e}"),prog,ng,cor,code)
def add_cascade(fam,P,m,stages,with_exit):
    fin={(R,x):P[f"{R}|final|{x}"].astype(np.float32) for R in stages for x in SPL}
    last=stages[-1];eopts=[None]+([(l,t) for l in (4,6,8) for t in TAU] if with_exit else [])
    for comb in ("last","ens"):
        for th in itertools.product(TAU,repeat=len(stages)-1):
            for eo in eopts:
                prog,ng=program(stages,eo[0] if eo else None);cor={};code={}
                for x in SPL:
                    n=len(Y[x]);acc=np.zeros((n,10),np.float32);pred=np.zeros(n,np.int64);cd=np.full(n,ng,np.uint8);alive=np.ones(n,bool)
                    for si,R in enumerate(stages):
                        isl=si==len(stages)-1
                        if isl and eo:
                            p=P[f"{R}|{eo[0]}|{x}"].astype(np.float32);q=(acc+p)/(si+1) if comb=="ens" else p
                            m_=alive&(H(q)<eo[1]);pred[m_]=q[m_].argmax(-1);cd[m_]=si;alive&=~m_
                        p=fin[(R,x)];acc=acc+p;q=acc/(si+1) if comb=="ens" else p
                        if isl:pred[alive]=q[alive].argmax(-1)
                        else:
                            m_=alive&(H(q)<th[si]);pred[m_]=q[m_].argmax(-1);cd[m_]=si;alive&=~m_
                    cor[x]=pred==Y[x];code[x]=cd
                fam.add(dict(model=m,kind="cascade",stages="-".join(map(str,stages)),comb=comb,thr=",".join(map(str,th)),exit="-" if not eo else f"g{eo[0]}@{eo[1]}",struct=f"{m}|{stages}|{eo[0] if eo else None}"),prog,ng,cor,code)
# ---------------- selection (identical rules to certified_selection.py)
from statistics import NormalDist
Z=lambda a:NormalDist().inv_cdf(1-a)
def lcb_z(g,w,n,dl):d=(g-w)/n;v=(g+w)/n-d*d;return d-Z(dl)*np.sqrt(v/n)
_LF={}
def lf(n):
    if n not in _LF:_LF[n]=np.concatenate([[0],np.cumsum(np.log(np.arange(1,n+1)))])
    return _LF[n]
def binom_cdf(k,n,p):
    if k<0:return 0.
    if k>=n:return 1.
    F=lf(n);i=np.arange(k+1);return float(np.exp(F[n]-F[i]-F[n-i]+i*math.log(p)+(n-i)*math.log1p(-p)).sum())
_CP={}
def cp(k,n,a,upper):
    key=(int(k),n,a,upper)
    if key in _CP:return _CP[key]
    k=int(k);lo,hi=1e-9,1-1e-9
    if upper:
        if k>=n:return 1.
        for _ in range(45):
            m=(lo+hi)/2
            if binom_cdf(k,n,m)>a:lo=m
            else:hi=m
        v=hi
    elif k==0:v=0.
    else:
        for _ in range(45):
            m=(lo+hi)/2
            if 1-binom_cdf(k-1,n,m)<a:lo=m
            else:hi=m
        v=lo
    _CP[key]=v;return v
def lcb_cp(g,w,n,dl):a=dl/2;return np.array([cp(x,n,a,False)-cp(y,n,a,True) for x,y in zip(np.atleast_1d(g),np.atleast_1d(w))])
def pareto_path(c,d):
    path=[];best=-9.
    for i in np.argsort(c,kind="stable"):
        if d[i]>best:best=d[i];path.append(i)
    return path[::-1]
def fst(path,g,w,n,kind,eps,dl):
    k=None
    for i in path:
        if (lcb_cp(g[i],w[i],n,dl).item() if kind=="cp" else lcb_z(g[i],w[i],n,dl))>=-eps:k=i
        else:break
    return k
def cheapest(ok,c):
    i=np.where(ok)[0];return i[np.argmin(c[i])] if len(i) else None
def select(fam,bs,cs,reg,eps,dl=.1,cache=None):
    cache={} if cache is None else cache;al=np.r_[bs,cs]
    if "n" not in cache:cache["n"]=(fam.counts("unused",al),fam.counts("unused",bs),fam.counts("unused",cs))
    (ga,wa,na),(gb,wb,nb),(gc,wc,nc)=cache["n"];k=("c",rname(reg))
    if k not in cache:cb=fam.costs("unused",bs,reg);cache[k]=(fam.costs("unused",al,reg),cb,pareto_path(cb,(gb-wb)/nb))
    ca,cb,path=cache[k]
    return {"naive":cheapest((ga-wa)/na>=-eps,ca),"z margin":cheapest(lcb_z(ga,wa,na,dl)>=-eps,ca),"Pareto FST exact (CP)":fst(path,gc,wc,nc,"cp",eps,dl)}
def describe(r):
    if r.kind=="static":return f"{r.model}@{r.stages}"+("" if r.exit=="-" else " "+r.exit)
    return f"{r.model} {r.stages} {r.comb} t={r.thr}"+("" if r.exit=="-" else " "+r.exit)
# ---------------- build families
t0=time.time();FAMS={}
if MODEL:
    P=load(MODEL);RS=sorted({int(k.split("|")[0]) for k in P})
    fs=Fam(f"{MODEL} static (best single resolution + exits)")
    for R in RS:add_static(fs,P,MODEL,R)
    fs.done();FAMS["static"]=fs
    fc=Fam(f"{MODEL} cascade")
    for k in (2,3):
        for st in itertools.combinations(RS,k):
            if k==3 or True:add_cascade(fc,P,MODEL,list(st),with_exit=(k==2))
    for R in RS:add_static(fc,P,MODEL,R,pairs=False)       # cascade family also contains single-stage designs, so it can never do worse
    fc.done();FAMS["cascade"]=fc
for spec in STATIC_MODELS:
    m,R=spec.split(":");f=Fam(f"{m} static + exits");add_static(f,load(m),m,int(R));f.done();FAMS[m]=f
log("built",{k:len(v.meta) for k,v in FAMS.items()},f"{time.time()-t0:.0f}s")
# accuracy of every single resolution, for the record
acc_rows=[dict(model=MODEL,res=R,**{f"acc_{x}":100*(P[f"{R}|final|{x}"].argmax(-1)==Y[x]).mean() for x in SPL}) for R in RS] if MODEL else []
for spec in STATIC_MODELS:
    m,R=spec.split(":");Q=load(m);acc_rows.append(dict(model=m,res=int(R),**{f"acc_{x}":100*(Q[f"{R}|final|{x}"].argmax(-1)==Y[x]).mean() for x in SPL}))
pd.DataFrame(acc_rows).to_csv(OUT+"res_accuracy.csv",index=False);print(pd.DataFrame(acc_rows).round(2).to_string(index=False))
EPS=(.0025,.005,.01)
# ---------------- repeated resplits of the unused pool (test untouched)
if REPEATS:
    rows=[];rng=np.random.default_rng(11)
    for rep in range(REPEATS):
        p=rng.permutation(25000);bs,cs,rs=p[:8000],p[8000:20000],p[20000:]
        for fn,fam in FAMS.items():
            gr,wr,nr=fam.counts("unused",rs);gp,wp,np_=fam.counts("unused",None)
            cache={}
            for reg in REG:
                cr=fam.costs("unused",rs,reg)
                for eps in EPS:
                    for rule,i in select(fam,bs,cs,reg,eps,cache=cache).items():
                        rows.append(dict(rep=rep,family=fn,reg=rname(reg),eps=eps*100,rule=rule,found=i is not None,saved=0. if i is None else 100*(1-cr[i]/B0COST[rname(reg)]),
                                         diff=0. if i is None else 100*(gr[i]-wr[i])/nr,over_pool=False if i is None else (gp[i]-wp[i])/np_<-eps))
        if rep%10==0:log("repeat",rep,f"{time.time()-t0:.0f}s")
    R_=pd.DataFrame(rows);R_.to_csv(OUT+"repeats_raw.csv.gz",index=False)
    S=R_.groupby(["family","reg","eps","rule"]).agg(saved=("saved","mean"),saved_sd=("saved","std"),diff=("diff","mean"),over_pool_pct=("over_pool",lambda x:100*x.mean()),found_pct=("found",lambda x:100*x.mean())).reset_index()
    S.to_csv(OUT+"repeats.csv",index=False);print(S[S.rule=="Pareto FST exact (CP)"].round(2).to_string(index=False))
# ---------------- main selection on one fixed split
perm=np.random.default_rng(2026).permutation(25000);bs,cs=perm[:10000],perm[10000:];rows=[]
for fn,fam in FAMS.items():
    al=perm;gs,ws,ns=fam.counts("unused",al)
    if REPORT:gt,wt,nt=fam.counts("test",None)
    cache={}
    for reg in REG:
        csel=fam.costs("unused",al,reg);ctest=fam.costs("test",None,reg) if REPORT else None
        for eps in EPS:
            for rule,i in select(fam,bs,cs,reg,eps,cache=cache).items():
                row=dict(family=fn,reg=rname(reg),eps=eps*100,rule=rule,design="none found" if i is None else describe(fam.meta.iloc[i]))
                if i is not None:
                    row.update(saved_select=100*(1-csel[i]/B0COST[rname(reg)]),diff_select=100*(gs[i]-ws[i])/ns)
                    if REPORT:
                        d=(gt[i]-wt[i])/nt;row.update(saved_test=100*(1-ctest[i]/B0COST[rname(reg)]),diff_test=100*d,se=100*math.sqrt(((gt[i]+wt[i])/nt-d*d)/nt),within=bool(d>=-eps),
                                                     stage_mix=" ".join(f"{(fam.code['test'][i]==g).mean()*100:.0f}" for g in range(fam.progs[i][1]+1)))
                rows.append(row)
    log("main",fn,f"{time.time()-t0:.0f}s")
M=pd.DataFrame(rows);M.to_csv(OUT+("selection_test.csv" if REPORT else "selection.csv"),index=False)
print(M[M.rule=="Pareto FST exact (CP)"].round(2).to_string(index=False))
log("DONE" if REPORT else "DONE, test set not used",f"{time.time()-t0:.0f}s")
