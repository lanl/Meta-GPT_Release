"""Parallel categorical transformer pilot, matched to existing validation split.

No EM solver is used. Slots are decoded in parallel with hard constraints,
and all spectral-accuracy claims require separate FDTD validation.
"""
from pathlib import Path
import csv, json, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
rows=list(csv.DictReader((C.BENCHMARK/'benchmark_splits.csv').open(encoding='utf8',newline='')))
spectra=torch.load(C.DATA/'master_absorption.pt',map_location='cpu',weights_only=False)[:,::16].float()
M=['Al','Au','Cr','Cu','Ag','Ti']; D=['AlN','Al2O3','SiO2','Si3N4','Si','TiO2']
categories=[M,D,[f'{i}nm' for i in range(40,251,10)],M,[f'{i}nm' for i in range(20,71,5)],['1','2','3','4'],['1','2','3','4'],[f'{i}nm' for i in range(200,601,50)]]
shapes=['EMPTY','C','S','H','L','X']; dims=[str(i) for i in range(10,91,5)]
index=[{v:i for i,v in enumerate(a)} for a in categories]

def encode(r):
    t=json.loads(r['parameter_tokens_json'])
    g=[t[0],t[2],t[3],t[4],t[5],t[6],t[7],t[8]]
    global_y=torch.tensor([d[v] for d,v in zip(index,g)])
    n,m=int(t[6]),int(t[7]); cell=torch.full((16,3),-100,dtype=torch.long)
    for a in range(n):
        for b in range(m):
            shape,x,y=t[9+3*(a*m+b):12+3*(a*m+b)]
            k=a*4+b;cell[k,0]=shapes.index(shape)
            if shape!='EMPTY': cell[k,1]=dims.index(x)
            if shape in ('L','X'): cell[k,2]=dims.index(y)
    return global_y,cell

class Data(Dataset):
    def __init__(self,split):
        self.data=[]
        for r in rows:
            if r['split']==split:
                a,b=encode(r);self.data.append((spectra[int(r['dataset_index_zero_based'])],a,b))
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]

class ParallelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Parameter(torch.randn(17,128)*0.02)
        self.spec=nn.Linear(50,128)
        layer=nn.TransformerEncoderLayer(128,4,256,dropout=.1,batch_first=True,norm_first=True)
        self.net=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.global_heads=nn.ModuleList(nn.Linear(128,len(c)) for c in categories)
        self.cell_heads=nn.ModuleList([nn.Linear(128,len(shapes)),nn.Linear(128,len(dims)),nn.Linear(128,len(dims))])
    def forward(self,s):
        h=self.net(self.query[None]+self.spec(s)[:,None])
        return [head(h[:,0]) for head in self.global_heads],[head(h[:,1:]) for head in self.cell_heads]

def loss_for(out,g,c):
    gl,cl=out; loss=0.;count=0
    for i,x in enumerate(gl):loss+=nn.functional.cross_entropy(x,g[:,i],reduction='sum');count+=g.size(0)
    for i,x in enumerate(cl):
        y=c[:,:,i]; mask=y.ne(-100)
        if mask.any():loss+=nn.functional.cross_entropy(x[mask],y[mask],reduction='sum');count+=int(mask.sum())
    return loss,count

def decode(g,c):
    v=[cats[int(x)] for cats,x in zip(categories,g)]
    n,m=int(v[5]),int(v[6]);grid=[]
    for i in range(n):
        row=[]
        for j in range(m):
            shape=shapes[int(c[i*4+j,0])];x=dims[int(c[i*4+j,1])];y=dims[int(c[i*4+j,2])]
            row.append('()' if shape=='EMPTY' else '.'.join([shape,x]+([y] if shape in ('X','L') else [])))
        grid.append('_'.join(row))
    return f'<start>{v[0]}.Inf/{v[1]}.{v[2]}/{v[3]}.{v[4]}|{n}&{m}.{v[7]}|'+ ';'.join(grid)+'<end>'

def run(seed):
    random.seed(seed);torch.manual_seed(seed)
    model=ParallelModel().to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001)
    datasets={k:Data(k) for k in ('train','validation')}; history=[];best=float('inf');start=time.time()
    def epoch(kind):
        train=kind=='train';model.train(train); total=0.;count=0
        for x,g,c in DataLoader(datasets[kind],batch_size=32,shuffle=train):
            x,g,c=x.to(device),g.to(device),c.to(device)
            with torch.set_grad_enabled(train):
                loss,n=loss_for(model(x),g,c)
                if train:opt.zero_grad(set_to_none=True);(loss/n).backward();opt.step()
            total+=loss.item();count+=n
        return total/count
    for e in range(20):
        tr=epoch('train');val=epoch('validation');history.append({'epoch':e+1,'train':tr,'validation':val})
        if val<best:
            best=val;torch.save({'model':model.state_dict(),'seed':seed,'best_epoch':e+1},P/f'parallel_seed{seed}.pt')
        print(f'seed {seed} epoch {e+1}/20 validation {val:.4f}',flush=True)
    report={'seed':seed,'device':device,'epochs':20,'parameter_count':sum(p.numel() for p in model.parameters()),'seconds':time.time()-start,'history':history,'loss':'mean cross entropy over active categorical fields; not comparable to autoregressive per-token loss','sample_semantics':'independent categorical slot sampling with row/column and shape-based hard masks; not joint sampling'}
    (P/f'parallel_training_seed{seed}.json').write_text(json.dumps(report,indent=2),encoding='utf8')

def generate(seed,split):
    model=ParallelModel().to(device);ck=torch.load(P/f'parallel_seed{seed}.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
    torch.manual_seed(20261103);out=[]
    targets=[r for r in rows if r['split']==split][:25]
    for target in targets:
        idx=int(target['dataset_index_zero_based']);x=spectra[idx].to(device).unsqueeze(0).expand(8,-1)
        with torch.no_grad():
            gl,cl=model(x)
            gs=torch.stack([torch.multinomial(torch.softmax(v,dim=-1),1).squeeze(-1) for v in gl],dim=1)
            cs=torch.stack([torch.multinomial(torch.softmax(v,dim=-1).reshape(-1,v.size(-1)),1).reshape(8,16) for v in cl],dim=-1)
        for j in range(8):
            s=decode(gs[j].cpu().tolist(),cs[j].cpu().numpy());stack,_,grid=s.split('|')
            heldout=stack.split('/')[-1].startswith('Au.') and any(c.startswith('X.') for c in grid.removesuffix('<end>').replace(';','_').split('_'))
            out.append({'seed':seed,'target_split':split,'target_index':idx,'sample':j,'metastring':s,'valid_by_construction':1,'au_cross':int(heldout)})
    return out

if __name__=='__main__':
    for seed in (42,43,44):run(seed)
    generated=[r for seed in (42,43,44) for split in ('validation','composition_validation') for r in generate(seed,split)]
    with (P/'parallel_generated_candidates.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(generated[0]));w.writeheader();w.writerows(generated)
    # Compute plots from target-level counts; sampling constraints differ.
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    for seed in (42,43,44):
        h=json.loads((P/f'parallel_training_seed{seed}.json').read_text())['history']
        ax[0].plot([x['epoch'] for x in h],[x['validation'] for x in h],label=f'Seed {seed}')
    ax[0].set(xlabel='Training epoch',ylabel='Validation loss per active field',title='Parallel model: validation loss')
    ax[0].legend(frameon=False)
    modes=['METASTRINGS AR','Parameter AR','Parallel slots']; colors=['#3266a8','#bf7b32','#4d8b67']
    for i,mode in enumerate(('metastring','parameter','parallel')):
        points=[]
        for seed in (42,43,44):
            if mode=='parallel':
                v=[r for r in generated if r['seed']==seed and r['target_split']=='composition_validation'];rate=sum(r['valid_by_construction'] for r in v)/len(v)
            else:
                suffix='' if seed==42 else f'_seed{seed}'
                s=json.loads((P/f'pilot_generation_summary{suffix}.json').read_text()); rate=s['results'][mode]['syntactically_valid']/200
            points.append(rate)
        ax[1].bar(i,np.mean(points),color=colors[i],alpha=.7);ax[1].scatter([i]*3,points,color='black',zorder=3)
    ax[1].set_xticks(range(3),modes,rotation=12,ha='right');ax[1].set_ylim(0,1.05)
    ax[1].set(ylabel='Fraction passing syntax/range rules',title='Composition validation: 25 targets × 8 samples')
    fig.suptitle('Exploratory comparison — parallel decoder uses hard constraints',fontsize=12)
    fig.tight_layout();fig.savefig(P/'parallel_experiment_overview.png',dpi=180);plt.close(fig)
    print('Generated candidates and overview plot saved',flush=True)
