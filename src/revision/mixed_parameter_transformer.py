"""Parallel mixed categorical/continuous vector baseline, no FDTD.

Nominal materials, lattice counts and shape classes are categorical one-hot
targets trained with cross entropy. Dimensions, thicknesses and period are
normalized continuous regression targets; outputs snap to the dataset grid.
Sampling discrete heads is independent conditional on the shared spectrum.
"""
from pathlib import Path
from collections import Counter
import ast,csv,json,random,re,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import parallel_transformer_experiment as base
from continuous_vector_pilot import OriginalSizeBlock

P=Path(__file__).resolve().parent
device=base.device
SEED=42
torch.set_num_threads(4)
torch.manual_seed(SEED);random.seed(SEED)
CAT_IDX=[0,1,3,5,6]
NUM_IDX=[2,4,7]
NUM_DENOM=torch.tensor([len(base.categories[i])-1 for i in NUM_IDX],dtype=torch.float32,device=device)
shape_count=len(base.shapes)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Parameter(torch.randn(17,5)*0.02)
        self.net=nn.ModuleList([OriginalSizeBlock() for _ in range(12)])
        self.cat_heads=nn.ModuleList(nn.Linear(55,len(base.categories[i])) for i in CAT_IDX)
        self.numeric_head=nn.Linear(55,3)
        self.shape_head=nn.Linear(55,shape_count)
        self.cell_dimension_head=nn.Linear(55,2)
    def forward(self,s):
        h=torch.cat([self.query[None].expand(s.size(0),-1,-1),s[:,None,:].expand(-1,17,-1)],dim=-1)
        for block in self.net:h=block(h)
        h=OriginalSizeBlock.norm(h)
        return [head(h[:,0]) for head in self.cat_heads],torch.sigmoid(self.numeric_head(h[:,0])),self.shape_head(h[:,1:]),torch.sigmoid(self.cell_dimension_head(h[:,1:]))

def compute_loss(output,glob,cells):
    cats,nums,shape,dimensions=output
    total=glob.new_zeros((),dtype=torch.float32);n=0
    for j,idx in enumerate(CAT_IDX):
        total+=nn.functional.cross_entropy(cats[j],glob[:,idx],reduction='sum');n+=glob.size(0)
    numtarget=glob[:,NUM_IDX].float()/NUM_DENOM
    total+=(nums-numtarget).square().sum();n+=numtarget.numel()
    y=cells[:,:,0];mask=y.ne(-100)
    if mask.any():total+=nn.functional.cross_entropy(shape[mask],y[mask],reduction='sum');n+=int(mask.sum())
    dt=cells[:,:,1:];valid=dt.ne(-100);norm=dt.clamp(min=0).float()/16
    total+=((dimensions-norm).square()*valid).sum();n+=int(valid.sum())
    return total,n

def decode(gl,cell_shape,dim):
    g=[0]*8
    cats,nums=gl
    for j,i in enumerate(CAT_IDX):g[i]=int(cats[j])
    for j,i in enumerate(NUM_IDX):g[i]=int(round(float(nums[j])*(len(base.categories[i])-1)))
    cell=np.zeros((16,3),dtype=int);cell[:,0]=cell_shape
    cell[:,1:]=np.rint(dim*16).astype(int)
    return base.decode(g,cell)

def validate_extracted():
    source=P/'generate_pilot_candidates.py';tree=ast.parse(source.read_text(encoding='utf8'))
    ns={'re':re};exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='validate'],type_ignores=[]),str(source),'exec'),ns)
    return ns['validate']

def train():
    model=Model().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.1)
    datasets={s:base.Data(s) for s in ('train','validation')};best=float('inf');history=[];start=time.time()
    def epoch(split):
        is_train=split=='train';model.train(is_train);total=0.;count=0
        for x,g,c in DataLoader(datasets[split],batch_size=32,shuffle=is_train):
            x,g,c=x.to(device),g.to(device),c.to(device)
            with torch.set_grad_enabled(is_train):
                loss,n=compute_loss(model(x),g,c)
                if is_train:opt.zero_grad(set_to_none=True);(loss/n).backward();opt.step()
            total+=loss.item();count+=n
        return total/count
    for i in range(90):
        tr=epoch('train');val=epoch('validation');history.append({'epoch':i+1,'train':tr,'validation':val})
        if val<best:
            best=val;torch.save({'model':model.state_dict(),'best_epoch':i+1,'seed':SEED},P/'mixed_parallel_seed42.pt')
        (P/'mixed_parallel_training_seed42.json').write_text(json.dumps({'history':history,'best':best,'parameter_count':sum(p.numel() for p in model.parameters()),'elapsed_seconds':time.time()-start,'loss':'sum categorical cross entropy plus squared error on normalized numeric fields, divided by active field count','architecture':'12 blocks, 12 attention heads of dimension 55; 5-dimensional learned slot plus 50 spectral features, bidirectional attention','initialization':'from scratch; no structural pretraining','limitations':['Single seed; loss scale differs from autoregressive loss.','Independent categorical samples conditional on the shared spectrum.','No FDTD evaluation or full geometric validation.']},indent=2),encoding='utf8')
        print(f'mixed seed {SEED} epoch {i+1}/90 validation {val:.6f}',flush=True)
    return model

def generate():
    model=Model().to(device);checkpoint=torch.load(P/'mixed_parallel_seed42.pt',map_location=device,weights_only=False);model.load_state_dict(checkpoint['model']);model.eval()
    validate=validate_extracted();results=[];torch.manual_seed(20261103)
    for split in ('validation','composition_validation'):
        targets=[r for r in base.rows if r['split']==split][:25]
        for row in targets:
            tid=int(row['dataset_index_zero_based']);x=base.spectra[tid].to(device).unsqueeze(0).expand(8,-1)
            with torch.no_grad():
                cats,nums,shape,dim=model(x)
                c=torch.stack([torch.multinomial(torch.softmax(z,dim=-1),1).squeeze(-1) for z in cats],dim=1)
                sh=torch.multinomial(torch.softmax(shape,dim=-1).reshape(-1,shape_count),1).reshape(8,16)
            for i in range(8):
                s=decode((c[i].cpu().tolist(),nums[i].cpu().tolist()),sh[i].cpu().numpy(),dim[i].cpu().numpy())
                if not validate(s): raise RuntimeError('Generated invalid string: '+s)
                results.append({'model':'mixed_parallel','seed':SEED,'target_split':split,'target_index':tid,'sample':i,'metastring':s,'valid_syntax':1})
    with (P/'mixed_parallel_generated.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    summary={}
    for split in ('validation','composition_validation'):
        v=[r for r in results if r['target_split']==split]
        cnt=Counter(r['metastring'].split('|')[0].split('/')[-1].split('.')[0] for r in v)
        shapes=Counter(x.split('.')[0] for r in v for x in r['metastring'].split('|')[-1].removesuffix('<end>').replace(';','_').split('_'))
        summary[split]={'attempts':len(v),'unique_structures':len({r['metastring'] for r in v}),'metals':dict(cnt),'cells':dict(shapes)}
    (P/'mixed_parallel_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    plot(summary)

def plot(summary):
    h=json.loads((P/'mixed_parallel_training_seed42.json').read_text())['history'];metals=base.M
    fig,axs=plt.subplots(1,2,figsize=(11,4.4))
    axs[0].plot([a['epoch'] for a in h],[a['train'] for a in h],label='Training')
    axs[0].plot([a['epoch'] for a in h],[a['validation'] for a in h],label='Validation')
    axs[0].set(xlabel='Epoch',ylabel='Combined loss per active field',title='Mixed-output model training');axs[0].legend(frameon=False)
    for j,split in enumerate(('validation','composition_validation')):
        cnt=summary[split]['metals'];axs[1].bar(np.arange(6)+(j-.5)*.36,[cnt.get(m,0) for m in metals],width=.34,label=split.replace('_',' '))
    axs[1].set_xticks(range(6),metals);axs[1].set(xlabel='Patterned-layer metal',ylabel='Generated candidates',title='Sampled metals, 200 attempts per group');axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle('One-hot categorical + continuous-parameter transformer: exploratory pilot')
    fig.text(.5,.01,'One seed; independently sampled categorical outputs; geometry constrained by decoding. No FDTD evaluation.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(P/'mixed_parallel_results.png',dpi=180);fig.savefig(P/'mixed_parallel_results.pdf');plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    train();generate()
