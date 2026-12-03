"""Continuous output-vector transformer, with deterministic discrete decoding.

Categorical fields use ordinal index regression, which imposes an arbitrary
ordering and makes this an imperfect baseline. FDTD is not used.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,random,time,re,ast
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import parallel_transformer_experiment as base

P=Path(__file__).resolve().parent
DEVICE=base.device
torch.set_num_threads(4)
global_scale=torch.tensor([len(x)-1 for x in base.categories],dtype=torch.float32,device=DEVICE)
cell_scale=torch.tensor([len(base.shapes)-1,len(base.dims)-1,len(base.dims)-1],dtype=torch.float32,device=DEVICE)

class OriginalSizeBlock(nn.Module):
    """Same per-head projection dimensions and shared MLP as MetaGPT.py.

    Attention is deliberately non-causal, as all output slots are predicted
    together. The original variance normalization is retained.
    """
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(55,660);self.k=nn.Linear(55,660);self.v=nn.Linear(55,660)
        self.proj=nn.Linear(660,55);self.ff=nn.Linear(55,55);self.drop=nn.Dropout(.1)
    @staticmethod
    def norm(x):
        return (x-x.mean(dim=-1,keepdim=True))/torch.sqrt(x.var(dim=-1,keepdim=True))
    def forward(self,x):
        y=self.norm(x);b,n,_=y.shape
        q=self.q(y).view(b,n,12,55).transpose(1,2)
        k=self.k(y).view(b,n,12,55).transpose(1,2)
        v=self.v(y).view(b,n,12,55).transpose(1,2)
        weights=torch.softmax((q@k.transpose(-2,-1))/(55**.5),dim=-1)
        y=(self.drop(weights)@v).transpose(1,2).contiguous().view(b,n,660)
        x=x+self.proj(y)
        y=self.norm(x);return x+self.ff(nn.functional.gelu(self.ff(y)))

class ContinuousModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Parameter(torch.randn(17,5)*0.02)
        self.net=nn.ModuleList([OriginalSizeBlock() for _ in range(12)])
        self.global_head=nn.Linear(55,8)
        self.cell_head=nn.Linear(55,3)
    def forward(self,s):
        h=torch.cat([self.query[None].expand(s.size(0),-1,-1),s[:,None,:].expand(-1,17,-1)],dim=-1)
        for block in self.net:h=block(h)
        h=OriginalSizeBlock.norm(h)
        return torch.sigmoid(self.global_head(h[:,0])),torch.sigmoid(self.cell_head(h[:,1:]))

def loss_for(output,g,c):
    pred_g,pred_c=output
    target_g=g.float()/global_scale
    mask=c.ne(-100)
    target_c=c.clamp(min=0).float()/cell_scale
    se_g=(pred_g-target_g).square()
    se_c=(pred_c-target_c).square()*mask
    return se_g.sum()+se_c.sum(),se_g.numel()+int(mask.sum())

def run(seed):
    random.seed(seed);torch.manual_seed(seed)
    model=ContinuousModel().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.1)
    datasets={k:base.Data(k) for k in ('train','validation')}
    history=[];best=float('inf');start=time.time()
    def epoch(kind):
        training=kind=='train';model.train(training);total=0.;count=0
        for x,g,c in DataLoader(datasets[kind],batch_size=32,shuffle=training):
            x,g,c=x.to(DEVICE),g.to(DEVICE),c.to(DEVICE)
            with torch.set_grad_enabled(training):
                loss,n=loss_for(model(x),g,c)
                if training:opt.zero_grad(set_to_none=True);(loss/n).backward();opt.step()
            total+=loss.item();count+=n
        return total/count
    for e in range(90):
        train=epoch('train');val=epoch('validation');history.append({'epoch':e+1,'train':train,'validation':val})
        if val<best:
            best=val;torch.save({'model':model.state_dict(),'seed':seed,'best_epoch':e+1},P/f'continuous_original_size_seed{seed}.pt')
        print(f'continuous seed {seed} epoch {e+1}/90 validation {val:.5f}',flush=True)
    result={'seed':seed,'parameter_count':sum(p.numel() for p in model.parameters()),'seconds':time.time()-start,'epochs':90,'blocks':12,'heads':12,'head_dimension':55,'token_embedding':5,'spectral_dimension':50,'weight_decay':.1,'history':history,'loss':'mean squared error over normalized active fields; categorical fields encoded as ordinal indices','limits':['Unconditioned grammar pretraining not performed; original fine-tuning uses a pretrained checkpoint.','Uses the revision composition holdout split, not original random split.','Parallel non-causal attention and continuous-output heads differ from original architecture.','One deterministic output per spectrum; no distribution or spectral score.','Ordinal category regression imposes arbitrary ordering on nominal materials and shapes.','Rounding, hard masks and the dataset discretization enforce valid categorical ranges.']}
    (P/f'continuous_original_size_training_seed{seed}.json').write_text(json.dumps(result,indent=2),encoding='utf8')

def generate(seed,split):
    model=ContinuousModel().to(DEVICE)
    ck=torch.load(P/f'continuous_original_size_seed{seed}.pt',map_location=DEVICE,weights_only=False)
    model.load_state_dict(ck['model']);model.eval();results=[]
    for row in [r for r in base.rows if r['split']==split][:25]:
        idx=int(row['dataset_index_zero_based']);x=base.spectra[idx].to(DEVICE).unsqueeze(0)
        with torch.no_grad():g,c=model(x)
        gi=(g[0]*global_scale).round().long().cpu().tolist()
        ci=(c[0]*cell_scale).round().long().cpu().numpy()
        s=base.decode(gi,ci);stack,_,grid=s.split('|')
        held=stack.split('/')[-1].startswith('Au.') and any(t.startswith('X.') for t in grid.removesuffix('<end>').replace(';','_').split('_'))
        results.append({'seed':seed,'target_split':split,'target_index':idx,'metastring':s,'au_cross':int(held)})
    return results

if __name__=='__main__':
    for seed in (42,):run(seed)
    result=[x for seed in (42,) for split in ('validation','composition_validation') for x in generate(seed,split)]
    with (P/'continuous_original_size_generated.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    tree=ast.parse((P/'generate_pilot_candidates.py').read_text(encoding='utf8'))
    ns={'re':re};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate'],type_ignores=[]),str(P/'generate_pilot_candidates.py'),'exec'),ns)
    invalid=[r for r in result if not ns['validate'](r['metastring'])]
    if invalid:raise ValueError(f'{len(invalid)} decoded structures failed validation')
    metrics={}
    for seed in (42,):
        for split in ('validation','composition_validation'):
            group=[r for r in result if r['seed']==seed and r['target_split']==split]
            metrics[f'{seed}/{split}']={'targets':len(group),'valid':len(group),'unique_strings':len({r['metastring'] for r in group}),'au_cross':sum(r['au_cross'] for r in group)}
    (P/'continuous_original_size_summary.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    for seed in (42,):
        h=json.loads((P/f'continuous_original_size_training_seed{seed}.json').read_text())['history']
        axs[0].plot([x['epoch'] for x in h],[x['validation'] for x in h],label=f'Seed {seed}')
    axs[0].set(xlabel='Epoch',ylabel='Normalized field MSE',title='Continuous vector: validation loss');axs[0].legend(frameon=False)
    for j,split in enumerate(('validation','composition_validation')):
        values=[metrics[f'{s}/{split}']['au_cross']/25*100 for s in (42,)]
        axs[1].bar(j,np.mean(values),color=['#75a4d4','#305d96'][j]);axs[1].scatter([j],values,color='black',zorder=3)
    axs[1].set_xticks([0,1],['Ordinary','Composition']);axs[1].set_ylim(0,105)
    axs[1].set(ylabel='Au + cross in deterministic output (%)',title='One output per target; 25 targets')
    fig.suptitle('Exploratory continuous-vector baseline; no FDTD',fontsize=12)
    fig.text(.5,.01,'Nominal categories are ordinal-coded and rounded; shape and lattice masks enforce valid discrete structures.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(P/'continuous_original_size_pilot.png',dpi=180);fig.savefig(P/'continuous_original_size_pilot.pdf');plt.close(fig)
    print(json.dumps(metrics,indent=2),flush=True)
