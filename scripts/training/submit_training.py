# %%
import re
import numpy as np
import itertools
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(42)
from tqdm import tqdm
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
C.add_src_to_path()
from MetaGPT import MetaGPTv3
from MetaGPT import MetaGPTDataset
import train
from datetime import datetime
now = datetime.now()
import lightning as L
from lightning.fabric.utilities import AttributeDict
import os
from aim import Run
run = Run()


torch.set_float32_matmul_precision('medium')

# %%
vocab=torch.load(str(C.VOCAB),weights_only=False)
input_x=torch.load(str(C.PRETRAIN/'input_x.pt'),weights_only=False)
dataset=MetaGPTDataset(input_x[:,:-1],input_x[:,1:])
train_set,val_set=torch.utils.data.random_split(dataset,[800000,200000])
train_dataloader=DataLoader(train_set, batch_size=64, shuffle=True)
val_dataloader=DataLoader(val_set, batch_size=128, shuffle=True)

# %%
blocks=12
number_of_attention_heads=12
token_embedding_dim=5
spectral_embedding_dim=50
vocab_size=len(vocab)
context_size=70
model=MetaGPTv3(blocks,number_of_attention_heads,token_embedding_dim,spectral_embedding_dim,vocab_size,context_size)
model.to('cuda')
model.train()


learning_rate=0.0003
weight_decay=0.1
epochs=30

run["hparams"] = {
    "learning_rate": learning_rate,
    "weight_decay": weight_decay,
    "epochs":epochs}

optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)

# %%
fabric=L.Fabric(accelerator='cuda',devices=4,strategy="ddp_find_unused_parameters_true")
fabric.launch()
model,optimizer=fabric.setup(model,optimizer)

train_dataloader_fabric=fabric.setup_dataloaders(train_dataloader)
val_dataloader_fabric=fabric.setup_dataloaders(val_dataloader)

# %%
formatted_date_time = now.strftime("%Y_%m_%d_%H_%M_%S")
save_path=str(C.OUTPUTS)+"/trainings/"+formatted_date_time
if not os.path.exists(save_path):
    os.makedirs(save_path)

train_loss_history=[]
val_loss_history=[]

for epoch in tqdm(range(epochs)):
    temp_train=[]
    temp_val=[]

    for batch_idx, (input,target) in enumerate(train_dataloader_fabric):
        spectrum=torch.zeros(input.size()[0],input.size()[1],50)
        loss=train.run_model_training_fabric(model,optimizer,input,spectrum,target,vocab,fabric)
        loss_avg = fabric.all_gather(loss).mean()
        temp_train.append(loss_avg.detach().cpu())

    for batch_idx, (input,target) in enumerate(val_dataloader_fabric):
        spectrum=torch.zeros(input.size()[0],input.size()[1],50)
        val_loss=train.run_model_validation_fabric(model,optimizer,input,spectrum,target,vocab)
        val_loss_avg = fabric.all_gather(val_loss).mean()
        temp_val.append(val_loss_avg.detach().cpu())

    train_epoch_mean=torch.mean(torch.tensor(temp_train))
    val_epoch_mean=torch.mean(torch.tensor(temp_val))
    run.track(train_epoch_mean, name='train_loss', step=epoch)
    run.track(val_epoch_mean,name='val_loss',step=epoch)
    train_loss_history.append(train_epoch_mean)
    val_loss_history.append(val_epoch_mean)
    state={"model":model,"optimizer":optimizer}
    state=AttributeDict(model=model,optimizer=optimizer)
    fabric.save(save_path+"/checkpoint.ckpt",state)
    #torch.save(model,save_path+'\\model_'+str(epoch)+'.pt')

torch.save(train_loss_history,save_path+'/train_history.pt')
torch.save(val_loss_history,save_path+'/val_history.pt')