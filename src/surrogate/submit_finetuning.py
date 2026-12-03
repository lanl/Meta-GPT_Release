# %%
import re
import numpy as np
import itertools
# import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(42)
from tqdm import tqdm
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/surrogate/train.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
C.add_src_to_path()
from MetaGPT import MetaGPTv3
from MetaGPT import MetaGPTDataset_Finetuning
from MetaGPT import MetaGPTTokenizer
import train
from datetime import datetime
now = datetime.now()
import lightning as L
from lightning.fabric.utilities import AttributeDict
import os
# from aim import Run
import h5py
# run = Run()
import matplotlib
matplotlib.use('pdf')  # Built-in PDF backend, no extra install needed
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
torch.set_float32_matmul_precision('medium')


# %%

vocab=torch.load(str(C.UNAVAILABLE)+"/data/String_Dataset_Absorber_Only_2025_07_13 21_47_48/vocab.pt"  # not distributed
           ,weights_only=False)
input_x=torch.load(str(C.DATA/'master_strings.pt'), weights_only=False)
input_x_temp=torch.zeros(len(input_x),70)
input_x_temp[:]=vocab["<pad>"]

tokenizer=MetaGPTTokenizer(vocab)
for i in tqdm(range(len(input_x))):
    input_x[i]=input_x[i].replace('Si3N4', 'SiN')
    temp_tokens=tokenizer.encode(input_x[i])
    input_x_temp[i,0:len(temp_tokens)]=torch.tensor(temp_tokens)
input_x=input_x_temp

# %%
# with h5py.File(<not distributed>+'/data/Finetuning Datasets Cu/Finetuning_Cu.h5', 'r') as f:
#     spectrum=f['compressed_data'][...]
#     test_string=f['metamolecule'][...]
#     print(f.keys())

spectrum=torch.load(str(C.DATA/'master_absorption.pt'),weights_only=False)[:,::4].float()
# spectrum=torch.from_numpy(spectrum).to(torch.float32)
# dataset=MetaGPTDataset_Finetuning(input_x[:,:-1],input_x[:,1:],spectrum)
dataset = MetaGPTDataset_Finetuning(input_x, input_x, spectrum)
# train_set,val_set=torch.utils.data.random_split(dataset,[9000,1000])
N = len(dataset)
train_N = int(0.9 * N)
val_N = N - train_N
train_set, val_set = torch.utils.data.random_split(dataset, [train_N, val_N])
train_dataloader=DataLoader(train_set, batch_size=64, shuffle=True)
val_dataloader=DataLoader(val_set, batch_size=64, shuffle=True)

# %%
learning_rate=0.0003
weight_decay=0.001
epochs=60

# run["hparams"] = {
#     "learning_rate": learning_rate,
#     "weight_decay": weight_decay,
#     "epochs":epochs}

blocks = 8
number_of_attention_heads = 8
token_embedding_dim = 128
spectral_embedding_dim=200
vocab_size=len(vocab)
context_size=70

model=MetaGPTv3(blocks,number_of_attention_heads,token_embedding_dim,spectral_embedding_dim,vocab_size,context_size)
# checkpoint = torch.load('<path to pretrained checkpoint.ckpt>', 
#                         map_location="cuda:0")
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,weight_decay=weight_decay) 

# %%
# fabric=L.Fabric(accelerator='cuda',devices=1,strategy="ddp_find_unused_parameters_true")
fabric = L.Fabric(accelerator="cuda", devices=1, precision="16-mixed")
# fabric.launch()
model,optimizer=fabric.setup(model,optimizer)
print("CUDA available:", torch.cuda.is_available())
print("Model device:", next(model.parameters()).device)
train_dataloader_fabric=fabric.setup_dataloaders(train_dataloader)
val_dataloader_fabric=fabric.setup_dataloaders(val_dataloader)



# %%
# Setup save path (only rank 0 creates directory)
if fabric.local_rank == 0:
    now = datetime.now()
    formatted_date_time = now.strftime("%Y_%m_%d_%H_%M_%S")
    save_path = os.path.join(str(C.OUTPUTS), "finetuning", formatted_date_time)
    os.makedirs(save_path, exist_ok=True)
else:
    save_path = None

# Broadcast save_path to all ranks
save_path = fabric.broadcast(save_path)

# History
train_loss_history = []
val_loss_history = []
# best_val=np.inf
best_val = float("inf")

# Training loop
for epoch in tqdm(range(epochs)):


    # if epoch == 30:
    #     for param_group in optimizer.param_groups:
    #         param_group["lr"] *= 0.3
    #     print(f"Reduced learning rate to {optimizer.param_groups[0]['lr']}")

    train_losses = []
    val_losses = []
    

    # Training
    for input, target,spectrum in train_dataloader_fabric:
        # spectrum_temp=spectrum.expand(input.size(1),input.size(0),50)
        # spectrum_temp=spectrum_temp.transpose(0,1)
        # spectrum=spectrum_temp
        loss = train.run_model_training_fabric(model, optimizer, input, spectrum, target, vocab, fabric)
        loss_avg = fabric.all_gather(loss.detach()).mean()
        train_losses.append(loss_avg.item())

    # Validation
    for input, target,spectrum in val_dataloader_fabric:
        # spectrum_temp=spectrum.expand(input.size(1),input.size(0),50)
        # spectrum_temp=spectrum_temp.transpose(0,1)
        # spectrum=spectrum_temp
        val_loss = train.run_model_validation_fabric(model, input, spectrum, target, vocab, fabric)
        val_loss_avg = fabric.all_gather(val_loss.detach()).mean()
        val_losses.append(val_loss_avg.item())
  
    # Compute means
    # train_epoch_mean = torch.mean(torch.stack(train_losses))
    # val_epoch_mean = torch.mean(torch.stack(val_losses))

    train_epoch_mean = sum(train_losses) / len(train_losses)
    val_epoch_mean   = sum(val_losses) / len(val_losses)

    # Logging and saving (rank 0 only)
    if fabric.local_rank == 0:
        # run.track(train_epoch_mean.item(), name='train_loss', step=epoch)
        # run.track(val_epoch_mean.item(), name='val_loss', step=epoch)

        train_loss_history.append(train_epoch_mean)
        val_loss_history.append(val_epoch_mean)

        state = AttributeDict(model=model, optimizer=optimizer)
        if val_epoch_mean<best_val:
            fabric.save(os.path.join(save_path, "checkpoint.ckpt"), state)
            best_val=val_epoch_mean

# Save loss histories (only rank 0)
if fabric.local_rank == 0:
    torch.save(train_loss_history, os.path.join(save_path, "train_history.pt"))
    torch.save(val_loss_history, os.path.join(save_path, "val_history.pt"))

# import numpy as np
# import matplotlib.pyplot as plt

model.eval()
device_mse = []

with torch.no_grad():
    for input, target, spectrum in val_dataloader_fabric:
        pred = model(input)
        mse_per_device = ((pred - spectrum.float()) ** 2).mean(dim=1)
        device_mse.extend(mse_per_device.detach().cpu().numpy())

device_mse = np.array(device_mse)

if fabric.local_rank == 0:
    
    torch.save(torch.tensor(device_mse),
               os.path.join(save_path, "val_device_mse.pt"))

   
    plt.rc('font', family='arial')
    plt.rcParams.update({'font.size': 15})
    font = fm.FontProperties(family = 'arial')
    plt.figure(figsize=(7,5))
    plt.hist(device_mse, bins=50)
    plt.xlabel("Validation MSE per device")
    plt.ylabel("Count")
    plt.title("Validation MSE distribution 200 pt Resolution")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "val_device_mse_hist.pdf"))
    plt.close()