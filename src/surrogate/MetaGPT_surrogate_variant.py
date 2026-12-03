# %%
import re
import numpy as np
import itertools
from itertools import chain
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pytorch_lightning import LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset
import marisa_trie

class MultiHeadedAttention(LightningModule):
    def __init__(self, d_in,d_out,num_of_heads,dropout):
        super().__init__()
        self.d_out_total=d_out*num_of_heads
        self.num_of_heads=num_of_heads
        self.d_out=d_out
        self.dropout_layer=torch.nn.Dropout(dropout)
        self.W_query=nn.Linear(d_in,self.d_out_total)
        self.W_key=nn.Linear(d_in,self.d_out_total)
        self.W_value=nn.Linear(d_in,self.d_out_total)
        self.projection_layer=nn.Linear(self.d_out_total,self.d_out)

    def forward(self,x):
        B,T,_=x.size()
        H,Dh=self.num_of_heads,self.d_out
        queries=self.W_query(x).view(B,T,H,Dh).transpose(1,2)
        keys=self.W_key(x).view(B,T,H,Dh).transpose(1,2)
        values=self.W_value(x).view(B,T,H,Dh).transpose(1,2)

        #Equivalent to .transpose(-1,-2) since it is symmetric
        attn_scores=queries@(keys.transpose(2,3))
        #print("attn_scores: "+str(attn_scores.size()))
        #attn_scores.size=B,H,T,T

        mask_length=attn_scores.size()[-1]
        mask_simple=torch.triu(torch.ones(mask_length,mask_length),diagonal=1).to(x.device)
        mask_simple=mask_simple.masked_fill(mask_simple.bool(),-torch.inf)

        masked_attn_scores=(mask_simple+attn_scores)/((keys.size()[-1])**0.5)
        attn_weights=torch.softmax(masked_attn_scores,dim=-1)
        masked_dropout_attn_weights=self.dropout_layer(attn_weights)

        context_vec=(masked_dropout_attn_weights@values).transpose(1,2)
        context_vec=context_vec.contiguous().view(B, T, self.d_out_total)
        context_vec=self.projection_layer(context_vec)
        #print("context_vec_size:" +str(context_vec.size()))
        #context_vec.size=B,T,d_out

        return context_vec
    
class TransformerBlock(LightningModule):
    def __init__(self,d_in,d_out,number_of_heads,dropout):
        super().__init__()
        self.MultiHeadedAttention=MultiHeadedAttention(d_in,d_out,number_of_heads,dropout)
        self.GELU=torch.nn.GELU()
        self.LinearBlock=nn.Linear(d_out,d_out)

    def batch_normalization(self,x):
        mean=x.mean(dim=-1,keepdim=True)
        var=x.var(dim=-1,keepdim=True)
        norm_data=(x-mean)/torch.sqrt(var)
        return norm_data
    
    def forward(self,x):
        x1=self.batch_normalization(x)
        x1=self.MultiHeadedAttention(x1)
        x1=x1+x
        x2=self.batch_normalization(x1)
        x2=self.LinearBlock(x2)
        x2=self.GELU(x2)
        x2=self.LinearBlock(x2)
        x2=x2+x1
        return x2

def build_trie(key_list):
    trie = {}
    for key in key_list:
        node = trie
        for char in key:
            node = node.setdefault(char, {})
        node['$'] = key  # End-of-token marker
    return trie

class MetaGPTTokenizer:
    def __init__(self,vocab):
        self.str_to_int=vocab
        self.int_to_str={i:s for s,i in vocab.items()}
        self.key_list=list(vocab.keys())
        self.trie = build_trie(list(vocab.keys()))
    
    def string_splitter(self, statement):
        keys = []
        i = 0
        while i < len(statement):
            node = self.trie
            j = i
            last_match = None
            while j < len(statement) and statement[j] in node:
                node = node[statement[j]]
                j += 1
                if '$' in node:
                    last_match = node['$']

            if last_match:
                keys.append(last_match)
                i += len(last_match)
            else:
                raise ValueError(f"Unrecognized token at position {i}: {statement[i:]}")
        return keys

    def encode(self,text):
        preprocessed=self.string_splitter(text)
        #preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids
    
    def decode(self,tokens):
        tokens=tokens.numpy()
        decoded_text=[self.int_to_str[int_num] for int_num in tokens]
        return "".join(decoded_text)  


# class MetaGPTv3(LightningModule):
#     def __init__(self,num_blocks,number_of_heads,embedding_dim,spectral_dim,vocab_size,context_size,dropout=0.1):
#         super().__init__()
#         d_in=embedding_dim+spectral_dim
#         d_out=d_in
#         self.main_body=nn.ModuleList([TransformerBlock(d_in,d_out,number_of_heads,dropout) for i in range(num_blocks)])
#         self.call_transformer=TransformerBlock(d_in,d_out,number_of_heads,dropout=0.1)
#         self.final_projection_layer=nn.Linear(d_out,vocab_size)
#         self.embedding_layer=torch.nn.Embedding(vocab_size,embedding_dim)
#         self.pos_embedding_layer=torch.nn.Embedding(context_size,embedding_dim)

#     def forward(self,x,spectrum):
#         x=x.long()
#         x=self.embedding_layer(x)+self.pos_embedding_layer(torch.arange(x.size()[1]).to(x.device))
#         x=torch.cat([x,spectrum],dim=-1)
#         for modules in self.main_body:
#             x=modules(x)
#         x=self.call_transformer.batch_normalization(x)
#         x=self.final_projection_layer(x)
#         return x

class MetaGPTv3(LightningModule):
    def __init__(self, num_blocks, number_of_heads, embedding_dim, spectral_dim, vocab_size, context_size, dropout=0.1):
        super().__init__()
        d_in = embedding_dim
        d_out = d_in
        self.main_body = nn.ModuleList([TransformerBlock(d_in, d_out, number_of_heads, dropout) for i in range(num_blocks)])
        self.call_transformer = TransformerBlock(d_in, d_out, number_of_heads, dropout=dropout)
        self.embedding_layer = nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding_layer = nn.Embedding(context_size, embedding_dim)
        self.final_projection_layer = nn.Linear(context_size * d_out, spectral_dim)  

    def forward(self, x):
        x = x.long()
        x = self.embedding_layer(x) + self.pos_embedding_layer(torch.arange(x.size()[1], device=x.device))
        #x = torch.cat([x, spectrum], dim=-1)
        for modules in self.main_body:
            x = modules(x)
        x = self.call_transformer.batch_normalization(x)
        #
        # x = x[:, -1, :]
        # x = self.final_projection_layer(x)
        # x = self.final_projection_layer(x)
        # x = x.mean(dim=1)

        B = x.size(0)
        x = x.view(B, -1)
        x = self.final_projection_layer(x)
        x = torch.sigmoid(x)

        
        return x
    
class spectral_prediction_block(LightningModule):
    def __init__(self,d_out):
        super().__init__()
        self.layer1=nn.Linear(d_out,100)
        self.ReLU=nn.ReLU()
        self.layer2=nn.Linear(100,50)
        self.softmax=nn.Softmax()

    def forward(self,x):
        x=self.layer1(x)
        x=self.ReLU(x)
        x=self.layer2(x)
        x=self.softmax(x)
        return x


class MetaGPTv3_spectrum(LightningModule):
    def __init__(self,num_blocks,number_of_heads,embedding_dim,spectral_dim,vocab_size,context_size,dropout=0.1):
        super().__init__()
        d_in=embedding_dim+spectral_dim
        d_out=d_in
        self.main_body=nn.ModuleList([TransformerBlock(d_in,d_out,number_of_heads,dropout=0.1) for i in range(num_blocks)])
        self.call_transformer=TransformerBlock(d_in,d_out,number_of_heads,dropout)
        self.final_projection_layer=nn.Linear(d_out,vocab_size)
        self.embedding_layer=torch.nn.Embedding(vocab_size,embedding_dim)
        self.pos_embedding_layer=torch.nn.Embedding(context_size,embedding_dim)
        self.spectral_block=spectral_prediction_block(d_out)

    def forward(self,x,spectrum):
        x=x.long()
        x=self.embedding_layer(x)+self.pos_embedding_layer(torch.arange(x.size()[1]).to(x.device))
        x=torch.cat([x,spectrum],dim=-1)
        for modules in self.main_body:
            x=modules(x)
        x=self.call_transformer.batch_normalization(x)
        predicted_spectrum=self.spectral_block(x)
        x=self.final_projection_layer(x)
        return x,predicted_spectrum

class MetaGPT_Surrogate_Solver(LightningModule):
    def __init__(self,num_blocks,number_of_heads,embedding_dim,spectral_dim,vocab_size,context_size,dropout=0.1):
        super().__init__()
        d_in=embedding_dim
        d_out=d_in
        self.main_body=nn.ModuleList([TransformerBlock(d_in,d_out,number_of_heads,dropout=0.1) for i in range(num_blocks)])
        self.call_transformer=TransformerBlock(d_in,d_out,number_of_heads,dropout)
        self.final_projection_layer=nn.Linear(d_out,spectral_dim-40)
        self.final_projection_layer2=nn.Linear(70*10,50)
        self.embedding_layer=torch.nn.Embedding(vocab_size,embedding_dim)
        self.pos_embedding_layer=torch.nn.Embedding(context_size,embedding_dim)

    def forward(self,x):
        x=x.long()
        x=self.embedding_layer(x)+self.pos_embedding_layer(torch.arange(x.size()[1]).to(x.device))
        for modules in self.main_body:
            x=modules(x)
        x=self.call_transformer.batch_normalization(x)
        x=self.final_projection_layer(x)
        x=x.view(x.shape[0],-1)
        x=self.final_projection_layer2(x)
        return x

class MetaGPTDataset(Dataset):
    def __init__(self,input_x,target_y):
        self.input_x=input_x
        self.target_y=target_y

    def __len__(self):
        return self.input_x.size()[0]
    
    def __getitem__(self,index):
        return self.input_x[index],self.target_y[index]

class MetaGPTDataset_Finetuning(Dataset):
    def __init__(self,input_x,target_y,spectrum):
        self.input_x=input_x
        self.target_y=target_y
        self.spectrum=spectrum

    def __len__(self):
        return self.input_x.size()[0]
    
    def __getitem__(self,index):
        return self.input_x[index],self.target_y[index],self.spectrum[index]

class MetaGPTDataset_Surrogate_Solver(Dataset):
    def __init__(self,input_x,spectrum):
        self.input_x=input_x
        self.spectrum=spectrum

    def __len__(self):
        return self.input_x.size()[0]
    
    def __getitem__(self,index):
        return self.input_x[index],self.spectrum[index]
