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
path=r'%s' %str(Path('__file__').parent.absolute().parent)

def run_model_training(model,optimizer,input,spectrum,target,vocab):
    device='cuda'
    logits=model(input.to(device),spectrum.to(device),device)
    flatten_logits=logits.flatten(0,1)
    flatten_target=target.flatten()
    loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long().to(device),ignore_index=vocab["<pad>"])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss


def run_model_validation(model,optimizer,input,spectrum,target,vocab):
    with torch.no_grad():
        device='cuda'
        logits=model(input.to(device),spectrum.to(device),device)
        flatten_logits=logits.flatten(0,1)
        flatten_target=target.flatten()
        loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long().to(device),ignore_index=vocab["<pad>"])
        return loss

def run_model_trainingV2(model,optimizer,input,spectrum,target,vocab):
    model.train()
    device='cuda'
    logits=model(input.to(device),spectrum.to(device))
    flatten_logits=logits.flatten(0,1)
    flatten_target=target.flatten()
    loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long().to(device),ignore_index=vocab["<pad>"])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss

def run_model_validationV2(model,optimizer,input,spectrum,target,vocab):
    with torch.no_grad():
        model.eval()
        device='cuda'
        logits=model(input.to(device),spectrum.to(device))
        flatten_logits=logits.flatten(0,1)
        flatten_target=target.flatten()
        loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long().to(device),ignore_index=vocab["<pad>"])
        return loss

# def run_model_training_fabric(model,optimizer,input,spectrum,target,vocab,fabric):
#     logits=model(input,spectrum)
#     logits=logits+(logits*0)
#     flatten_logits=logits.flatten(0,1)
#     flatten_target=target.flatten()
#     loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long(),ignore_index=vocab["<pad>"])
#     #loss.backward()
#     fabric.backward(loss)
#     optimizer.step()
#     optimizer.zero_grad()
#     return loss

def run_model_training_fabric(model, optimizer, input, spectrum, target, vocab, fabric):
    model.train()
    pred_spectrum = model(input)  # (B, 50)
    loss = torch.nn.functional.mse_loss(pred_spectrum, spectrum.float())
    fabric.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    return loss


# def run_model_validation_fabric(model,optimizer,input,spectrum,target,vocab):
#     with torch.no_grad():
#         logits=model(input,spectrum)
#         flatten_logits=logits.flatten(0,1)
#         flatten_target=target.flatten()
#         loss=torch.nn.functional.cross_entropy(flatten_logits,flatten_target.long(),ignore_index=vocab["<pad>"])
#         return loss

def run_model_validation_fabric(model, input, spectrum, target, vocab, fabric):
    model.eval()
    with torch.no_grad():
        pred_spectrum = model(input)
        loss = torch.nn.functional.mse_loss(pred_spectrum,spectrum.float())
    # pred_spectrum = model(input)
    # loss = torch.nn.functional.mse_loss(pred_spectrum,spectrum.float())
    model.train()
    return loss.detach()





def parse_geometry_string_v2(s):
    # Remove <start> and <end>
    s = s.replace('<start>', '').replace('<end>', '')

    # Extract the geometry string after the last pipe |
    geometry_str = s.split('|')[-1]
    
    # Break into shape blocks using _ or ; as delimiters
    tokens = re.split(r'[_;]', geometry_str)
    
    shapes = []
    measurements = []

    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token == '()':
            shapes.append('()')
            measurements.append([0, 0])
        elif re.match(r'^[A-Z]\.\d', token):
            shape = token[0]
            nums = [int(n) for n in re.findall(r'\d+', token)]
            shapes.append(shape)
            measurements.append(nums)
        elif token == '()':  # in case it appears after semicolon, e.g., H.75;()
            shapes.append('()')
            measurements.append([0, 0])
    
    return shapes, measurements

def yield_rate(temp_metasurface,vocab,reversed_vocab,Tokenizer):

    sentance=Tokenizer.encode(temp_metasurface)
    start_index=sentance.index(vocab["<start>"])

    Material_Choice_Substrate=reversed_vocab[sentance[start_index+1]][0]
    if Material_Choice_Substrate=='Al':
        Material_Choice_Substrate="Al (Aluminium) - Palik"

    elif Material_Choice_Substrate=='Au':
        Material_Choice_Substrate="Au (Gold) - Palik"

    elif Material_Choice_Substrate=='Cr':
        Material_Choice_Substrate="Cr (Chromium) - Palik"

    elif Material_Choice_Substrate=='Cu':
        Material_Choice_Substrate="Cu (Copper) - Palik"

    elif Material_Choice_Substrate=='Ag':
        Material_Choice_Substrate="Ag (Silver) - Palik (0-2um)"

    elif Material_Choice_Substrate=='Ti':
        Material_Choice_Substrate="Ti (Titanium) - Palik"

    Materials_Choice_Dielectrics=reversed_vocab[sentance[start_index+5]][0]
    if Materials_Choice_Dielectrics=='AlN':
        Materials_Choice_Dielectrics="AlN (Aluminum Nitride)"

    elif Materials_Choice_Dielectrics=='Al2O3':
        Materials_Choice_Dielectrics="Al2O3 - Palik"

    elif Materials_Choice_Dielectrics=='SiO2':
        Materials_Choice_Dielectrics="SiO2 (Glass) - Palik"

    elif Materials_Choice_Dielectrics=='SiN':
        Materials_Choice_Dielectrics="Si3N4 (Silicon Nitride) - Phillip"

    elif Materials_Choice_Dielectrics=='Si':
        Materials_Choice_Dielectrics="Si (Silicon) - Palik"

    elif Materials_Choice_Dielectrics=='TiO2':
        Materials_Choice_Dielectrics="TiO2 (Titanium Dioxide) - Siefke"

    Dielectric_Thickness=float(reversed_vocab[sentance[start_index+7]][0])
    Material_Choice_Metasurface=reversed_vocab[sentance[start_index+10]][0]

    if Material_Choice_Metasurface=='Al':
        Material_Choice_Metasurface="Al (Aluminium) - Palik"

    elif Material_Choice_Metasurface=='Au':
        Material_Choice_Metasurface="Au (Gold) - Palik"

    elif Material_Choice_Metasurface=='Cr':
        Material_Choice_Metasurface="Cr (Chromium) - Palik"

    elif Material_Choice_Metasurface=='Cu':
        Material_Choice_Metasurface="Cu (Copper) - Palik"

    elif Material_Choice_Metasurface=='Ag':
        Material_Choice_Metasurface="Ag (Silver) - Palik (0-2um)"

    elif Material_Choice_Metasurface=='Ti':
        Material_Choice_Metasurface="Ti (Titanium) - Palik"

    row_index=sentance.index(vocab['&'])
    Rows=float(reversed_vocab[sentance[row_index-1]][0])
    Columns=float(reversed_vocab[sentance[row_index+1]][0])
    Meta_Atom_Period=float(reversed_vocab[sentance[row_index+3]][0])
    Meta_Molecule_Length=Meta_Atom_Period*Columns
    Meta_Molecule_Width=Meta_Atom_Period*Rows
    Height=float(reversed_vocab[sentance[start_index+12]][0])

    Shapes_Choice,Dimension_Choice=parse_geometry_string_v2(temp_metasurface)
    counter=0

    for row_index in range(int(Rows))[::-1]:
        for col_index in range(int(Columns)):
            if len(Shapes_Choice[counter])=='C'or'S'or'H':
                Length_Scale=Dimension_Choice[counter][0]

            elif Shapes_Choice[counter]=='X'or'L':
                Length_Scale=Dimension_Choice[counter][0]
                Width_Scale=Dimension_Choice[counter][1]

            elif len(Shapes_Choice[counter])=='()':
                pass

            if Shapes_Choice[counter]=='X':
                pass

            elif Shapes_Choice[counter]=='C':
                pass

            elif Shapes_Choice[counter]=='S':
                pass

            elif Shapes_Choice[counter]=='L':
                pass

            elif Shapes_Choice[counter]=='H':
                pass

            elif Shapes_Choice[counter]=='()':
                pass
            counter+=1

def check_validity(temp_metasurface, vocab, reversed_vocab, Tokenizer):
    try:
        # Tokenize and locate <start>
        sentence = Tokenizer.encode(temp_metasurface)
        start_index = sentence.index(vocab["<start>"])
        
        # Extract material tokens
        mat_substrate = reversed_vocab[sentence[start_index+1]]
        mat_dielectric = reversed_vocab[sentence[start_index+5]]
        mat_metasurface = reversed_vocab[sentence[start_index+10]]

        # Validate allowed materials
        valid_mats = {'Al', 'Au', 'Cr', 'Cu', 'Ag', 'Ti'}
        valid_dielectrics = {'AlN', 'Al2O3', 'SiO2', 'SiN', 'Si', 'TiO2'}

        if mat_substrate not in valid_mats:
            return False
        if mat_dielectric not in valid_dielectrics:
            return False
        if mat_metasurface not in valid_mats:
            return False

        # Dielectric thickness must be float
        dielectric_thickness = float(reversed_vocab[sentence[start_index+7]])

        # Locate geometry region
        row_index = sentence.index(vocab['&'])
        rows = float(reversed_vocab[sentence[row_index - 1]])
        cols = float(reversed_vocab[sentence[row_index + 1]])
        period = float(reversed_vocab[sentence[row_index + 3]])
        height = float(reversed_vocab[sentence[start_index + 12]])

        # Ensure numbers are positive
        if not all(x > 0 for x in [dielectric_thickness, rows, cols, period, height]):
            return False

        # Parse shapes and dimensions
        shapes, dims = parse_geometry_string_v2(temp_metasurface)
        if len(shapes) != int(rows) * int(cols):
            return False

        for shape, dim in zip(shapes, dims):
            if shape == '()':
                continue
            if shape not in {'C', 'S', 'H', 'L', 'X'}:
                return False
            if not all(isinstance(d, (int, float)) for d in dim):
                return False
            if shape in {'L', 'X'} and len(dim) != 2:
                return False
            if shape in {'C', 'S', 'H'} and len(dim) < 1:
                return False

        return True

    except Exception:
        return False
