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
from datetime import datetime
now = datetime.now()
import lightning as L
from lightning.fabric.utilities import AttributeDict
import os
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as _C
sys.path.append(str(_C.LUMAPI))  # set METAGPT_LUMAPI to your Lumerical api/python folder
cur_path = os.path.dirname(os.path.realpath(('XXXX')))
import lumapi
from datetime import datetime
import h5py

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

def extract_geometry_entries(text):
    # Use regex to find all <start>...<end> blocks
    entries = re.findall(r'<start>.*?<end>', text, flags=re.DOTALL)
    return entries


#wavelength_min=400
#wavelength_max=2600
#wavelength_resolution=800
#mesh_accuracy=2

class Metamolecule:
    def __init__(self,vocab,Tokenizer,fdtd):
        self.wavelength_min=400
        self.wavelength_max=2600
        self.wavelength_resolution=800
        self.mesh_accuracy=2
        self.vocab=vocab
        reversed_vocab = defaultdict(list)
        for k, v in vocab.items():
            reversed_vocab[v].append(k)
        self.reversed_vocab=reversed_vocab
        self.Tokenizer=Tokenizer
        self.fdtd=fdtd

    def create_GPT_geometry(self,temp_metasurface,directory_name,iteration):
        wavelength_min=self.wavelength_min
        wavelength_max=self.wavelength_max
        wavelength_resolution=self.wavelength_resolution
        mesh_accuracy=self.mesh_accuracy
        vocab=self.vocab
        reversed_vocab=self.reversed_vocab
        Tokenizer=self.Tokenizer
        fdtd=self.fdtd
    
        fdtd.deleteall()

        sentance=Tokenizer.encode(temp_metasurface)
        start_index=sentance.index(vocab["<start>"])

        Material_Choice_Substrate=reversed_vocab[sentance[start_index+1]][0]
        if Material_Choice_Substrate=='Al':
            Material_Choice_Substrate="Al (Aluminium) - Palik"

        elif Material_Choice_Substrate=='Au':
            #Material_Choice_Substrate="Au (Gold) - Palik"
            Material_Choice_Substrate="Au (Gold) - Johnson and Christy"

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
            #Material_Choice_Metasurface="Au (Gold) - Palik"
            Material_Choice_Metasurface="Au (Gold) - Johnson and Christy"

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

        fdtd.Build_Substrate(Meta_Molecule_Length,Meta_Molecule_Width,Material_Choice_Substrate)
        fdtd.Build_Middle_Layer(Meta_Molecule_Length,Meta_Molecule_Width,str(Materials_Choice_Dielectrics),Dielectric_Thickness)

        denom_col=(Columns)*2
        denom_row=(Rows)*2

        if denom_col!=0:
            x_position=np.arange((-Meta_Molecule_Length/2) + (Meta_Molecule_Length/denom_col),
                                    (Meta_Molecule_Length/2)-(Meta_Molecule_Length/denom_col)+0.1,
                                    2*(Meta_Molecule_Length/denom_col))
        else:
            x_position=np.array([0])

        if denom_row!=0:
            y_position=np.arange((-Meta_Molecule_Width/2)+(Meta_Molecule_Width/denom_row),
                                    (Meta_Molecule_Width/2)-(Meta_Molecule_Width/denom_row)+0.1,
                                2*(Meta_Molecule_Width/denom_row))
        else:
            y_position=np.array([0])


        Shapes_Choice,Dimension_Choice=parse_geometry_string_v2(temp_metasurface)
        counter=0

        for row_index in range(int(Rows))[::-1]:
            for col_index in range(int(Columns)):
                if Shapes_Choice[counter] in ['C', 'S', 'H']:
                    Length_Scale = Dimension_Choice[counter][0]

                elif Shapes_Choice[counter] in ['X', 'L']:
                    Length_Scale = Dimension_Choice[counter][0]
                    Width_Scale = Dimension_Choice[counter][1]

                elif Shapes_Choice[counter] == '()':
                    pass

                if Shapes_Choice[counter]=='X':
                    fdtd.Build_Cross(Length_Scale,Width_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='C':
                    fdtd.Build_Circle(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='S':
                    fdtd.Build_Square(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='L':
                    fdtd.Build_L(Length_Scale,Width_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='H':
                    fdtd.Build_Hexagon(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='()':
                    pass
                counter+=1

        fdtd.Build_region(Meta_Molecule_Length,Meta_Molecule_Width,Dielectric_Thickness+Height,wavelength_min,wavelength_max,wavelength_resolution,mesh_accuracy)
        fdtd.save(directory_name+'\\Absorber_'+str(iteration)+'.fsp')
        fdtd.run('FDTD')


    def create_GPT_geometry_no_run(self,temp_metasurface,directory_name,iteration):
        wavelength_min=self.wavelength_min
        wavelength_max=self.wavelength_max
        wavelength_resolution=self.wavelength_resolution
        mesh_accuracy=self.mesh_accuracy
        vocab=self.vocab
        reversed_vocab=self.reversed_vocab
        Tokenizer=self.Tokenizer
        fdtd=self.fdtd
    
        fdtd.deleteall()

        sentance=Tokenizer.encode(temp_metasurface)
        start_index=sentance.index(vocab["<start>"])

        Material_Choice_Substrate=reversed_vocab[sentance[start_index+1]][0]
        if Material_Choice_Substrate=='Al':
            Material_Choice_Substrate="Al (Aluminium) - Palik"

        elif Material_Choice_Substrate=='Au':
            #Material_Choice_Substrate="Au (Gold) - Palik"
            Material_Choice_Substrate="Au (Gold) - Johnson and Christy"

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
            #Material_Choice_Metasurface="Au (Gold) - Palik"
            Material_Choice_Metasurface="Au (Gold) - Johnson and Christy"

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

        fdtd.Build_Substrate(Meta_Molecule_Length,Meta_Molecule_Width,Material_Choice_Substrate)
        fdtd.Build_Middle_Layer(Meta_Molecule_Length,Meta_Molecule_Width,str(Materials_Choice_Dielectrics),Dielectric_Thickness)

        denom_col=(Columns)*2
        denom_row=(Rows)*2

        if denom_col!=0:
            x_position=np.arange((-Meta_Molecule_Length/2) + (Meta_Molecule_Length/denom_col),
                                    (Meta_Molecule_Length/2)-(Meta_Molecule_Length/denom_col)+0.1,
                                    2*(Meta_Molecule_Length/denom_col))
        else:
            x_position=np.array([0])

        if denom_row!=0:
            y_position=np.arange((-Meta_Molecule_Width/2)+(Meta_Molecule_Width/denom_row),
                                    (Meta_Molecule_Width/2)-(Meta_Molecule_Width/denom_row)+0.1,
                                2*(Meta_Molecule_Width/denom_row))
        else:
            y_position=np.array([0])


        Shapes_Choice,Dimension_Choice=parse_geometry_string_v2(temp_metasurface)
        counter=0

        for row_index in range(int(Rows))[::-1]:
            for col_index in range(int(Columns)):
                if Shapes_Choice[counter] in ['C', 'S', 'H']:
                    Length_Scale = Dimension_Choice[counter][0]

                elif Shapes_Choice[counter] in ['X', 'L']:
                    Length_Scale = Dimension_Choice[counter][0]
                    Width_Scale = Dimension_Choice[counter][1]

                elif Shapes_Choice[counter] == '()':
                    pass

                if Shapes_Choice[counter]=='X':
                    fdtd.Build_Cross(Length_Scale,Width_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='C':
                    fdtd.Build_Circle(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='S':
                    fdtd.Build_Square(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='L':
                    fdtd.Build_L(Length_Scale,Width_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='H':
                    fdtd.Build_Hexagon(Length_Scale,Meta_Atom_Period,Height,str(Material_Choice_Metasurface),
                                        x_position[col_index],y_position[row_index],Dielectric_Thickness)

                elif Shapes_Choice[counter]=='()':
                    pass
                counter+=1

        fdtd.Build_region(Meta_Molecule_Length,Meta_Molecule_Width,Dielectric_Thickness+Height,wavelength_min,wavelength_max,wavelength_resolution,mesh_accuracy)
        fdtd.save(directory_name+'\\Absorber_'+str(iteration)+'.fsp')