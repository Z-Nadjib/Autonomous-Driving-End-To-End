# coding: utf-8

# Imports standards
import logging
import random
import os
import struct
import shutil
import pandas as pd
from tqdm import tqdm

# Imports externes
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.utils.data
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms, utils
import matplotlib.pyplot as plt

# Constantes
IMG_SIZE = (128, 128)

def check_and_clean_dataset(data_dir, csv_path):
    """
    Verifie si les fichiers binaires listes dans le CSV sont lisibles.
    Deplace les fichiers corrompus dans un dossier 'corrupted' et met a jour le CSV.
    C'est une securite pour eviter que l'entrainement plante au milieu.
    """
    if not os.path.exists(csv_path):
        return

    corrupted_dir = os.path.join(data_dir, "corrupted")
    os.makedirs(corrupted_dir, exist_ok=True)
    
    df_all = pd.read_csv(csv_path)
    all_files = df_all['filename'].tolist()
    corrupted_files = []
    
    logging.info(f"Verification de l'integrite sur {len(all_files)} fichiers...")
    
    for filename in tqdm(all_files, desc="Verification Integrite"):
        file_path = os.path.join(data_dir, filename)
        if not os.path.exists(file_path): 
            continue
            
        is_corrupted = False
        try:
            with open(file_path, 'rb') as f:
                # Lecture du nombre de frames
                num_frames_raw = f.read(8)
                if len(num_frames_raw) < 8:
                    is_corrupted = True
                else:
                    num_frames = struct.unpack('Q', num_frames_raw)[0]
                    # On verifie juste si la taille fichier est coherente avec les headers
                    if f.seek(0, os.SEEK_END) < (8 + num_frames * 8):
                        is_corrupted = True
        except Exception:
            is_corrupted = True
        
        if is_corrupted:
            corrupted_files.append(filename)
            if os.path.exists(file_path):
                shutil.move(file_path, os.path.join(corrupted_dir, filename))

    if corrupted_files:
        logging.info(f"Fichiers corrompus detectes et deplaces : {len(corrupted_files)}.")
        df_all = df_all[~df_all['filename'].isin(corrupted_files)]
        df_all.to_csv(csv_path, index=False)
    else:
        logging.info("Verification Integrite OK : Aucun header corrompu.")

def ensure_dataset_index(data_dir, metadata_dir, all_files_csv):
    """
    S'assure qu'un fichier d'index global existe pour accelerer le demarrage.
    Si non, il lit tous les fichiers binaires une bonne fois pour toutes et cree l'index.
    Retourne : DataFrame contenant [filename, offset, steer, etc]
    """
    index_csv_path = os.path.join(metadata_dir, "dataset_index.csv")
    
    if os.path.exists(index_csv_path):
        logging.info(f"Chargement de l'index en cache depuis {index_csv_path}...")
        return pd.read_csv(index_csv_path)
    
    logging.info("Generation de l'index global (ca ne se fait qu'une fois)...")
    
    # Lecture de la liste des fichiers valides
    if not os.path.exists(all_files_csv):
        raise FileNotFoundError(f"Liste principale des fichiers introuvable : {all_files_csv}")
        
    df = pd.read_csv(all_files_csv)
    valid_files = df['filename'].tolist()
    
    records = []
    
    for filename in tqdm(valid_files, desc="Indexation Dataset"):
        file_path = os.path.join(data_dir, filename)
        if not os.path.exists(file_path): continue
        
        try:
            with open(file_path, 'rb') as f:
                # Lecture nombre de fames
                num_frames_data = f.read(8)
                if len(num_frames_data) < 8: continue
                num_frames = struct.unpack('Q', num_frames_data)[0]
                
                # Lecture table d'index (les offsets)
                index_data = f.read(num_frames * 8)
                if len(index_data) < num_frames * 8: continue
                offsets = struct.unpack(f'{num_frames}Q', index_data)
                
                for off in offsets:
                    if off == 0: continue
                    
                    # On va chercher l'angle de braquage a cet offset
                    f.seek(off)
                    steer_data = f.read(8)
                    if len(steer_data) < 8: continue
                    steer = struct.unpack('d', steer_data)[0]
                    
                    records.append({
                        "filename": filename,
                        "offset": int(off),
                        "steer": float(steer)
                    })
                    
        except Exception as e:
            logging.warning(f"Erreur indexation {filename}: {e}")

    df_index = pd.DataFrame(records)
    print(f"Sauvegarde de l'index vers {index_csv_path} ({len(df_index)} frames)")
    df_index.to_csv(index_csv_path, index=False)
    
    return df_index


class ILIARBinaryDataset(Dataset):
    def __init__(self, data_dir, samples, transform=None):
        """
        Classe Dataset legere qui ne fait pas d'acces disque a l'init.
        Args:
            data_dir: Dossier racine des donnees
            samples: Liste des tuples (filename, offset, steer)
            transform: Transformations images (augmentation)
        """
        self.data_dir = data_dir
        self.transform = transform
        
        # On s'attend a recevoir une liste pre-calculee pour aller vite.
        # Si on recoit un DataFrame, on le convertit en liste simple.
        if isinstance(samples, pd.DataFrame):
            self.samples = list(zip(samples['filename'], samples['offset'], samples['steer']))
        else:
            self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        try:
            filename, offset, steer_val = self.samples[idx]
            file_path = os.path.join(self.data_dir, filename)
            
            with open(file_path, 'rb') as f:
                f.seek(offset)
                
                # Structure Header: steer(d), ... sizes ...
                # On relit le steer depuis le fichier pour etre sur
                header = struct.unpack('ddddddQQQ', f.read(72))
                steer = float(header[0]) 
                sizes = header[6:9]
                
                imgs = []
                for size in sizes:
                    raw = f.read(size)
                    arr = np.frombuffer(raw, np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    
                    if img is None: raise ValueError(f"Image corrompue a l'offset {offset}")
                        
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, IMG_SIZE)
                    imgs.append(img)
            
            if self.transform:
                # Applique les transfs et renvoie tenseurs + steering
                res = [self.transform(img) for img in imgs] + [torch.tensor([steer], dtype=torch.float32)]
            else:
                # Juste normalisation standard si pas de transf
                res = [torch.from_numpy(img).permute(2, 0, 1).float() / 255.0 for img in imgs]
                res = res + [torch.tensor([steer], dtype=torch.float32)]
            
            return res[0], res[1], res[2], res[3]
            
        except Exception as e:
            # En cas de pepin sur une frame, on en prend une autre au pif
            new_idx = random.randint(0, len(self.samples) - 1)
            return self.__getitem__(new_idx)
    
    def get_all_steerings(self):
        # Optimise : renvoie juste la liste des steers deja en memoire
        return [s[2] for s in self.samples]


def get_dataloaders(data_config, use_cuda):
    """
    Prepare et renvoie les Dataloaders prets a l'emploi.
    Gere le chargement de l'index, le split train/val et l'equilibrage.
    """
    batch_size = data_config["batch_size"]
    num_workers = data_config["num_workers"]
    root_dir = data_config["root_dir"] 
    csv_path = data_config["csv_path"] 
    
    # Dossier meta (souvent ou est le csv)
    meta_dir = os.path.dirname(csv_path)

    # Parametres d'equilibrage
    balance_prob = data_config.get("balance_prob", 1.0)
    balance_threshold = data_config.get("balance_threshold", 0.15)
    oversample_factor = data_config.get("oversample_factor", 1)
    
    # Chemins des splits (Train / Val / Test)
    train_csv_path = data_config.get("train_csv")
    val_csv_path = data_config.get("val_csv")
    test_csv_path = data_config.get("test_csv")

    # On verifie que les fichiers de split existent bien
    if not train_csv_path or not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"Fichier split TRAIN introuvable : {train_csv_path}.")
    if not val_csv_path or not os.path.exists(val_csv_path):
        raise FileNotFoundError(f"Fichier split VAL introuvable : {val_csv_path}.")

    logging.info(f"On skippe la verif integrite complete pour aller vite au demarrage.")
    # check_and_clean_dataset(root_dir, csv_path) # Trop lent

    # 1. Recuperation de l'Index Global (cached)
    df_index = ensure_dataset_index(root_dir, meta_dir, csv_path)

    # 2. Filtrage pour Train / Val selon les CSV fournis
    train_files_list = pd.read_csv(train_csv_path)['filename'].tolist()
    val_files_list = pd.read_csv(val_csv_path)['filename'].tolist()

    df_train = df_index[df_index['filename'].isin(train_files_list)]
    df_val = df_index[df_index['filename'].isin(val_files_list)]
    
    logging.info(f"Frames de base : Train={len(df_train)}, Val={len(df_val)}")

    # 3. Application de l'equilibrage (Seulement sur le Train)
    if balance_prob < 1.0 or oversample_factor > 1:
        logging.info(f"Equilibrage Train (Prob={balance_prob}, Seuil={balance_threshold}, Over={oversample_factor})...")
        
        is_turn = df_train['steer'].abs() >= balance_threshold
        
        # Lignes droites : on en garde qu'une partie (undersampling)
        df_straights = df_train[~is_turn]
        if balance_prob < 1.0:
            df_straights = df_straights.sample(frac=balance_prob, random_state=42)
            
        # Virages : on les duplique (oversampling)
        df_turns = df_train[is_turn]
        if oversample_factor > 1:
            df_turns = pd.concat([df_turns] * oversample_factor)
            
        # On melange le tout
        df_train_balanced = pd.concat([df_straights, df_turns])
        df_train_balanced = df_train_balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)
        
        logging.info(f"Frames apres equilibrage : {len(df_train_balanced)}")
        final_train_samples = df_train_balanced
    else:
        final_train_samples = df_train

    # Pour la Validation, on garde tel quel (on veut des metrics reelles)
    final_val_samples = df_val

    # Definitions des transformations (Data Augmentation)
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(), 
    ])
    
    val_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
    ])

    # Creation des Datasets
    train_dataset = ILIARBinaryDataset(
        root_dir, 
        final_train_samples, 
        transform=train_transforms
    )

    val_dataset = ILIARBinaryDataset(
        root_dir, 
        final_val_samples, 
        transform=val_transforms
    )
    
    # Creation des Dataloaders
    # Pin memory accelere le transfert vers GPU
    kwargs = {'num_workers': num_workers, 'pin_memory': True} if use_cuda else {}
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **kwargs)
    valid_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **kwargs)
    
    # Taille entree modele (3 canaux, 128x128)
    input_size = (3, 128, 128)
    
    return train_loader, valid_loader, input_size

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Testing stub
    pass
