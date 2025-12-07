import os
import pathlib
import random
from enum import Enum
import yaml
import numpy as np
import torch
import torch.utils.data
import torchvision.transforms.functional as TF
from torchvision import transforms
import matplotlib.pyplot as plt

class Fold(Enum):
    '''
    Enumeration pour les differents plis de donnees : entraînement, validation et test.
    ''' 
    TRAIN = 0
    VALID = 1
    TEST = 2

class NPZDataset(torch.utils.data.Dataset):
    '''
    Classe de dataset pour charger des donnees de conduite à partir de fichiers .npz.
    Chaque fichier .npz contient des images de trois cameras et les commandes de conduite correspondantes.
    Nous avons 3 fonctions :
    - __init__ : Initialise le dataset, scanne les fichiers .npz et construit un registre d'index.
    - __len__ : Retourne le nombre total d'echantillons dans le dataset.
    - __getitem__ : Recupere un echantillon (images et commande) par index global.
    ''' 
    def __init__(self, root, fold, transform=None, valid_ratio=0.2):
        '''
        Initialise le dataset NPZ.        
        :param self: Instance du dataset
        :param root: Chemin vers le repertoire contenant les fichiers .npz
        :param fold: Pli de donnees (TRAIN, VALID, TEST)
        :param transform: Transformations à appliquer aux images
        :param valid_ratio: Ratio de validation pour la separation des donnees
        '''     

        #------------------------------ Inisialisation des attributs ------------------------------#
        # transform : Transformations à appliquer aux images
        self.transform = transform
        # fold : Pli de donnees (TRAIN, VALID, TEST)
        self.fold = fold
        # root_path : Chemin vers le repertoire contenant les fichiers .npz
        root_path = pathlib.Path(root)

        #------------------------------ Scan des fichiers .npz ------------------------------#
        # Recupere tous les fichiers .npz dans le repertoire racine
        all_files = sorted(list(root_path.rglob("*.npz")))
        if not all_files:
            # Aucun fichier .npz trouve dans le repertoire racine
            raise FileNotFoundError(f"Pas de fichiers .npz trouves dans {root}")
        
        #------------------------------ Separation des donnees ------------------------------#
        # Calcul de l'indice de separation pour le pli de validation
        split_idx = int(len(all_files) * (1 - valid_ratio))
        print(f"Le Total des fichiers .npz trouves : {len(all_files)}. Utilisation de {split_idx} pour TRAIN et {len(all_files) - split_idx} pour VALID/TEST.")
        
        if fold == Fold.TRAIN:
            self.data_files = all_files[:split_idx]
        else:
            self.data_files = all_files[split_idx:]

        #------------------------------ Construction du registre d'index ------------------------------#
        # registry : Liste des tuples (chemin_fichier, index_debut, nombre_echantillons)
        self.registry = []
        self.total_samples = 0

        print(f"Chargement de la dataset ({fold.name}). Scannage de {len(self.data_files)} fichiers...")

        # Parcours de chaque fichier .npz pour construire le registre
        for file_path in self.data_files:
            try:
                with np.load(file_path) as data:
                    # Nombre d'echantillons dans le fichier actuel
                    n_samples = data['commands'].shape[0]

                    # Ajout au registre : (chemin_fichier, index_debut, nombre_echantillons)
                    self.registry.append((file_path, self.total_samples, n_samples))
                    # Mise à jour du nombre total d'echantillons
                    self.total_samples += n_samples
            except Exception as e:
                # Gestion des erreurs de lecture des fichiers .npz
                print(f"Erreur lecture {file_path}: {e}")

        print(f"Dataset ready. Total samples: {self.total_samples}")

    def __len__(self):
        '''
        Retourne le nombre total d'echantillons dans le dataset.        
        :param self: Instance du dataset
        :return: Nombre total d'echantillons dans le dataset
        '''
        return self.total_samples

    def __getitem__(self, idx):
        '''
        Retourne un echantillon (images et commande) par index global.        
        :param self: Instance du dataset
        :param idx: Index global de l'echantillon à recuperer
        ''' 

        # Recherche du fichier contenant l'index demande
        target_file = None
        local_idx = 0

        # Recherche du fichier contenant l'index demande  (boucle sur le registre)
        for file_path, start_idx, length in self.registry:
            if start_idx <= idx < start_idx + length:
                target_file = file_path
                local_idx = idx - start_idx
                break

        # Verification si un fichier cible a ete trouve
        if target_file is None:
            raise IndexError(f"Index {idx} hors limites.")

        # Chargement des donnees à partir du fichier cible
        with np.load(target_file) as data:
            images_raw = data['images'][local_idx]
            cmd = data['commands'][local_idx]

        # Conversion des images de BGR à RGB et en tenseurs PyTorch
        ''' 
        shape des images_raw : (3, H, W, C) avec C=3 (BGR)
        Conversion numpy -> Tensor et BGR -> RGB
        TF.to_tensor passe de (H, W, C) [0-255] à (C, H, W) [0.0-1.0]
        On fait le flip [..., ::-1] pour BGR->RGB
        '''
        left_t = TF.to_tensor(images_raw[0][..., ::-1].copy())
        front_t = TF.to_tensor(images_raw[1][..., ::-1].copy())
        right_t = TF.to_tensor(images_raw[2][..., ::-1].copy())

        if self.transform:
            left_t = self.transform(left_t)
            front_t = self.transform(front_t)
            right_t = self.transform(right_t)

        # debugging shape
        #print(f"Shapes left={left_t.shape}, front={front_t.shape}, right={right_t.shape}")
        #print(f"Loaded sample idx={idx} from {target_file}, local_idx={local_idx}")
        

        return {"left": left_t, "forward": front_t, "right": right_t}, torch.tensor(cmd, dtype=torch.float32)
    

# Fonction du TP pour afficher des echantillons du dataset
def show_samples(datapath):

    input_transform = transforms.Compose([transforms.Resize((128, 128))])

    dataset = NPZDataset(
        root=datapath,
        fold=Fold.TRAIN,
        transform=input_transform,
        valid_ratio=0.2,
    )

    nsamples = 5
    fig = plt.figure(constrained_layout=True, figsize=(10, 30))
    fig.suptitle("Samples from the dataset")

    subfigs = fig.subfigures(nrows=nsamples, ncols=1)

    for row, subfig in enumerate(subfigs):
        idx = np.random.randint(0, len(dataset))
        X, y = dataset[idx]
        subfig.suptitle(f"Sample {idx}, Command to predict : {y}")

        axs = subfig.subplots(nrows=1, ncols=3)

        axs[0].imshow(X["left"].permute(1, 2, 0))
        axs[1].imshow(X["forward"].permute(1, 2, 0))
        axs[2].imshow(X["right"].permute(1, 2, 0))

    plt.show()

if __name__ == "__main__":
    ''' Script principal pour tester le dataset NPZ et afficher des echantillons.'''
    # Determination du chemin du fichier de configuration
    current_file = pathlib.Path(__file__).resolve()
    # j'ai suppose que le fichier config-sample.yaml est dans le dossier training donc deux niveaux au dessus de src/autodrive/data.py
    project_root = current_file.parents[2]
    # Chemin vers le fichier de configuration
    config_path = project_root / "config-sample.yaml"

    print("-" * 40)
    print(f"Lecture du fichier de configuration YAML: {config_path}")

    if not config_path.exists():
        print(f"Erreur : Fichier pas trouve {config_path}")
        exit(1)

    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        dataset_path = config['data']['root_dir']
        print(f"Chemin du dataset: {dataset_path}")
        print("-" * 40)
        show_samples(dataset_path)

    except Exception as e:
        print(f"Erreur : {e}")
        exit(1)