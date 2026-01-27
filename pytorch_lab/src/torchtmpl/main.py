# coding: utf-8

# Imports standards
import logging
import sys
import os
import pathlib

# On coupe les logs inutiles d'OpenCV
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["GLOG_minloglevel"] = "2"

# Imports externes
import yaml
import wandb
import pandas as pd
import torch
import torchinfo.torchinfo as torchinfo
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Imports locaux
from . import data
from . import models
from . import optim
from . import utils


def train(config):
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda") if use_cuda else torch.device("cpu")


    # Preparation des Dataloaders
    logging.info("= Chargement des donnees")
    data_config = config["data"]

    train_loader, valid_loader, input_size = data.get_dataloaders(
        data_config, use_cuda
    )

    # Chargement du modele
    logging.info("= Creation du modele")
    model_config = config["model"]
    model = models.build_model(model_config)
    model.to(device)

    # Definition de la Loss (fonction de cout)
    logging.info("= Definition de la Loss")
    loss_config = config["loss"]
    loss = optim.get_loss(loss_config["name"])

    # Definition de l'optimiseur
    logging.info("= Definition de l'optimiseur")
    optim_config = config["optimizer"]
    optimizer = optim.get_optimizer(optim_config, model.parameters())

    # Gestion des logs et sauvegardes
    logging_config = config["logging"]
    # On utilise le nom de la classe du modele comme base pour le dossier de log
    logname = model_config["class"]
    logdir = utils.generate_unique_logpath(logging_config["logdir"], logname)
    if not os.path.isdir(logdir):
        os.makedirs(logdir)
    logging.info(f"Les logs seront sauvegardes dans {logdir}")

    tensorboard_writer = SummaryWriter(logdir)

    # Copie du fichier de config dans le dossier de log pour reference
    logdir = pathlib.Path(logdir)
    with open(logdir / "config.yaml", "w") as file:
        yaml.dump(config, file)

    # Resume de l'experience
    # On recupere un batch pour avoir les dimensions exactes
    # Le batch contient (gauche, centre, droite, steering)
    batch = next(iter(train_loader))
    l, c, r, _ = [x.to(device) for x in batch]
    input_data = (l, c, r) # Tuple d'entrees pour torchinfo
    
    summary_text = (
        f"Dossier Log : {logdir}\n"
        + "## Commande \n"
        + " ".join(sys.argv)
        + "\n\n"
        + f" Config : {config} \n\n"
        + "## Architecture du modele\n"
        + f"{torchinfo.summary(model, input_data=input_data)}\n\n"
        + "## Fonction de Cout (Loss)\n\n"
        + f"{loss}\n\n"
        + "## Jeux de Donnees : \n"
        + f"Train : {train_loader.dataset}\n"
        + f"Validation : {valid_loader.dataset}"
    )
    with open(logdir / "summary.txt", "w") as f:
        f.write(summary_text)
    logging.info(summary_text)


    # Arret anticipe (Early Stopping) si ca n'apprend plus
    stopper = utils.ModelCheckpoint(
        model, 
        str(logdir / "best_model.pt"), 
        patience=config.get("patience", 5), # 5 epochs sans amelioration pas defaut
        min_delta=config.get("min_delta", 0.00005),
        min_is_best=True
    )

    history = {'t_loss': [], 'v_loss': [], 'v_mae': []}

    print("Lancement de l'entrainement...")
    for e in range(config["nepochs"]):
        # Entrainement sur une epoch
        train_loss, train_mae = utils.train_one_epoch(model, train_loader, loss, optimizer, device)

        # Test / Validation
        test_loss, test_mae = utils.test(model, valid_loader, loss, device)
        
        history['t_loss'].append(train_loss)
        history['v_loss'].append(test_loss)
        history['v_mae'].append(test_mae)

        updated = stopper.update(test_loss)
        
        logging.info(f"Ep {e+1} | T_Loss: {train_loss:.5f} | V_Loss: {test_loss:.5f} | V_MAE: {test_mae:.5f} {'[>> MIEUX <<]' if updated else ''}")

        # Mise a jour Dashboard (Tensorboard)
        metrics = {"train_loss": train_loss, "val_loss": test_loss, "val_mae": test_mae}

        for key, value in metrics.items():
            tensorboard_writer.add_scalar(key, value, e)
            
        if stopper.early_stop:
            logging.info("Arret anticipe (Early Stopping) declenche !")
            break
            
    # Sauvegarde de l'historique en CSV
    try:
        df_history = pd.DataFrame(history)
        df_history.to_csv(logdir / "metrics.csv", index=False)
        logging.info(f"Metriques sauvegardees dans {logdir / 'metrics.csv'}")
    except Exception as e:
        logging.error(f"Echec sauvegarde CSV : {e}")



def test(config):
    raise NotImplementedError


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")

    if len(sys.argv) != 3:
        logging.error(f"Usage : {sys.argv[0]} config.yaml <train|test>")
        sys.exit(-1)

    logging.info("Chargement de {}".format(sys.argv[1]))
    config = yaml.safe_load(open(sys.argv[1], "r"))

    command = sys.argv[2]
    eval(f"{command}(config)")
