# coding: utf-8

# Standard imports
import os
import numpy as np

# External imports
import torch
import torch.nn
import tqdm


def generate_unique_logpath(logdir, raw_run_name):
    """
    Generate a unique directory name
    Argument:
        logdir: the prefix directory
        raw_run_name(str): the base name
    Returns:
        log_path: a non-existent path like logdir/raw_run_name_xxxx
                  where xxxx is an int
    """
    i = 0
    while True:
        run_name = raw_run_name + "_" + str(i)
        log_path = os.path.join(logdir, run_name)
        if not os.path.isdir(log_path):
            return log_path
        i = i + 1


class ModelCheckpoint(object):
    """
    Early stopping callback (Compatible with User's EarlyStopping Logic)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        savepath,
        patience=5,
        min_delta=0.00005,
        min_is_best: bool = True,
    ) -> None:
        self.model = model
        self.savepath = savepath
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
        self.min_is_best = min_is_best

    def update(self, val_loss):
        # We assume minimization for now as per user code
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(self.model.state_dict(), self.savepath)
            # print(f"  [Save] New best model: {val_loss:.5f}") 
            return True 
        else:
            self.counter += 1
            # print(f"  [EarlyStopping] {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False


import sys
from contextlib import contextmanager

@contextmanager
def suppress_stderr():
    """
    Redirects stderr (fd 2) to /dev/null temporarily.
    This silences C-level library warnings (like libjpeg).
    """
    try:
        null_fd = os.open(os.devnull, os.O_RDWR)
        save_stderr = os.dup(2) # Save original stderr
        os.dup2(null_fd, 2) # Redirect stderr to null
        yield
    except Exception:
        yield # In case of redirect failure, just run
    finally:
        try:
            os.dup2(save_stderr, 2) # Restore stderr
            os.close(null_fd)
            os.close(save_stderr)
        except Exception:
            pass


def train_one_epoch(model, loader, f_loss, optimizer, device):
    """
    Train a model for one epoch, iterating over the loader
    using the f_loss to compute the loss and the optimizer
    to update the parameters of the model.
    """
    model.train()
    loss_acc, mae_acc = 0, 0
    
    # Dynamic tqdm as requested, redirected to STDOUT to survive stderr suppression
    pbar = tqdm.tqdm(loader, desc="Train", leave=False, dynamic_ncols=True, file=sys.stdout)
    
    # Wrap the iteration with stderr suppression
    with suppress_stderr():
        for i, batch in enumerate(pbar):
            # Unpack batch: l, c, r, target
            l, c, r, target = [x.to(device) for x in batch]
            
            optimizer.zero_grad()
            out = model(l, c, r)
            loss = f_loss(out, target)
            loss.backward()
            optimizer.step()
            
            # Metrics
            loss_val = loss.item()
            mae_val = torch.abs(out - target).mean().item()
            loss_acc += loss_val
            mae_acc += mae_val
            
            # Real-time update in tqdm
            pbar.set_postfix({
                'Loss': f"{loss_val:.4f}",
                'AvgLoss': f"{loss_acc/(i+1):.4f}",
                'MAE': f"{mae_val:.4f}"
            })
        
    return loss_acc / len(loader), mae_acc / len(loader)


def test(model, loader, f_loss, device):
    """
    Test a model over the loader
    using the f_loss as metrics
    """
    model.eval()
    loss_acc, mae_acc = 0, 0
    
    # Redirect to STDOUT
    pbar = tqdm.tqdm(loader, desc="Eval", leave=False, dynamic_ncols=True, file=sys.stdout)
    
    with suppress_stderr():
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                l, c, r, target = [x.to(device) for x in batch]
                out = model(l, c, r)
                loss_val = f_loss(out, target).item()
                mae_val = torch.abs(out - target).mean().item()
                loss_acc += loss_val
                mae_acc += mae_val
                
                pbar.set_postfix({
                    'Loss': f"{loss_val:.4f}",
                    'MAE': f"{mae_val:.4f}"
                })
            
    return loss_acc / len(loader), mae_acc / len(loader)
