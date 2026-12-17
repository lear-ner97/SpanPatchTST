
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 22 23:56:05 2025

@author: sami_b
"""


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 21 12:46:53 2025

@author: sami_b
"""
from ptflops import get_model_complexity_info
import itertools
from torch.optim.lr_scheduler import CosineAnnealingLR,CosineAnnealingWarmRestarts
from real_data import *
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
# Cell
from typing import Callable, Optional
from torch import Tensor
import torch.nn.functional as F
import math
import random
import numpy as np
from torch.utils.data import DataLoader

import os

import torch.multiprocessing as mp
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, random_split, TensorDataset
from functions import *


seed=2025

    
set_seed(seed)   
g = torch.Generator()
g.manual_seed(seed)



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


import time
start_time = time.time()


####################################reproducibility of the results#####################################
#change the hyperparameters' values to the ones mentioned in the paper, depending on your dataset and forecasting horizon
param_grid = {
        "seq_len": [96],
        "patch_len": [16], 
        "d_model": [128],
        "n_heads": [16],
        "n_layers": [2],
        "d_ff": [128], 
        "dropout": [0.3],
        "lr": [1e-4], #
        "batch_size": [128],
        "mask_ratio": [0.3], 
        "weight_decay": [0.05],
        "K": [32], 
        "attn_dropout": [0.4],
        "act": ["gelu"],
        "pre_norm": [True],
        "hidden_lstm": [128],
        "layer_lstm": [3],
        "dropout_lstm": [0.4]
}
#### 1. choose the best figures for oil temp 2. repeat the figures of load 3. change x to bold when it refers to a vector in all paper text
overlap_ratio=2

FT_EPOCHS=10
PRED_LEN = 720
dn='etth1'

###################################################################################################################
keys, values = zip(*param_grid.items())
all_combinations = list(itertools.product(*values))
num_samples = len(all_combinations)
sampled_combinations = random.sample(all_combinations, num_samples)


best_mse = float("inf")
best_mae = float("inf")
best_config = None
best_model_state = None


    # 2. Loop over configs
best_config_val_loss=float('inf')


for count, config_values in enumerate(sampled_combinations, start=1):
    set_seed(seed)
    torch.cuda.empty_cache()
    config = dict(zip(keys, config_values))
    print(f"\n******** Grid {count} ********")
    print(f"Config: {config}")


    class Params:
        dset= dn#electricity
        context_points= config["seq_len"] #L
        target_points= PRED_LEN #T
        batch_size= config["batch_size"]
        num_workers= 8
        with_ray= False
        features='M'
        #use_time_features = True


    params = Params 
    dls = get_dls(params)
    # After get_dls(params), grab the scaler from the training dataset
    scaler = dls.train.dataset.scaler  # .dataset twice: ConcatDataset → Subset → Dataset
    
    from torch.utils.data import ConcatDataset, Subset
    
    # 1. Combine all original datasets
    full_dataset = ConcatDataset([dls.train.dataset, dls.valid.dataset, dls.test.dataset])
    total_len = len(full_dataset)
    indices = list(range(total_len))
    
    # 3. Split into 10 equal partitions
    part_size = total_len // 10
    splits = [indices[i*part_size : (i+1)*part_size] for i in range(10)]



    train_sup_idx=splits[0] + splits[1] + splits[2] + splits[3] + splits[4] + splits[5]
    val_sup_idx=splits[6]+splits[7]
    test_sup_idx=splits[8] + splits[9]
    

    train_sup_ds=Subset(full_dataset, train_sup_idx)
    val_sup_ds=Subset(full_dataset, val_sup_idx)
    test_sup_ds=Subset(full_dataset, test_sup_idx)

    
    num_workers=8

    
    train_sup_loader = DataLoader(train_sup_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)#remove sampler
    val_sup_loader   = DataLoader(val_sup_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    test_sup_loader  = DataLoader(test_sup_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)

    
    for x,y  in tqdm(train_sup_loader): #dls.train ~ train_pre_loader, dls.valid ~ valid_pre_loader
        x = x.to(DEVICE)
        break
    
    c_in=x.shape[-1]
    STRIDE= config["patch_len"]




 
    # Build forecasting model
    #the patches are chosen to be overlapping because this increases the receptive field and provides finer-grained temporal resolution

    forecast_model = PatchTST(
        c_in=c_in,
        target_dim=PRED_LEN,
        patch_len=config["patch_len"],
        n_layers=config["n_layers"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        attn_dropout=config["attn_dropout"],
        act=config["act"],
        pre_norm=config["pre_norm"],
        stride=STRIDE//overlap_ratio,
        num_patch=(config["seq_len"] - config["patch_len"]) // (STRIDE//overlap_ratio) + 1,#+2 to account for overlapping patches
        hidden_lstm=config['hidden_lstm'],
        layer_lstm=config['layer_lstm'],
        dropout_lstm=config['dropout_lstm'],
        head_type='prediction',
        individual=False
    ).to(DEVICE)


    

    forecast_model.head = PredictionHead(
        individual=False,  # or False depending on your setting
        #d_model=d_model,
        num_patch=(config["seq_len"] - config["patch_len"]) // (STRIDE//overlap_ratio) + 1,  # +2 for overlapping patches
        n_vars=c_in,
        d_model=config["d_model"],  
        forecast_len=PRED_LEN
    ).to(DEVICE)
    

    
    
    T_max = FT_EPOCHS#//3 
    optimizer = torch.optim.AdamW(forecast_model.parameters(), lr=config["lr"],weight_decay=config["weight_decay"])
    criterion = nn.MSELoss()
    scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=config["lr"]/10)
    #scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_max, eta_min=eta_min) 
    
    best_val_loss = float('inf')
    best_ft_model_path = f'best_sup_model_{PRED_LEN}_{dn}.pth'
    patience = 7  # Number of epochs to wait
    epochs_no_improve = 0
    
    

    
    train_losses = []
    val_losses = []
    
    ### number of params
    num_params = sum(p.numel() for p in forecast_model.parameters())
    trainable_params = sum(
        p.numel() for p in forecast_model.parameters() if p.requires_grad
    )

    print("Total:", num_params)
    print("Trainable:", trainable_params)
    
    ####
    
    macs, params = get_model_complexity_info(forecast_model,
                                            (96, 321),   
                                            as_strings=True,
                                            print_per_layer_stat=False,
                                            verbose=False
                                            )

    print("MACs:", macs) #    474.97 MMac (M million)
    print("Params:", params) # 701.85 k
    
    #training time per epoch
    epoch_times = []
    
    for epoch in range(FT_EPOCHS):
        start_time = time.time()
        # reset memory tracking each epoch
        torch.cuda.reset_peak_memory_stats(DEVICE)
        
        #parallel
       # train_ft_sampler.set_epoch(epoch)
        forecast_model.train()
        #lstm.train()
        total_loss = 0
        for x, y in train_sup_loader:
            #parallel
            #x = torch.cat([x, x_calendar[:,:,-2:]], dim=-1)
            x = x.squeeze(-1).to(DEVICE)#.unsqueeze(2)
            y = y.squeeze(-1).to(DEVICE)  # [B, PRED_LEN]

            out = forecast_model(x)  # [B, PRED_LEN, 1]
            out = out.squeeze(-1)    # [B, PRED_LEN]

            
            loss = criterion(out, y.squeeze(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(forecast_model.parameters(),max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        end_time = time.time()
        epoch_times.append(end_time - start_time)
        # peak memory for this epoch
        peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e9
        
        
        print(f"Forecast epoch {epoch+1}, loss = {total_loss / len(train_sup_loader):.4f}")

        avg_train_loss = total_loss / len(train_sup_loader)
        scheduler.step()
        
        print(f"Epoch {epoch+1}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        forecast_model.eval()

        val_loss = 0.0
        with torch.no_grad():
            for x_val, y_val in val_sup_loader:
                x_val, y_val = x_val.squeeze(-1).to(DEVICE), y_val.squeeze(-1).to(DEVICE)

                out = forecast_model(x_val)  # [B, PRED_LEN, 1]
                out = out.squeeze(-1)

                val_batch_loss = criterion(out, y_val.squeeze(-1))
                val_loss += val_batch_loss.item()
        
            avg_val_loss = val_loss / len(val_sup_loader)
            print(f"Epoch {epoch+1}, Val Loss: {avg_val_loss:.6f}")
        
            # Save model if validation loss improves
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                #torch.save(forecast_model.state_dict(), best_ft_model_path)
                #torch.save(lstm.state_dict(), "best_lstm.pth")
                print(f"✅ Saved new best model with val loss {best_val_loss:.6f}")
            else:
                epochs_no_improve += 1
                if epochs_no_improve > patience:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    break
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
    
    print("\n===== Summary =====")
    print(f"Avg epoch time (s): {sum(epoch_times)/len(epoch_times):.2f}")
    print(f"Max peak memory (GB): {peak_mem:.2f}")
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss', marker='o', color='blue')
    plt.plot(epochs, val_losses, label='Validation Loss', marker='s', color='orange')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('finetuning Training vs. Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    
    if best_config_val_loss>best_val_loss:
        best_config=config
        torch.save(forecast_model.state_dict(), best_ft_model_path)
 


 
    
 ################################## testing ###############################
print(best_config)
forecast_model.load_state_dict(torch.load(best_ft_model_path)) 
forecast_model.eval()
#lstm.load_state_dict(torch.load("best_lstm.pth")) 
#lstm.eval()
preds, trues, inputs = [], [], []
with torch.no_grad():
    for x, y in test_sup_loader:
        #x = torch.cat([x, x_calendar[:,:,-2:]], dim=-1)
        x, y = x.to(DEVICE), y.to(DEVICE)
        x = x.squeeze(-1).to(DEVICE)#.unsqueeze(2)
        y = y.squeeze(-1).to(DEVICE)  # [B, PRED_LEN]

        out = forecast_model(x)  # [B, PRED_LEN, 1]
        out = out.squeeze(-1)    # [B, PRED_LEN]
        
        preds.append(out.cpu().numpy())
        trues.append(y.squeeze(-1).cpu().numpy())                
        inputs.append(x.squeeze(-1).squeeze(-1).cpu().numpy())

preds = np.concatenate(preds, axis=0)
trues = np.concatenate(trues, axis=0)
inputs = np.concatenate(inputs, axis=0) 

#epsilon = 1e-8
mse = np.mean((preds - trues) ** 2)
#rmse=np.sqrt(mse)
mae = np.mean(np.abs(preds - trues))
#mape = np.mean(np.abs((trues - preds) / (trues+epsilon))) * 100
#preds and trues shape: (n_samples, pred_len, n_target_variables(7))
# print("preds shape: "+str(preds.shape))
# print("trues shape: "+str(trues.shape))
print(f"Test MSE: {mse:.6f}, MAE: {mae:.6f}")#, RMSE: {rmse:.6f}, MAPE:{mape:.6f}")
   