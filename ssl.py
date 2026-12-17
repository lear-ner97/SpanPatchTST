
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
import matplotlib.dates as mdates
import itertools
from torch.optim.lr_scheduler import CosineAnnealingLR,CosineAnnealingWarmRestarts
from real_data import *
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
        "patch_len": [12], 
        "d_model": [128],
        "n_heads": [16],
        "n_layers": [2],
        "d_ff": [256], 
        "dropout": [0.3],
        "lr": [1e-3], #
        "batch_size": [64],
        "mask_ratio": [0.1], 
        "weight_decay": [0.05],
        "K": [32], 
        "attn_dropout": [0.3],
        "act": ["gelu"],
        "pre_norm": [True],
        "hidden_lstm": [128],
        "layer_lstm": [3],
        "dropout_lstm": [0.4]
}
#### 1. choose the best figures for oil temp 2. repeat the figures of load 3. change x to bold when it refers to a vector in all paper text
overlap_ratio=2
PT_EPOCHS =50
FT_EPOCHS=30
PRED_LEN = 96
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
best_config_val_loss=float("inf")

    # 2. Loop over configs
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
    
    # 4. Recombine for each desired split
    # split data in the same manner as in the literature: 6:2:2
    train_pre_idx   = splits[0] + splits[1] + splits[2] + splits[3] + splits[4]
    val_pre_idx     = splits[5]
    train_ft_idx    = splits[0] + splits[1] + splits[2] + splits[3] + splits[4]+splits[5]
    val_ft_idx      = splits[6]+splits[7]
    #final_train_idx = splits[6] + splits[7]
    test_ft_idx     = splits[8] + splits[9]
    
    # 5. Create Subsets
    train_pre_ds   = Subset(full_dataset, train_pre_idx)
    val_pre_ds     = Subset(full_dataset, val_pre_idx)
    train_ft_ds    = Subset(full_dataset, train_ft_idx)
    val_ft_ds      = Subset(full_dataset, val_ft_idx)
    #final_train_ds = Subset(full_dataset, final_train_idx)
    test_ft_ds     = Subset(full_dataset, test_ft_idx)

    
    num_workers=8
    ##
    train_pre_loader = DataLoader(train_pre_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)#remove sampler
    val_pre_loader   = DataLoader(val_pre_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    train_ft_loader  = DataLoader(train_ft_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    val_ft_loader    = DataLoader(val_ft_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    #final_train_loader=DataLoader(final_train_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    test_ft_loader   = DataLoader(test_ft_ds, batch_size=config["batch_size"], shuffle=False)#, pin_memory=True,num_workers=num_workers,persistent_workers=True, worker_init_fn=seed_worker,generator=g)
    
    
    for x,y  in tqdm(train_pre_loader): #dls.train ~ train_pre_loader, dls.valid ~ valid_pre_loader
        x = x.to(DEVICE)
        break
    
    c_in=x.shape[-1]
    STRIDE= config["patch_len"]

    #parallel
    model = PatchTST(
        c_in=c_in,
        n_layers=config["n_layers"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        attn_dropout=config["attn_dropout"],
        act=config["act"],
        pre_norm=config["pre_norm"],
        target_dim=None,
        patch_len=config["patch_len"],
        stride=STRIDE,
        num_patch=(config["seq_len"] - config["patch_len"]) // STRIDE + 1,
        hidden_lstm=config['hidden_lstm'],
        layer_lstm=config['layer_lstm'],
        dropout_lstm=config['dropout_lstm'],
        head_type='pretrain',
    ).to(DEVICE)


    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],weight_decay=config["weight_decay"])
    eta_min = config["lr"]/10      # Final learning rate
    # 3. Create the scheduler
    T_max = PT_EPOCHS#//10  # Total number of epochs for cosine cycle 10% of the total number of epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    #scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=T_max, eta_min=eta_min)
 
    best_val_loss = float('inf')
    patience = 10  # Number of epochs to wait
    epochs_no_improve = 0


    
    train_losses = []
    val_losses = []
    
    
    ###number of params
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Total:", num_params)
    print("Trainable:", trainable_params)
    
    ####
    
    macs, params = get_model_complexity_info(model,
                                            (96, 321),   
                                            as_strings=True,
                                            print_per_layer_stat=False,
                                            verbose=False
                                            )

    print("MACs:", macs) #    474.97 MMac (M million)
    print("Params:", params) # 701.85 k
    
    #################################################### PRETRAINING ##################################################
    epoch_times = []
    
    for epoch in range(PT_EPOCHS):
        start_time = time.time()
        # reset memory tracking each epoch
        torch.cuda.reset_peak_memory_stats(DEVICE)
        
        model.train()
        train_loss = 0.0
        for x,_ in tqdm(train_pre_loader):

            x = x.to(DEVICE)

            x = x.squeeze(-1)
            
            #patchifying
            # x: [bs, seq_len, n_vars] → permute to [bs, n_vars, seq_len]
            x = x.permute(0, 2, 1)
            # unfold to get sliding windows → [bs, n_vars, num_patches, patch_len]
            x = x.unfold(dimension=2, size=config["patch_len"], step=STRIDE)
            # permute to [bs, num_patches, n_vars, patch_len]
            x = x.permute(0, 2, 1, 3) 

            patches=x
            
            
            mask_ratio = config["mask_ratio"]  #the masking ratio is per batch, it could be for example that a sample is not masked at all. masking per 
            #batch offers more masking diversity. PS :  i can make an ablation study later by comparing the results by masking per batch vs
            # masking per sample (in terms of masking ratio). also, i can do an ablation study on the masking values: masking with zeros vs 
            # masking with random values
            # x: [bs, num_patch, n_vars, patch_len]
            bs, num_patch, n_vars, patch_len = x.shape
            num_mask = int(num_patch * mask_ratio)
            # # option1: contiguous mask
            mask=create_mask_with_contig_block(bs, num_patch, mask_ratio,max_n_contig=config["K"]//patch_len)
            mask = mask.to(x.device)
            x_masked = x.clone()
            x_masked[mask.unsqueeze(-1).unsqueeze(-1).expand_as(x)] = 0  # Zero-out masked patches
            masked_patches=x_masked
            # #option2: authors' mask
            #mask=apply_patch_masking(x, mask_ratio=mask_ratio)[1].int()
            # masked_patches=apply_patch_masking(x, mask_ratio=mask_ratio)[0]
            # 3. Forward pass
            outputs = model(masked_patches)  # [bs, num_patch, n_vars, patch_len]
            
            # 4. Compute loss only on masked patches
            #option1:
            loss=F.mse_loss(outputs[mask], patches[mask])

            
            # 5. Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    
            train_loss += loss.item()
        
        end_time = time.time()
        epoch_times.append(end_time - start_time)
        # peak memory for this epoch
        peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e9
        
        
        
        avg_train_loss = train_loss / len(train_pre_loader)
        scheduler.step()

        print(f"Epoch {epoch+1}, LR: {scheduler.get_last_lr()[0]:.6f}")

        # ----- Validation -----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, _ in tqdm(val_pre_loader, desc=f"Epoch {epoch+1} [Val]"):
                #x = torch.cat([x, x_calendar[:,:,-2:]], dim=-1)
                x = x.to(DEVICE).squeeze(-1)
                x = x.permute(0, 2, 1).unfold(dimension=2, size=config["patch_len"], step=STRIDE)
                x = x.permute(0, 2, 1, 3)
                patches = x#[:,:,:-2]
    
                bs, num_patch, n_vars, patch_len = x.shape
                #option 1: contiguous masking
                mask=create_mask_with_contig_block(bs, num_patch, mask_ratio,max_n_contig=config["K"]//patch_len)
                mask = mask.to(x.device)
                x_masked = x.clone()
                x_masked[mask.unsqueeze(-1).unsqueeze(-1).expand_as(x)] = 0
                #option2: authors' mask
                # mask=apply_patch_masking(x, mask_ratio=mask_ratio)[1].int()
                # x_masked=apply_patch_masking(x, mask_ratio=mask_ratio)[0]
    
                outputs = model(x_masked)
                loss = F.mse_loss(outputs[mask], patches[mask])

                val_loss += loss.item()
    
        avg_val_loss = val_loss / len(val_pre_loader)
        print(f"Epoch {epoch+1}/{PT_EPOCHS} → Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        if avg_val_loss<best_val_loss:
            best_val_loss=avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), f"patchtst_pretrained_best_{PRED_LEN}_{dn}.pth")
            print(f"✅ Best model saved with val loss: {best_val_loss:.6f}")
        
        # if avg_val_loss < best_val_loss:
        #     best_val_loss = avg_val_loss
        else:
            epochs_no_improve += 1
            if epochs_no_improve > patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break


    print("\n===== Summary =====")
    print(f"Avg epoch time (s): {sum(epoch_times)/len(epoch_times):.2f}")
    print(f"Max peak memory (GB): {peak_mem:.2f}")

    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss', marker='o', color='blue')
    plt.plot(epochs, val_losses, label='Validation Loss', marker='s', color='orange')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('pretraining Training vs. Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Load encoder weights
    pretrained = PatchTST(
        c_in=c_in,
        n_layers=config["n_layers"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        attn_dropout=config["attn_dropout"],
        act=config["act"],
        pre_norm=config["pre_norm"],
        target_dim=None,
        patch_len=config["patch_len"],
        stride=STRIDE,
        num_patch=(config["seq_len"] - config["patch_len"]) // STRIDE + 1,
        hidden_lstm=config['hidden_lstm'],
        layer_lstm=config['layer_lstm'],
        dropout_lstm=config['dropout_lstm'],
        head_type='pretrain',
    ).to(DEVICE)
    
    pretrained.load_state_dict(torch.load(f"patchtst_pretrained_best_{PRED_LEN}_{dn}.pth")) 

 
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

    
    # Only replace head weights? (Optional: freeze encoder)
    forecast_model.backbone = pretrained.backbone
    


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
    best_ft_model_path = f'best_ft_model_{PRED_LEN}_{dn}.pth'
    patience = 7  # Number of epochs to wait
    epochs_no_improve = 0
    
    

    
    #option 3: linear probing and fine tune the head
    # Freeze encoder parameters
    for param in forecast_model.backbone.parameters():
        param.requires_grad = False
    
    train_losses = []
    val_losses = []
    
    ###number of params
    num_params_total = sum(p.numel() for p in forecast_model.parameters())
    trainable_params_FT = sum(
        p.numel() for p in forecast_model.parameters() if p.requires_grad
    )

    print("Total:", num_params_total)
    print("Trainable:", trainable_params_FT) # #params of prediction head, remember the formula of #overlapping patches and 
    # linear layer #params
    
    ######################################################## LINEAR PROBING #######################################################
    for epoch in range(FT_EPOCHS):
        #parallel
       # train_ft_sampler.set_epoch(epoch)
        forecast_model.train()
        #lstm.train()
        total_loss = 0
        for x, y in train_ft_loader:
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

        avg_train_loss = total_loss / len(train_ft_loader)
        print(f"Forecast epoch {epoch+1}, loss = {avg_train_loss:.4f}")

        
        scheduler.step()
        
        print(f"Epoch {epoch+1}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        forecast_model.eval()

        val_loss = 0.0
        with torch.no_grad():
            for x_val, y_val in val_ft_loader:
                x_val, y_val = x_val.squeeze(-1).to(DEVICE), y_val.squeeze(-1).to(DEVICE)

                out = forecast_model(x_val)  # [B, PRED_LEN, 1]
                out = out.squeeze(-1)

                val_batch_loss = criterion(out, y_val.squeeze(-1))
                val_loss += val_batch_loss.item()
        
            avg_val_loss = val_loss / len(val_ft_loader)
            print(f"Epoch {epoch+1}, Val Loss: {avg_val_loss:.6f}")
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            # Save model if validation loss improves
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0

            else:
                epochs_no_improve += 1
                if epochs_no_improve > patience:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    break
    if best_val_loss<best_config_val_loss:
        best_config_val_loss=best_val_loss
        best_config=config
        torch.save(forecast_model.state_dict(), best_ft_model_path)
        print(f"✅ Saved new best model with val loss {best_val_loss:.6f}")
    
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
    

 

    

 
    
 ################################################################## TEST #############################################################
forecast_model.load_state_dict(torch.load(best_ft_model_path)) 
forecast_model.eval()
#lstm.load_state_dict(torch.load("best_lstm.pth")) 
#lstm.eval()
preds, trues, inputs = [], [], []
with torch.no_grad():
    for x, y in test_ft_loader:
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

from copy import deepcopy
mse = np.mean((preds - trues) ** 2)
mae = np.mean(np.abs(preds - trues))

print(f"Test MSE: {mse:.6f}, MAE: {mae:.6f}")

    
input_len = inputs.shape[1]
n_samples, pred_len, n_vars = preds.shape


preds_orig  = scaler.inverse_transform(preds.reshape(-1, n_vars)).reshape(n_samples, pred_len, n_vars)
trues_orig  = scaler.inverse_transform(trues.reshape(-1, n_vars)).reshape(n_samples, pred_len, n_vars)
inputs_orig = scaler.inverse_transform(inputs.reshape(-1, n_vars)).reshape(n_samples, input_len, n_vars)
        

# Time axes
t_input = np.arange(input_len)
t_pred = np.arange(input_len, input_len + pred_len)


#to plot electric load prediction vs true: you can generate a random integer between 0 and c_in-2
#to plot oil temperature prediction vs true, set the dimension to -1
import random
#dim 2 is fine for plot




# data = {
# 'Time': t_pred,  # Time values
# 'True': trues[sample_idx][:, dimension],  # True values
# 'Prediction': preds[sample_idx][:, dimension]  # Predicted values
# }

# # Convert data to DataFrame
# df = pd.DataFrame(data)

# # Export to CSV
# df.to_csv(f'{dn}_PRED_LEN_{PRED_LEN}_true_vs_pred.csv', index=False)
dimension=-1#random.randint(0, c_in - 2) 
sample_idx = random.randint(0, 2000)

plt.figure(figsize=(10, 6), dpi=300)
# Input history
plt.plot(t_input, inputs_orig[sample_idx][:,dimension], label='Input', color='blue', linewidth=2.5)
# Ground truth
plt.plot(t_pred, trues_orig[sample_idx][:,dimension], label='True', color='green', linewidth=2.5)
# Prediction
plt.plot(t_pred, preds_orig[sample_idx][:,dimension], label='Prediction',
         color='red', linestyle='--', linewidth=2.5,marker='o', markersize=4)
#plt.title("PatchTST Forecast with Input History")
plt.xlabel("Time", fontsize=14)
plt.ylabel("Oil temperature", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
# Save the figure BEFORE showing it
filename = f"ORIG_{dn}_{PRED_LEN}_DIM_{dimension}.pdf"
#plt.savefig('new_figures/'+filename, bbox_inches='tight')
plt.show()


#per-variable evaluation
errors = preds_orig - trues_orig  # same shape

# Per-variable RMSE
rmse_per_var = np.sqrt(np.mean(errors**2, axis=(0, 1)))
# Per-variable MAE
mae_per_var = np.mean(np.abs(errors), axis=(0, 1))  # shape: (n_vars,)
print("rmse per variable: "+str(rmse_per_var))
print("mae per variable: "+str(mae_per_var))

std_per_var = np.std(trues_orig, axis=(0, 1))

# Normalized metrics
nrmse_per_var = rmse_per_var / std_per_var
nmae_per_var = mae_per_var / std_per_var

print("Normalized RMSE per variable:", nrmse_per_var)
print("Normalized MAE per variable:", nmae_per_var)
    
end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")





# var = 'LULL'
# data1 = pd.read_csv('dataset/ETTm1.csv')
# data2 = pd.read_csv('dataset/ETTm2.csv')
# time = pd.to_datetime(data1['date'])
# fig, ax = plt.subplots()
# ax.plot(time, data1[var], label='ETTm1')
# ax.plot(time, data2[var], label='ETTm2')
# #ax.set_title(var)
# ax.legend()
# # --- improve date axis readability ---
# ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))   # show every month
# ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))   # format labels
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f'{var}.pdf', format='pdf', bbox_inches='tight')
# plt.show()

#number of params
#data=pd.read_csv('dataset/electricity.csv')



#SinCosPosEncoding = PositionalEncoding