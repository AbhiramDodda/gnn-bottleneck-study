"""
GNN training experiement - GPU optimized 
Runs ZINC and WikiCS on GPU using PyTorch Geometric SpMM kernel and measures how much execution time is spent on CPU prep, data transfer and GPU compute.
"""
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import global_mean_pool
from models import GCN, GraphSAGE, GIN
from data_loaders import load_zinc, load_wikics, get_loader
import os

NUM_EPOCHS = 10 
OUT_DIR = "experiment_outputs_detailed_timing"
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

models = {
    'gcn': GCN,
    'graphsage': GraphSAGE,
    'gin': GIN
}

datasets= ['zinc','wikics'] 

#Batch-size to sweep across from 32 to 8192.
batch_sizes=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

#Pre-load datasets; hence avoid reloading
zinc_ds= load_zinc(subset=True)
wikics_ds= load_wikics()


#This profiler is used to measure the SpMM kernel execution time separately from other GPU operations.
#Tracks the total time spent in SpMM kernels across one full epoch.
class SpMMProfiler:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_spmm_time = 0.0  
        self.count = 0
        if torch.cuda.is_available():
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
    
    #Wrapper to measure a function's GPU execution time. It automatically handles GPU synchronization to get accurate measurements.
    def profile(self, fn, *args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.start_event.record()
            out = fn(*args, **kwargs)
            self.end_event.record()
            torch.cuda.synchronize()
            self.total_spmm_time += (self.start_event.elapsed_time(self.end_event) / 1000.0)
        else:
            # CPU profiling fallback using normal time
            start = time.time()
            out = fn(*args, **kwargs)
            elapsed = time.time() - start
            self.total_spmm_time += elapsed
        
        self.count += 1
        return out


spmm_profiler = SpMMProfiler()

#Recursively traversing the model and wraps all convolutional layers.
#Allows to measure the spmm time separately from the other operations.
def wrap_model_for_spmm(model):
    for name, module in model.named_children():
        if hasattr(module, "forward") and any(k in module.__class__.__name__.lower() for k in ["gcn", "sage", "gin", "conv"]):
            original_forward = module.forward
            def wrapped_forward(*args,orig=original_forward, **kwargs):
                return spmm_profiler.profile(orig, *args, **kwargs)
            module.forward = wrapped_forward
        wrap_model_for_spmm(module) #goes into child modules 

#To determine the input and output dimensions based on the dataset.
#Different datasets have different feature counts and number of classes.
def infer_dims(dataset_name, dataset_obj):
    if dataset_name.lower()== 'zinc':
        in_c = dataset_obj.num_features
        out_c= 1 
    elif dataset_name.lower()== 'wikics':
        in_c= dataset_obj.num_features
        out_c= int(dataset_obj.y.max().item()+1)
    else:
        raise ValueError(f"Unknown dataset:{dataset_name}")
    return in_c, out_c

#Run a complete experiment for a  (dataset, model, batch_size) combination.
def run_one(dataset_name, model_name, batch_size, ds):
    if dataset_name == 'zinc':
        loader = get_loader('zinc', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.L1Loss()#regression loss
        is_graph_level = True
    elif dataset_name == 'wikics':
        loader = get_loader('wikics', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()#classification loss
        is_graph_level = False
    else:
        raise ValueError(f"Unknown dataset:{dataset_name}")

    in_channels, out_channels = infer_dims(dataset_name, ds)
    
    #Create the model and wrap for SpMM profiling
    model= models[model_name](in_channels, 128, out_channels).to(device)
    wrap_model_for_spmm(model)
    optim= torch.optim.Adam(model.parameters(),lr=1e-3)
    spmm_profiler.reset()

    #Measuring time for different phases of training.
    t_prep_total = 0.0
    t_transfer_total = 0.0
    t_comp_total = 0.0
    total_batches = 0
    densities = []
    model.train()

    t_start_all = time.time()
    loss_exploded = False
    
    for epoch in range(NUM_EPOCHS):
        if loss_exploded:
            break
        
        for batch in loader:
            total_batches += 1
            
            #PHASE1: CPU preparation
            #Converts the datatypes and prepares the tensors on CPU before the transfer.
            t_p0 = time.time()
            if hasattr(batch, 'x') and batch.x is not None: 
                batch.x = batch.x.float()
            if hasattr(batch,'edge_index') and batch.edge_index is not None: 
                batch.edge_index = batch.edge_index.long()
            t_prep_total+= (time.time()-t_p0)
            
            #PHASE2: Data transfer 
            #To move the tensors from the CPU RAM to GPU VRAM.
            t_t0 = time.time()
            batch = batch.to(device)
            if device.type == 'cuda': 
                torch.cuda.synchronize()
            t_transfer_total += (time.time()-t_t0)

            #This computes the  graph statistics - basically tracks the sparsity patterns
            curr_N=batch.x.size(0)
            curr_E =batch.edge_index.size(1)
            densities.append(curr_E / (curr_N*curr_N) if curr_N > 0 else 0)
            
            #PHASE3. GPU COMPUTE
            #Forward pass through GNN model
            #Computes the loss
            #Backward pass ot compute the gradients
            #Updates the parameters with optimizer
            t_c0 = time.time()
            optim.zero_grad()
            out = model(batch.x, batch.edge_index)

            #Computing the loss based on the task type
            if is_graph_level: 
                if hasattr(batch,'batch'):
                    out_graph = global_mean_pool(out, batch.batch.long())
                else:
                    out_graph = out
                target = batch.y.float().view_as(out_graph)
                loss = criterion(out_graph, target)
            else: 
                loss = criterion(out, batch.y.long())
                
            loss.backward()
            optim.step()
            
            if device.type== 'cuda': 
                torch.cuda.synchronize()
            t_comp_total+= (time.time()-t_c0)

            if loss.item()>1e10:
                print(f"Warning: Loss exploded at epoch {epoch}.")
                loss_exploded = True
                break
    
    t_end_all = time.time()
    
    if total_batches == 0:
        return None

    avg_density = np.mean(densities) if densities else 0
    
    spmm_per_batch = spmm_profiler.total_spmm_time/spmm_profiler.count if spmm_profiler.count>0 else 0
    
    return {
        'dataset': dataset_name,
        'model': model_name,
        'batch_size': batch_size,
        'avg_density': avg_density,
        't_prep_per_batch': t_prep_total/total_batches,
        't_transfer_per_batch': t_transfer_total/total_batches,
        't_comp_per_batch': t_comp_total/ total_batches,
        't_spmm_per_batch': spmm_per_batch,
        'total_time_10_epochs': t_end_all-t_start_all
    }


#Run all experiments
results = []
for d in datasets:
    for m in models.keys():
        for B in batch_sizes:
            print(f"Running {d} - {m} - B={B} for {NUM_EPOCHS} epochs")
            try:
                ds = zinc_ds if d == 'zinc' else wikics_ds
                res = run_one(d, m, B, ds)
                if res: 
                    results.append(res)
            except Exception as e:
                print(f"CRITICAL ERROR on{d} {m} B={B}: {e}")
                import traceback
                traceback.print_exc()

df = pd.DataFrame(results)
csv_path = os.path.join(OUT_DIR, "results_optimized_gpu.csv")
df.to_csv(csv_path, index=False)

#Plotting function
#To create a detailed timing breakdown plot for one (dataset, model) pair
def save_detailed_breakdown_plot(sub, d, m):
    x = sub.batch_size.values
    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.set_xlabel('Batch Size (log2)')
    ax1.set_ylabel('Time per Batch(s)', color='black')
    ax1.set_xscale('log', base=2)
    l1 = ax1.plot(x,sub.t_prep_per_batch, marker='D', color='tab:blue', label='1. CPU Prep (Subgraph/Batching)')
    l2 = ax1.plot(x,sub.t_transfer_per_batch, marker='s', color='tab:orange', label='2. Data Transfer (CPU -> GPU)')
    l3 = ax1.plot(x,sub.t_comp_per_batch, marker='o', color='tab:red', label='3. GPU Compute (Forward/Backward)')
    ax2 = ax1.twinx()
    ax2.set_ylabel('Avg Batch Density', color='tab:green')
    l4 = ax2.plot(x, sub.avg_density, marker='x', linestyle='--', color='tab:green', label='Density')
    ax2.tick_params(axis='y', labelcolor='tab:green')
    lns = l1+l2+l3+l4
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper left')
    
    plt.title(f"{d.upper()}-{m.upper()}: Detailed Time Breakdown (10 Epochs)")
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, f"plot_detailed_breakdown_{d}_{m}.png"), dpi=150)
    plt.close()


#To generate all plots
for d in datasets:
    for m in models.keys():
        sub = df[(df.dataset == d) & (df.model == m)].sort_values('batch_size')
        if not sub.empty:
            save_detailed_breakdown_plot(sub, d, m)
