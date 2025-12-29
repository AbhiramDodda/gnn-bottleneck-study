"""
GNN training experiment - CPU baseline
Runs ZINC and WikiCS on CPU using torch.sparse.mm() and measures how much execution time is spent on CPU prep, data transfer and GPU compute.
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
OUT_DIR = "experiment_outputs_cpu_only"
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

device = torch.device('cpu')
print(f"Running on device: {device}")

models = {
    'gcn': GCN,
    'graphsage': GraphSAGE,
    'gin': GIN
}

datasets = ['zinc', 'wikics'] 

#Batch-size to sweep across from 32 to 8192.
batch_sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

#To determine the input and output dimensions based on the dataset.
#Different datasets have different feature counts and number of classes.
def infer_dims(dataset_name, dataset_obj):
    if dataset_name.lower() == 'zinc':
        in_c = dataset_obj.num_features
        out_c = 1
    elif dataset_name.lower() == 'wikics':
        in_c = dataset_obj.num_features
        out_c = int(dataset_obj.y.max().item() + 1)
    return in_c, out_c

#Run a complete experiment  for a  (dataset, model, batch_size) combination.
def run_one(dataset_name, model_name, batch_size):
    if dataset_name == 'zinc':
        ds = load_zinc(subset=True)
        loader = get_loader('zinc', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.L1Loss()
        is_graph_level = True
    else: 
        ds = load_wikics()
        loader = get_loader('wikics', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        is_graph_level = False

    in_channels, out_channels = infer_dims(dataset_name, ds)
    
    #Create the model
    model = models[model_name](in_channels, 128, out_channels).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    #Measuring time for different phases of training.
    t_prep_total= 0.0
    t_transfer_total= 0.0
    t_comp_total= 0.0
    total_batches= 0
    densities= []
    model.train()

    t_start_all = time.time()
    
    for epoch in range(NUM_EPOCHS):
        loader_iterator = iter(loader)
        for _ in range(len(loader)):
            total_batches += 1
            
            #PHASE1: CPU preparation
            #Getting batch from the loader and converting datatypes on the CPU.
            t_p0 = time.time()
            try:
                batch = next(loader_iterator) 
            except StopIteration:
                break
            if hasattr(batch, 'x') and batch.x is not None: 
                batch.x = batch.x.float()
            if hasattr(batch, 'edge_index') and batch.edge_index is not None: 
                batch.edge_index = batch.edge_index.long()
            t_prep_total += (time.time() - t_p0)
            
            #PHASE2: Data transfer 
            #Tensors will remain in CPU memory, no GPU transfer.
            t_t0 = time.time()
            batch = batch.to(device)
            t_transfer_total += (time.time() - t_t0)

            curr_N = batch.x.size(0)
            curr_E = batch.edge_index.size(1)
            densities.append(curr_E / (curr_N * curr_N) if curr_N > 0 else 0)
            
            #This computes the  graph statistics - basically tracks the sparsity patterns
            #PHASE3. CPU COMPUTE
            #Forward pass through GNN model
            #Computes the loss
            #Backward pass ot compute the gradients
            #Updates the parameters with optimizer
            t_c0 = time.time()
            optim.zero_grad()
            out = model(batch.x, batch.edge_index)

            #Computing the loss based on the task type
            if is_graph_level: 
                if hasattr(batch, 'batch'):
                    out_graph = global_mean_pool(out, batch.batch.long())
                else:
                    out_graph = out
                target = batch.y.float().view_as(out_graph)
                loss = criterion(out_graph, target)
            else: 
                loss = criterion(out, batch.y.long())
                
            loss.backward()
            optim.step()
            t_comp_total += (time.time() - t_c0)
            
            if loss.item() > 1e10: 
                print(f"  Warning: Loss exploded at epoch {epoch}. Skipping remaining batches.")
                break
                
    t_end_all = time.time()
    
    if total_batches == 0:
        return None

    avg_density = np.mean(densities)
    
    return {
        'dataset': dataset_name,
        'model': model_name,
        'batch_size': batch_size,
        'avg_density': avg_density,
        't_prep_per_batch': t_prep_total / total_batches,
        't_transfer_per_batch': t_transfer_total / total_batches,
        't_comp_per_batch': t_comp_total / total_batches,
        'total_time_10_epochs': t_end_all - t_start_all,
        'device': 'cpu'
    }

#Run all the experiments
results = []
for d in datasets:
    for m in models.keys():
        for B in batch_sizes:
            print(f"Running {d} - {m} - B={B} for {NUM_EPOCHS} epochs on CPU")
            try:
                res = run_one(d, m, B)
                if res: results.append(res)
            except Exception as e:
                print(f"ERROR on {d} {m} B={B}: {e}")
                import traceback
                traceback.print_exc()

df = pd.DataFrame(results)
csv_path = os.path.join(OUT_DIR, "results_cpu_only.csv")
df.to_csv(csv_path, index=False)

#Plotting function
#To create a detailed timing breakdown plot for one (dataset, model) pair
def save_detailed_breakdown_plot(sub, d, m):
    x = sub.batch_size.values
    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.set_xlabel('Batch Size (log2)')
    ax1.set_ylabel('Time per Batch (s)', color='black')
    ax1.set_xscale('log', base=2)
    
    l1= ax1.plot(x, sub.t_prep_per_batch, marker='D', color='tab:blue', label='1. CPU Prep (Subgraph/Batching)')
    l2= ax1.plot(x, sub.t_transfer_per_batch, marker='s', color='tab:orange', label='2. Data Transfer')
    l3= ax1.plot(x, sub.t_comp_per_batch, marker='o', color='tab:red', label='3. CPU Compute (Forward/Backward)')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Avg Batch Density', color='tab:green')
    l4 = ax2.plot(x, sub.avg_density, marker='x', linestyle='--', color='tab:green', label='Density')
    ax2.tick_params(axis='y', labelcolor='tab:green')
    
    lns = l1+l2+l3+l4
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper left')
    
    plt.title(f"{d.upper()} - {m.upper()}: CPU-Only Timing Breakdown (10 Epochs)")
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, f"plot_cpu_breakdown_{d}_{m}.png"), dpi=150)
    plt.close()

for d in datasets:
    for m in models.keys():
        sub = df[(df.dataset == d) & (df.model == m)].sort_values('batch_size')
        if not sub.empty:
            save_detailed_breakdown_plot(sub, d, m)
