"""
GNN training experiment - GPU without SpMM optimzation. 
Runs ZINC and WikiCS on GPU using torch.sparse.mm() and measures how much execution time is spent on CPU prep, data transfer and GPU compute.
"""
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch_geometric.nn import global_mean_pool
from data_loaders import load_zinc, load_wikics, get_loader
import os

NUM_EPOCHS = 10 
OUT_DIR ="experiment_outputs_no_spmm_optimization"
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

datasets = ['zinc', 'wikics'] 

#Batch-size to sweep across from 32 to 8192.
batch_sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

#Pre-load datasets; hence avoid reloading
zinc_ds = load_zinc(subset=True)
wikics_ds = load_wikics()

#GNN models with unoptimized instead of PyG's optimized SpMMConv layers.
class BasicGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1= nn.Linear(in_channels, hidden_channels)
        self.lin2= nn.Linear(hidden_channels, hidden_channels)
        self.lin3= nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        #Layer1 and Layer2: Linear transformation + unoptimized sparse multiply
        x= self.lin1(x)
        x= self.naive_sparse_multiply(x, edge_index)
        x= torch.relu(x)
        x= self.lin2(x)
        x= self.naive_sparse_multiply(x, edge_index)
        x= torch.relu(x)
        
        return self.lin3(x)

    #Unoptimized sparse matrix multiply using torch.sparse.mm()
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index,
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out

#GraphSAGE using unoptimized sparse multiply
class BasicGraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1= nn.Linear(in_channels, hidden_channels)
        self.lin2= nn.Linear(hidden_channels, hidden_channels)
        self.lin3= nn.Linear(hidden_channels, out_channels)
    
    #Aggregate neighbors using an unoptimized sparse multiply
    def forward(self, x, edge_index):
        x_agg= self.naive_sparse_multiply(x, edge_index)
        x= self.lin1(x_agg)
        x= torch.relu(x)       
        x_agg= self.naive_sparse_multiply(x, edge_index)
        x= self.lin2(x_agg)
        x= torch.relu(x)
        
        return self.lin3(x)
    #Unoptimized sparse matrix multiply
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index,
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out

#GIN using unoptimized sparse multiply
class BasicGIN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1_inner= nn.Linear(in_channels, hidden_channels)
        self.lin1_outer= nn.Linear(hidden_channels, hidden_channels)
        
        self.lin2_inner= nn.Linear(hidden_channels, hidden_channels)
        self.lin2_outer= nn.Linear(hidden_channels, hidden_channels)
        
        self.lin_out= nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x= self.lin1_inner(x)
        x= self.naive_sparse_multiply(x, edge_index)
        x= torch.relu(x)
        x= self.lin1_outer(x)
        x= self.lin2_inner(x)
        x= self.naive_sparse_multiply(x, edge_index)
        x= torch.relu(x)
        x= self.lin2_outer(x)
        
        return self.lin_out(x)

    #Unoptimized sparse matrix multiply
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index,
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out


models = {
    'gcn': BasicGCN,
    'graphsage': BasicGraphSAGE,
    'gin': BasicGIN
}

#To determine the input and output dimensions based on the dataset.
#Different datasets have different feature counts and number of classes.
def infer_dims(dataset_name, dataset_obj):
    if dataset_name.lower() == 'zinc':
        in_c = dataset_obj.num_features
        out_c = 1
    elif dataset_name.lower() == 'wikics':
        in_c = dataset_obj.num_features
        out_c = int(dataset_obj.y.max().item() + 1)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return in_c, out_c

#Run a complete experiment  with unoptimized sparse SpMM for a  (dataset, model, batch_size) combination.
def run_one(dataset_name, model_name, batch_size, ds):
    if dataset_name == 'zinc':
        loader = get_loader('zinc', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.L1Loss()
        is_graph_level = True
    elif dataset_name == 'wikics':
        loader = get_loader('wikics', ds, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        is_graph_level = False
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    in_channels, out_channels = infer_dims(dataset_name, ds)
    
    #Create the model (using unoptimized sparse multiply baseline).
    model = models[model_name](in_channels, 128, out_channels).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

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
            if hasattr(batch, 'edge_index') and batch.edge_index is not None: 
                batch.edge_index = batch.edge_index.long()
            t_prep_total += (time.time() - t_p0)
            
            #PHASE2: Data transfer 
            #To move the tensors from the CPU RAM to GPU VRAM.
            t_t0 = time.time()
            batch = batch.to(device)
            if device.type == 'cuda': 
                torch.cuda.synchronize()
            t_transfer_total += (time.time() - t_t0)

            #This computes the  graph statistics - basically tracks the sparsity patterns
            curr_N = batch.x.size(0)
            curr_E = batch.edge_index.size(1)
            densities.append(curr_E / (curr_N * curr_N) if curr_N > 0 else 0)
            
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
            
            if device.type == 'cuda': 
                torch.cuda.synchronize()
            t_comp_total += (time.time() - t_c0)
            
            if loss.item() > 1e10:
                print(f"  Warning: Loss exploded at epoch {epoch}.")
                loss_exploded = True
                break
    
    t_end_all = time.time()
    
    if total_batches == 0:
        return None

    avg_density = np.mean(densities) if densities else 0
    
    return {
        'dataset': dataset_name,
        'model': model_name,
        'batch_size': batch_size,
        'avg_density': avg_density,
        't_prep_per_batch': t_prep_total / total_batches,
        't_transfer_per_batch': t_transfer_total / total_batches,
        't_comp_per_batch': t_comp_total / total_batches,
        'total_time_10_epochs': t_end_all - t_start_all,
        'variant': 'unoptimized_sparse'
    }


#Run all the experiments
results = []
for d in datasets:
    for m in models.keys():
        for B in batch_sizes:
            print(f"Running {d} - {m} - B={B} (unoptimized sparse SpMM)")
            try:
                ds = zinc_ds if d == 'zinc' else wikics_ds
                res = run_one(d, m, B, ds)
                if res: 
                    results.append(res)
            except Exception as e:
                print(f"ERROR on {d} {m} B={B}: {e}")
                import traceback
                traceback.print_exc()

df = pd.DataFrame(results)
csv_path = os.path.join(OUT_DIR, "results_unoptimized_sparse.csv")
df.to_csv(csv_path, index=False)

#Plotting function
#To create a detailed timing breakdown plot for one (dataset, model) pair
def save_detailed_breakdown_plot(sub, d, m):
    x = sub.batch_size.values
    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.set_xlabel('Batch Size (log2)')
    ax1.set_ylabel('Time per Batch (s)', color='black')
    ax1.set_xscale('log', base=2)
    
    l1 = ax1.plot(x, sub.t_prep_per_batch, marker='D', color='tab:blue', label='1. CPU Prep (Subgraph/Batching)')
    l2 = ax1.plot(x, sub.t_transfer_per_batch, marker='s', color='tab:orange', label='2. Data Transfer (CPU -> GPU)')
    l3 = ax1.plot(x, sub.t_comp_per_batch, marker='o', color='tab:red', label='3. GPU Compute (Forward/Backward)')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Avg Batch Density', color='tab:green')
    l4 = ax2.plot(x, sub.avg_density, marker='x', linestyle='--', color='tab:green', label='Density')
    ax2.tick_params(axis='y', labelcolor='tab:green')
    
    lns = l1+l2+l3+l4
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper left')
    
    plt.title(f"{d.upper()} - {m.upper()}: Unoptimized Sparse SpMM Timing Breakdown (10 Epochs)")
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, f"plot_unoptimized_breakdown_{d}_{m}.png"), dpi=150)
    plt.close()

for d in datasets:
    for m in models.keys():
        sub = df[(df.dataset == d) & (df.model == m)].sort_values('batch_size')
        if not sub.empty:
            save_detailed_breakdown_plot(sub, d, m)
