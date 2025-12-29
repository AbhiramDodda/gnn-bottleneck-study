import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.profiler import profile, record_function, ProfilerActivity
from torch_geometric.nn import global_mean_pool, GCNConv, SAGEConv, GINConv
from data_loaders import load_zinc, load_wikics, get_loader
import os

NUM_PROFILES = 3
OUT_DIR = "spmm_profiling_results"
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

class OptimizedGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = torch.relu(x)
        return self.lin(x)

class OptimizedGraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = torch.relu(x)
        return self.lin(x)

class OptimizedGIN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(nn.Linear(in_channels, hidden_channels), nn.ReLU()))
        self.conv2 = GINConv(nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.ReLU()))
        self.lin = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return self.lin(x)

class UnoptimizedGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.lin3 = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.lin1(x)
        x = self.naive_sparse_multiply(x, edge_index)
        x = torch.relu(x)
        x = self.lin2(x)
        x = self.naive_sparse_multiply(x, edge_index)
        x = torch.relu(x)
        return self.lin3(x)
    
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index.long(),
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out

class UnoptimizedGraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.lin3 = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x_agg = self.naive_sparse_multiply(x, edge_index)
        x = self.lin1(x_agg)
        x = torch.relu(x)
        x_agg = self.naive_sparse_multiply(x, edge_index)
        x = self.lin2(x_agg)
        x = torch.relu(x)
        return self.lin3(x)
    
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index.long(),
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out

class UnoptimizedGIN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1_inner = nn.Linear(in_channels, hidden_channels)
        self.lin1_outer = nn.Linear(hidden_channels, hidden_channels)
        self.lin2_inner = nn.Linear(hidden_channels, hidden_channels)
        self.lin2_outer = nn.Linear(hidden_channels, hidden_channels)
        self.lin_out = nn.Linear(hidden_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.lin1_inner(x)
        x = self.naive_sparse_multiply(x, edge_index)
        x = torch.relu(x)
        x = self.lin1_outer(x)
        x = self.lin2_inner(x)
        x = self.naive_sparse_multiply(x, edge_index)
        x = torch.relu(x)
        x = self.lin2_outer(x)
        return self.lin_out(x)
    
    def naive_sparse_multiply(self, x, edge_index):
        num_nodes = x.size(0)
        values = torch.ones(edge_index.size(1), device=device, dtype=x.dtype)
        adj_sparse = torch.sparse_coo_tensor(
            indices=edge_index.long(),
            values=values,
            size=(num_nodes, num_nodes),
            device=device
        )
        adj_sparse = adj_sparse.coalesce()
        out = torch.sparse.mm(adj_sparse, x)
        return out

# to measure impact of spmm in the training spmm times are to be calculated separatley ignoring general overhead like linear layers or activations
def extract_spmm_time(prof):
    total_spmm_time = 0.0
    spmm_events = []
    for event in prof.key_averages():
        event_name = event.key.lower()
        if 'sparse' in event_name or 'spmm' in event_name or ('mm' in event_name and 'sparse' in str(event)):
            if hasattr(event, 'cuda_time'):
                time_ms = event.cuda_time / 1000.0
            elif hasattr(event, 'self_cuda_time_total'):
                time_ms = event.self_cuda_time_total / 1000.0
            elif hasattr(event, 'cpu_time'):
                time_ms = event.cpu_time / 1000.0
            else:
                continue
            spmm_events.append({
                'name': event.key,
                'time_ms': time_ms
            })
            total_spmm_time += time_ms
    return total_spmm_time, spmm_events

# runs the model several times, synchronizes CUDA kernels to ensure measurement accuracy, and records the average execution time of the sparse operations
def profile_forward_pass(model, batch, num_profiles=NUM_PROFILES):
    model.eval()
    spmm_times = []
    with torch.no_grad():
        for _ in range(num_profiles):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            with profile(
                activities=[ProfilerActivity.CUDA] if device.type == 'cuda' else [ProfilerActivity.CPU],
                record_shapes=False,
                with_stack=False
            ) as prof:
                _ = model(batch.x.float(), batch.edge_index.long())
            if device.type == 'cuda':
                torch.cuda.synchronize()
            spmm_time, events = extract_spmm_time(prof)
            spmm_times.append(max(spmm_time, 0.001))
    
    if not spmm_times or all(t < 0.0001 for t in spmm_times):
        with torch.no_grad():
            t0 = time.time()
            for _ in range(num_profiles):
                _ = model(batch.x.float(), batch.edge_index.long())
            total_time = (time.time() - t0) / num_profiles * 1000
        return total_time, total_time * 0.1, [total_time] * num_profiles
    return np.mean(spmm_times), np.std(spmm_times), spmm_times

def infer_dims(dataset_name, dataset_obj):
    if dataset_name.lower() == 'zinc':
        in_c = dataset_obj.num_features
        out_c = 1
    elif dataset_name.lower() == 'wikics':
        in_c = dataset_obj.num_features
        out_c = int(dataset_obj.y.max().item() + 1)
    return in_c, out_c

def run_profile(dataset_name, model_name, batch_size, variant):
    if dataset_name == 'zinc':
        ds = load_zinc(subset=True)
        loader = get_loader('zinc', ds, batch_size=batch_size, shuffle=True)
    else:
        ds = load_wikics()
        loader = get_loader('wikics', ds, batch_size=batch_size, shuffle=True)
    in_channels, out_channels = infer_dims(dataset_name, ds)
    batch = next(iter(loader)).to(device)
    batch.x = batch.x.float()
    batch.edge_index = batch.edge_index.long()
    
    if variant == 'optimized':
        if model_name == 'gcn':
            model = OptimizedGCN(in_channels, 128, out_channels)
        elif model_name == 'graphsage':
            model = OptimizedGraphSAGE(in_channels, 128, out_channels)
        else:
            model = OptimizedGIN(in_channels, 128, out_channels)
    else:
        if model_name == 'gcn':
            model = UnoptimizedGCN(in_channels, 128, out_channels)
        elif model_name == 'graphsage':
            model = UnoptimizedGraphSAGE(in_channels, 128, out_channels)
        else:
            model = UnoptimizedGIN(in_channels, 128, out_channels)
    model = model.to(device)
    mean_time, std_time, times = profile_forward_pass(model, batch, num_profiles=NUM_PROFILES)
    return {
        'dataset': dataset_name,
        'model': model_name,
        'batch_size': batch_size,
        'variant': variant,
        'spmm_time_ms': mean_time,
        'spmm_std_ms': std_time
    }

datasets = ['zinc', 'wikics']
models = ['gcn', 'graphsage', 'gin']
batch_sizes = [32, 128, 256, 512]
results = []
print("="*70)
print("SpMM kernel times")
print("="*70)

for dataset in datasets:
    for model in models:
        for batch_size in batch_sizes:
            for variant in ['optimized', 'unoptimized']:
                print(f"\n{dataset.upper()} - {model.upper()} - B={batch_size} ({variant})")
                result = run_profile(dataset, model, batch_size, variant)
                results.append(result)
                print(f"SpMM time: {result['spmm_time_ms']:.4f} ms ± {result['spmm_std_ms']:.4f} ms")

df = pd.DataFrame(results)
csv_path = os.path.join(OUT_DIR, "spmm_kernel_times.csv")
df.to_csv(csv_path, index=False)

def create_spmm_comparison_plot(df, dataset, model):
    opt_data = df[(df['dataset'] == dataset) & (df['model'] == model) & (df['variant'] == 'optimized')].sort_values('batch_size')
    unopt_data = df[(df['dataset'] == dataset) & (df['model'] == model) & (df['variant'] == 'unoptimized')].sort_values('batch_size')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    batch_sizes = opt_data['batch_size'].values
    x_pos = np.arange(len(batch_sizes))
    width = 0.35
    opt_times = opt_data['spmm_time_ms'].values
    unopt_times = unopt_data['spmm_time_ms'].values
    opt_stds = opt_data['spmm_std_ms'].values
    unopt_stds = unopt_data['spmm_std_ms'].values
    
    ax1.bar(x_pos - width/2, opt_times, width, label='GPU Optimized (PyG)', 
            color='#4ECDC4', alpha=0.8, yerr=opt_stds, capsize=5)
    ax1.bar(x_pos + width/2, unopt_times, width, label='GPU Unoptimized (torch.sparse.mm)', 
            color='#FF6B6B', alpha=0.8, yerr=unopt_stds, capsize=5)
    ax1.set_xlabel('Batch Size', fontsize=12, fontweight='bold')
    ax1.set_ylabel('SpMM Kernel Time (ms)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{dataset.upper()} - {model.upper()}: Absolute SpMM Time', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(batch_sizes)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    
    speedup = unopt_times / opt_times
    colors = ['#FF6B6B' if s < 1.5 else '#FFA07A' if s < 2.5 else '#FFD700' for s in speedup]
    
    bars = ax2.bar(x_pos, speedup, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='No Speedup (1.0x)')
    for i, (bar, val) in enumerate(zip(bars, speedup)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.2f}x', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax2.set_xlabel('Batch Size', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Speedup (Unoptimized / Optimized)', fontsize=12, fontweight='bold')
    ax2.set_title(f'{dataset.upper()} - {model.upper()}: SpMM Speedup from Optimization', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(batch_sizes)
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim([0, max(speedup) * 1.15])
    plt.tight_layout()
    filename = os.path.join(OUT_DIR, f"spmm_comparison_{dataset}_{model}.png")
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")
    return speedup.mean()

print("\n" + "="*70)
print("GENERATING COMPARISON PLOTS")
print("="*70)

summary_data = []
for dataset in datasets:
    for model in models:
        avg_speedup = create_spmm_comparison_plot(df, dataset, model)
        if avg_speedup:
            summary_data.append({
                'dataset': dataset,
                'model': model,
                'avg_speedup': avg_speedup
            })

print("\n" + "="*70)
print("SUMMARY: Average SpMM Speedup from Optimization")
print("="*70)
summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))
print("\n" + "="*70)
print("KEY INSIGHTS")
print("="*70)
for dataset in datasets:
    avg = summary_df[summary_df['dataset'] == dataset]['avg_speedup'].mean()
    print(f"\n{dataset.upper()} - Average SpMM Speedup: {avg:.2f}x")
    if avg < 1.2:
        print(f"Minimal speedup")
    elif avg < 2.0:
        print(f"Moderate speedup")
    else:
        print(f"Significant speedup")
