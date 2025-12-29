import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

opt = pd.read_csv('experiment_outputs_detailed_timing/results_optimized_gpu.csv')
unopt = pd.read_csv('experiment_outputs_no_spmm_optimization/results_unoptimized_sparse.csv')
cpu = pd.read_csv('experiment_outputs_cpu_only/results_cpu_only.csv')
OUT_DIR = "analysis_plots"
os.makedirs(OUT_DIR, exist_ok=True)

# we had experimental results saved in various csv files and wanted to use the data to caculate sppedup insead if running the experiments again
def create_speedup_and_breakdown_plot(opt_df, unopt_df, cpu_df, dataset, model):
    opt_sub = opt_df[(opt_df['dataset'] == dataset) & (opt_df['model'] == model)].sort_values('batch_size')
    unopt_sub = unopt_df[(unopt_df['dataset'] == dataset) & (unopt_df['model'] == model)].sort_values('batch_size')
    cpu_sub = cpu_df[(cpu_df['dataset'] == dataset) & (cpu_df['model'] == model)].sort_values('batch_size')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    batch_sizes = opt_sub['batch_size'].values
    x_pos = np.arange(len(batch_sizes))
    
    # sppedup calculation is done here
    opt_times = opt_sub['t_comp_per_batch'].values
    unopt_times = unopt_sub['t_comp_per_batch'].values
    spmm_speedup = unopt_times / opt_times
    cpu_times = cpu_sub['t_comp_per_batch'].values
    gpu_vs_cpu_speedup = cpu_times / opt_times
    width = 0.35
    ax1.bar(x_pos - width/2, spmm_speedup, width, label='GPU Unopt vs GPU Opt (SpMM Impact)', color='#FF6B6B', alpha=0.8)
    ax1.bar(x_pos + width/2, gpu_vs_cpu_speedup, width, label='CPU vs GPU Opt (GPU Impact)', color='#4ECDC4', alpha=0.8)
    ax1.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='No Speedup (1.0x)')
    ax1.set_xlabel('Batch Size (log2)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Speedup Factor (higher = better)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{dataset.upper()} - {model.upper()}: Speedup Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'2^{int(np.log2(b))}' for b in batch_sizes], rotation=45)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, max(gpu_vs_cpu_speedup.max(), 5)])
    opt_sub_copy = opt_sub.copy()
    opt_sub_copy['total'] = opt_sub_copy['t_prep_per_batch'] + opt_sub_copy['t_transfer_per_batch'] + opt_sub_copy['t_comp_per_batch']
    opt_sub_copy['prep_pct'] = (opt_sub_copy['t_prep_per_batch'] / opt_sub_copy['total']) * 100
    opt_sub_copy['transfer_pct'] = (opt_sub_copy['t_transfer_per_batch'] / opt_sub_copy['total']) * 100
    opt_sub_copy['compute_pct'] = (opt_sub_copy['t_comp_per_batch'] / opt_sub_copy['total']) * 100
    ax2.bar(x_pos, opt_sub_copy['prep_pct'], label='CPU Prep', color='#95E1D3', alpha=0.9)
    ax2.bar(x_pos, opt_sub_copy['transfer_pct'], bottom=opt_sub_copy['prep_pct'],
            label='Data Transfer', color='#F38181', alpha=0.9)
    ax2.bar(x_pos, opt_sub_copy['compute_pct'],
            bottom=opt_sub_copy['prep_pct'] + opt_sub_copy['transfer_pct'],
            label='GPU Compute', color='#AA96DA', alpha=0.9)
    ax2.set_xlabel('Batch Size (log2)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Time Percentage (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'{dataset.upper()} - {model.upper()}: Time Breakdown (GPU Optimized)', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'2^{int(np.log2(b))}' for b in batch_sizes], rotation=45)
    ax2.set_ylim([0, 100])
    ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    filename = os.path.join(OUT_DIR, f"speedup_breakdown_{dataset}_{model}.png")
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    return {
        'dataset': dataset,
        'model': model,
        'spmm_speedup_avg': spmm_speedup.mean(),
        'gpu_vs_cpu_speedup_avg': gpu_vs_cpu_speedup.mean(),
        'compute_pct_avg': opt_sub_copy['compute_pct'].mean(),
        'transfer_pct_avg': opt_sub_copy['transfer_pct'].mean(),
        'prep_pct_avg': opt_sub_copy['prep_pct'].mean(),
    }

metrics_list = []
for dataset in ['zinc', 'wikics']:
    for model in ['gcn', 'graphsage', 'gin']:
        print(f"\n{dataset.upper()} - {model.upper()}:")
        metrics = create_speedup_and_breakdown_plot(opt, unopt, cpu, dataset, model)
        if metrics:
            metrics_list.append(metrics)

print("summary table")
print("="*70)
metrics_df = pd.DataFrame(metrics_list)
print("\n" + metrics_df.to_string(index=False))
metrics_df.to_csv(os.path.join(OUT_DIR, 'summary_metrics.csv'), index=False)

for dataset in ['zinc', 'wikics']:
    avg = metrics_df[metrics_df['dataset'] == dataset]['spmm_speedup_avg'].mean()
    print(f"   {dataset.upper()}: {avg:.2f}x speedup")

for dataset in ['zinc', 'wikics']:
    avg = metrics_df[metrics_df['dataset'] == dataset]['gpu_vs_cpu_speedup_avg'].mean()
    print(f"   {dataset.upper()}: {avg:.1f}x speedup")

print(f"\nAverage Time Breakdown (GPU Optimized):")
avg_compute = metrics_df['compute_pct_avg'].mean()
avg_transfer = metrics_df['transfer_pct_avg'].mean()
avg_prep = metrics_df['prep_pct_avg'].mean()
print(f"Compute:  {avg_compute:.1f}%")
print(f"Transfer: {avg_transfer:.1f}%")
print(f"Prep:     {avg_prep:.1f}%")
bottleneck = max([avg_compute, avg_transfer, avg_prep])
