import torch
from torch_geometric.datasets import ZINC, WikiCS
from torch_geometric.loader import DataLoader
import os

def load_zinc(subset=True, root='data/ZINC'):
    ds = ZINC(root=root, subset=subset, split='train')
    return ds

def load_wikics(root='data/WikiCS'):
    ds = WikiCS(root=root)
    return ds[0]

# Structures of zinc and wikics are different, so loading and splitting them into batches is handled by get loader
# zinc has multiple small sub graphs in the dataset, so for a single batch multiple small graphs are bundled together
# for wikics it is a single graph, so subgraph method is used
def get_loader(dataset_name, dataset_obj, batch_size=32, shuffle=True):
    if dataset_name.lower() == 'zinc':
        return DataLoader(dataset_obj, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    elif dataset_name.lower() == 'wikics':
        indices = torch.arange(dataset_obj.num_nodes)
        
        class WikiCSLoader:
            def __init__(self, data, batch_size, indices):
                self.data = data
                self.batch_size = batch_size
                self.indices = indices
            
            def __iter__(self):
                perm = torch.randperm(len(self.indices))
                shuffled_indices = self.indices[perm]

                for i in range(0, len(shuffled_indices), self.batch_size):
                    batch_idx = shuffled_indices[i:i + self.batch_size]
                    batch = self.data.subgraph(batch_idx)
                    yield batch
            def __len__(self):
                return (len(self.indices) + self.batch_size - 1) // self.batch_size
        return WikiCSLoader(dataset_obj, batch_size, indices)
