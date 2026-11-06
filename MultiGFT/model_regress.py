import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, ref_number, tar_number, num_heads=3):
        super(GATModel, self).__init__()

        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, concat=True)
        self.fc = nn.Linear(hidden_dim * num_heads, output_dim)
        self.decoder = nn.Linear(hidden_dim * num_heads, input_dim)

        init_ref = torch.randn(1, hidden_dim * num_heads) * 0.75
        init_tar = torch.randn(1, hidden_dim * num_heads) * 0.75
        self.batch_ref = nn.Parameter(init_ref.repeat(ref_number, 1))
        self.batch_tar = nn.Parameter(init_tar.repeat(tar_number, 1))
        self.ref_number = ref_number
        self.tar_number = tar_number

    def forward(self, x0, edge_index):

        x1 = torch.tanh(self.gat1(x0, edge_index))
        batch_matrix = torch.cat([self.batch_ref, self.batch_tar], dim=0)
        x_reconstruct = self.decoder(x1 + batch_matrix)
        x2 = self.fc(x1)

        return x2, x_reconstruct, x1



class GATModel_multi(nn.Module):
    def __init__(self, input_dim, hidden_dim, slice_label, num_heads=4):
        super(GATModel_multi, self).__init__()

        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, concat=True)
        self.decoder = nn.Linear(hidden_dim * num_heads, input_dim)

        unique_slices = torch.unique(slice_label)
        self.slice_names = unique_slices
        self.n_slices = len(unique_slices)

        self.slice_embeddings = nn.ParameterDict({
            str(s.item()): nn.Parameter(torch.randn(1, hidden_dim * num_heads) * 0.75)
            for s in unique_slices
        })

    def forward(self, x, edge_index, slice_label):

        x1 = torch.tanh(self.gat1(x, edge_index))
        batch_matrix = torch.zeros_like(x1)
        for s in self.slice_names:
            s_mask = (slice_label == s)
            batch_matrix[s_mask] = self.slice_embeddings[str(s.item())].expand(s_mask.sum(), -1)
        x_reconstruct = self.decoder(x1 + batch_matrix)
        
        return x_reconstruct, x1


class GATModel_multi_LT(nn.Module):

    def __init__(self,input_dim,hidden_dim,slice_label,n_cluster,num_heads=4):
        super().__init__()
        self.gat1 = GATConv(input_dim,hidden_dim,heads=num_heads,concat=True)
        latent_dim = hidden_dim * num_heads
        self.decoder = nn.Linear(latent_dim,input_dim)
        self.classifier = nn.Linear(latent_dim,n_cluster)
        unique_slices = torch.unique(slice_label)
        self.slice_names = unique_slices
        self.n_slices = len(unique_slices)

        self.slice_embeddings = nn.ParameterDict({
            str(s.item()):
            nn.Parameter(
                torch.randn(1, latent_dim) * 0.75
            )
            for s in unique_slices
        })

    def forward(self,x,edge_index,slice_label):

        x1 = torch.tanh(self.gat1(x, edge_index))
        batch_matrix = torch.zeros_like(x1)
        for s in self.slice_names:
            s_mask = (slice_label == s)
            batch_matrix[s_mask] = (self.slice_embeddings[str(s.item())].expand(s_mask.sum(),-1))

        x_reconstruct = self.decoder(x1 + batch_matrix)
        cluster_logits = self.classifier(x1)

        return x_reconstruct, x1, cluster_logits