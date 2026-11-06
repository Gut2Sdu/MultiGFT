import torch
import torch.nn as nn
import torch.nn.functional as F
import MultiGFT.function
import importlib
from itertools import combinations

importlib.reload(MultiGFT.function)
from MultiGFT.function import *

def cosine_sim(x, y):
    x = x / torch.norm(x, dim=1, keepdim=True)
    y = y / torch.norm(y, dim=1, keepdim=True)
    sim = torch.matmul(x, torch.transpose(y, 0, 1))
    return sim
    

def off_diagonal(x):
    n, m = x.shape
    x = (x - x.mean(0)) / (x.std(0) + 1e-5)
    cov = (x.T @ x) / n
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag ** 2).sum() / (m * (m - 1))


def cross_entropy_loss_with_label_smoothing2(outputs, targets, smoothing=0.1, eps=1e-6):
    n_class = outputs.size(1)
    mask = targets > 0
    valid_targets = targets[mask]

    class_counts = torch.bincount(valid_targets, minlength=n_class).float()
    class_freq = class_counts / (class_counts.sum() + eps)
    inv_sqrt_freq = 1.0 / torch.sqrt(class_freq + eps)
    class_weights = inv_sqrt_freq / inv_sqrt_freq.sum() * n_class
    class_weights[0] = 0 
    one_hot = torch.zeros_like(outputs).scatter_(1, targets.unsqueeze(1), 1)
    one_hot = one_hot * (1 - smoothing) + (1 - one_hot) * smoothing / (n_class - 1)
    log_probs = F.log_softmax(outputs, dim=1)
    loss = -one_hot * log_probs
    loss = torch.sum(loss, dim=1)
    sample_weights = class_weights[targets]
    loss = loss * sample_weights

    return loss[mask].sum() / mask.sum()


def spatial_consistency_loss(logits, edge_index):
    probs = F.softmax(logits, dim=1)
    row, col = edge_index
    p_i = probs[row]
    p_j = probs[col]
    kl_ij = F.kl_div(p_i.log(), p_j, reduction='none').sum(dim=1)
    kl_ji = F.kl_div(p_j.log(), p_i, reduction='none').sum(dim=1)
    loss = ((kl_ij + kl_ji) / 2).mean()

    return loss

def spatial_consistency_loss_LT(logits, edge_index, num_sample_edges=500000):

    probs = F.softmax(logits, dim=1)
    row, col = edge_index
    E = row.shape[0]
    if E > num_sample_edges:
        idx = torch.randperm(E,device=row.device)[:num_sample_edges]
        row = row[idx]
        col = col[idx]
    p_i = probs[row]
    p_j = probs[col]
    kl_ij = F.kl_div(p_i.log(),p_j,reduction='none').sum(1)
    kl_ji = F.kl_div(p_j.log(),p_i,reduction='none').sum(1)

    return ((kl_ij + kl_ji) * 0.5).mean()

def bbknn_loss(x1, ref_number, tar_number, k=5): #, cutoff=0.3
    
    ref = x1[:ref_number]
    tar = x1[ref_number:]
    ref = F.normalize(ref, dim=1)
    tar = F.normalize(tar, dim=1)
    def get_topk_avg(sim_matrix, cutoff):
        sim_matrix_masked = sim_matrix.clone()
        sim_matrix_masked[sim_matrix_masked < cutoff] = float('-inf')
        topk_vals = torch.topk(sim_matrix_masked, k=k, dim=1).values
        valid_mask = torch.isfinite(topk_vals)
        valid_vals = topk_vals[valid_mask]
        if valid_vals.numel() == 0:
            return torch.tensor(0.0, device=sim_matrix.device)
        return valid_vals.mean()
    sim_tar2ref = torch.matmul(tar, ref.T) 
    sim_ref2tar = torch.matmul(ref, tar.T) 
    cutoff = max(0.6 * sim_tar2ref.max(), 0.6)
    loss_tar = 1.0 - get_topk_avg(sim_tar2ref, cutoff)
    loss_ref = 1.0 - get_topk_avg(sim_ref2tar, cutoff)

    return 0.5 * (loss_tar + loss_ref)
    
def compute_rna_centre(rna_embedding, rna_label):
    unique_labels = torch.unique(rna_label)
    rna_mean = torch.zeros((len(unique_labels), rna_embedding.shape[1]), device=rna_embedding.device)
    for i, label in enumerate(unique_labels):
        rna_mean[i] = rna_embedding[rna_label == label].mean(dim=0)
    return rna_mean


def ref_embedding(embedding, rna_label):
    unique_labels = rna_label.unique()
    num_unique_labels = unique_labels.size(0)
    loss = 0.0
    for label in unique_labels:
        rna_id = embedding[rna_label == label]
        if rna_id.size(0) > 1:  
            loss += rna_id.std(dim=0).mean()
    if num_unique_labels > 0:
        loss /= num_unique_labels
    return loss


def sim_cluster(embedding,rna_label):
    rna_sort_label = getIdx(rna_label)
    dist_mean = torch.zeros(rna_label.unique().size()[0],rna_label.unique().size()[0])
    loss = 0
    for i in range(len(rna_sort_label)):
        rna_id = embedding[rna_sort_label[i],:]
        if rna_id.size()[0]>1:
            loss = loss + rna_id.std(dim=0).mean()
    loss = loss/len(rna_sort_label)
    return loss

    
def cluster_dist(x1, ref_number, all_labels):
    valid_mask = all_labels[:ref_number] > 0
    ref_label = all_labels[:ref_number][valid_mask]
    ref_batch = x1[:ref_number][valid_mask]
    tar_batch = x1[ref_number:]
    ref_mean = compute_rna_centre(ref_batch, ref_label)
    cluster_cos = cosine_sim(ref_mean,ref_mean)
    mask = ~torch.eye(cluster_cos.size(0), dtype=torch.bool, device=cluster_cos.device)
    off_diag = cluster_cos[mask]
    if len(ref_label.unique()) > 3:
        loss = off_diag.abs().mean() + sim_cluster(ref_batch, ref_label)
    else:
        loss = off_diag.abs().mean()
    return loss


def cross_slice_alignment_loss(x1, adata_slice, k=3, cutoff=0.2):
    device = x1.device
    if adata_slice.device != device:
        adata_slice = adata_slice.to(device)
    slices = torch.unique(adata_slice)
    loss_total = torch.tensor(0.0, device=device)
    count = 0
    x1 = F.normalize(x1, dim=1)

    for s in slices:
        idx_cur = (adata_slice == s).nonzero(as_tuple=True)[0]
        if idx_cur.numel() == 0:
            continue
        emb_cur = x1[idx_cur]

        unique_rest = [u for u in slices if u != s]
        loss_slice = torch.tensor(0.0, device=device)
        sub_count = 0

        for s_other in unique_rest:
            idx_other = (adata_slice == s_other).nonzero(as_tuple=True)[0]
            if idx_other.numel() == 0:
                continue
            emb_other = x1[idx_other]
            sim_sub = torch.matmul(emb_cur, emb_other.T)

            topk_vals = torch.topk(sim_sub, k=min(k, sim_sub.size(1)), dim=1).values
            mask = topk_vals > cutoff
            if not mask.any():
                continue
            valid_vals = topk_vals[mask]
            mean_sim = valid_vals.mean()

            loss_slice = loss_slice + (1.0 - mean_sim)
            sub_count += 1

        if sub_count > 0:
            loss_total = loss_total + loss_slice / float(sub_count)
            count += 1

    return loss_total / float(count) if count > 0 else torch.tensor(0.0, device=device)



def cross_slice_alignment_loss_LT(x1, adata_slice, k=3, cutoff=0.2, sample_size=5000):
    
    device = x1.device
    if adata_slice.device != device:
        adata_slice = adata_slice.to(device)
    x1 = F.normalize(x1, dim=1)
    slices = torch.unique(adata_slice)
    loss_total = 0.0
    count = 0
    for s in slices:
        idx_cur = (adata_slice == s).nonzero(as_tuple=True)[0]
        if idx_cur.numel() == 0:
            continue
        if idx_cur.numel() > sample_size:
            idx_cur = idx_cur[torch.randperm(idx_cur.numel(), device=device)[:sample_size]]
        emb_cur = x1[idx_cur]
        loss_slice = 0.0
        sub_count = 0

        for s_other in slices:
            if s_other == s:
                continue
            idx_other = (adata_slice == s_other).nonzero(as_tuple=True)[0]
            if idx_other.numel() == 0:
                continue

            if idx_other.numel() > sample_size:
                idx_other = idx_other[torch.randperm(idx_other.numel(), device=device)[:sample_size]]
            emb_other = x1[idx_other]

            sim_sub = torch.matmul(emb_cur, emb_other.T)
            topk_vals = torch.topk(sim_sub,k=min(k, sim_sub.size(1)),dim=1).values
            mask = topk_vals > cutoff
            if mask.any():
                valid_vals = topk_vals[mask]
                mean_sim = valid_vals.mean()
                loss_slice += (1.0 - mean_sim)
                sub_count += 1
        if sub_count > 0:
            loss_total += loss_slice / sub_count
            count += 1

    if count == 0:
        return torch.tensor(0.0, device=device)

    return loss_total / count
