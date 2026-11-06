import torch
from torch.optim import Adam
from torch_geometric.data import DataLoader
import torch.nn.functional as F
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from MultiGFT.function import *
import importlib
import MultiGFT.loss
import torch.nn as nn
import anndata

importlib.reload(MultiGFT.loss)
from MultiGFT.loss import *

importlib.reload(MultiGFT.function)
from MultiGFT.function import *

def train(model, train_loader, ref_number, tar_number, optimizer, config, scheduler = None):
    set_random_seed(12345)
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(config.device)
        optimizer.zero_grad()
        output, x_reconstruct, x1 = model(data.x, data.edge_index)

        if config.ref_resolution=='spot':
            
            loss_cls  = cross_entropy_loss_with_label_smoothing2(output, data.y)
            loss_spa = spatial_consistency_loss(x1, data.edge_index)
            loss_fea = 0.5 * off_diagonal(x1) + 0.05 * torch.mean(torch.abs(x1)) - 0.1 * x1.std(dim=0).mean() #
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            loss_batch = 0.3 * bbknn_loss(x1, ref_number, tar_number, k=8) + 0.1 * cluster_dist(x1, ref_number, data.y)
            
            loss_reg = 0
            for param in model.parameters():
                loss_reg += torch.mean(abs(param))
            
            loss = 0.5 * loss_cls + loss_recon + 0.75 * loss_spa + loss_fea + loss_batch + 0.1 * loss_reg #
            
        else:
            
            loss_cls  = cross_entropy_loss_with_label_smoothing2(output, data.y)
            loss_spa = spatial_consistency_loss(x1, data.edge_index)
            loss_fea = 0.2 * off_diagonal(x1) + 0.05 * torch.mean(torch.abs(x1)) - 0.5 * x1.std(dim=0).mean() #
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            loss_batch = 0.3 * bbknn_loss(x1, ref_number, tar_number, k=3) + 0.3 * cluster_dist(x1, ref_number, data.y)

            loss_reg = 0
            for param in model.parameters():
                loss_reg += torch.mean(abs(param))

            loss = loss_cls + 0.75 * loss_recon + 0.2 * loss_spa + loss_batch + loss_fea + 0.01 * loss_reg
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if scheduler is not None:
            scheduler.step()
        
    return total_loss / len(train_loader)


def evaluate(model, train_loader, config, all_spot_number, ref_number, data_name =  None):
    model.eval()
    predictions = []
    true_labels = []
    embeddings = []

    with torch.no_grad():
        for data in train_loader:
            output,_,x1 = model(data.x, data.edge_index)

            tar_clss_core = torch.softmax(output,dim=1)
            tar_clss_core = tar_clss_core[ref_number:,:]
            embeddings.append(x1)
            if config.tar_labels == True:
                true_labels.append(data.y)

    ref_embeddings = x1[0:ref_number,:].detach().cpu().numpy()
    tar_embeddings = x1[ref_number:,:].detach().cpu().numpy()
    ref_label = data.y[0:ref_number].detach().cpu().numpy()
    neighbors = 20
    neigh = KNeighborsClassifier(n_neighbors=neighbors)
    neigh.fit(ref_embeddings, ref_label)
    top10_Dist, top10_neighbors = neigh.kneighbors(tar_embeddings, neighbors) 
    a = 0.5
    b = 0.5
    tar_Kscore = compute_Kscore(top10_neighbors,ref_label)
    tar_Dscore = compute_Dscore(ref_label,tar_embeddings,ref_embeddings)
    
    if (len(set(ref_label)) == output.shape[1] - 1):
        tar_clss_core = tar_clss_core[:, 1:]
        
    if config.ref_resolution=='spot':
        tar_score = 0.5 * (a*tar_Kscore + b*tar_Dscore) + 0.5 * np.array(tar_clss_core.detach().cpu())
    else:
        tar_score = 0.2 * (a*tar_Kscore + b*tar_Dscore) + 0.8 * np.array(tar_clss_core.detach().cpu())

    if min(ref_label) == 0:
        tar_score = tar_score[:, 1:]
        tar_pre_labels = tar_score.argmax(1) + 1
    else:
        tar_pre_labels = tar_score.argmax(1) + 1

    embeddings = torch.cat(embeddings, dim=0)
    data_name = data_name
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)
    embedding_filename = f"./output/{data_name}_embeddings.txt"
    np.savetxt(embedding_filename, embeddings.cpu().numpy(), fmt="%.6f")
    
    return tar_pre_labels, tar_Dscore



def train_multi(model, train_loader, adata_slice, optimizer, data_resolution, device, scheduler = None):
    set_random_seed(12345)
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        x_reconstruct, x1 = model(data.x, data.edge_index, adata_slice)

        if data_resolution=='spot':
            
            loss_spa = spatial_consistency_loss(x1, data.edge_index)
            loss_fea = 0.5 * off_diagonal(x1) + 0.05 * torch.mean(torch.abs(x1)) - 0.1 * x1.std(dim=0).mean()
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            loss_align = cross_slice_alignment_loss(x1, adata_slice, k=8, cutoff=0.5)
            
            loss_reg = 0 
            for param in model.parameters():
                loss_reg += torch.mean(abs(param))
            
            loss = loss_recon + 0.5 * loss_spa + loss_fea + 0.1 * loss_align + 0.1 * loss_reg
            
        else:
            
            loss_spa = spatial_consistency_loss(x1, data.edge_index)
            loss_fea = 0.5 * off_diagonal(x1) + 0.05 * torch.mean(torch.abs(x1)) - 0.1 * x1.std(dim=0).mean() 
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            loss_align = cross_slice_alignment_loss(x1, adata_slice, k=8, cutoff=0.5)
            
            loss_reg = 0
            for param in model.parameters():
                loss_reg += torch.mean(abs(param))
            
            loss = loss_recon + 0.5 * loss_spa + loss_fea + 0.1 * loss_align + 0.1 * loss_reg
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if scheduler is not None:
            scheduler.step()
        
    return total_loss / len(train_loader)


def evaluate_multi(model, train_loader, adata_slice, data_name, plot=True):

    model.eval()
    all_recons = []
    all_embeds = []

    with torch.no_grad():
        for data in train_loader:
            x_reconstruct, x1 = model(data.x, data.edge_index, adata_slice)
            all_recons.append(x_reconstruct)
            all_embeds.append(x1)
    adata_rec = torch.cat(all_recons, dim=0)
    adata_emb = torch.cat(all_embeds, dim=0)
    adata_rec_np = adata_rec.detach().cpu().numpy()
    adata_emb_np = adata_emb.detach().cpu().numpy()
    adata_rec = anndata.AnnData(X=adata_rec_np)
    adata_emb = anndata.AnnData(X=adata_emb_np)
    if isinstance(adata_slice, pd.Series) or isinstance(adata_slice, pd.Categorical):
        adata_rec.obs['orig_slice'] = adata_slice.astype(str).values
        adata_emb.obs['orig_slice'] = adata_slice.astype(str).values
    else:
        adata_slice_cpu = adata_slice.detach().cpu().numpy() if torch.is_tensor(adata_slice) else np.array(adata_slice)
        adata_rec.obs['orig_slice'] = [str(x) for x in adata_slice_cpu]
        adata_emb.obs['orig_slice'] = [str(x) for x in adata_slice_cpu]
    os.makedirs("./output_multi", exist_ok=True)
    np.savetxt(f"./output_multi/{data_name}_embeddings.txt", adata_emb_np, fmt="%.6f")

    if plot:
        sc.settings.figdir = "./output_multi/figure_gat/"
        sc.pp.pca(adata_emb, random_state=12345)
        sc.pp.neighbors(adata_emb, random_state=12345)
        sc.tl.umap(adata_emb, random_state=12345)
        sc.pl.umap(
            adata_emb,
            color='orig_slice',
            title=f"{data_name}_gat",
            save=f".{data_name}_gat.pdf"
        )

    return adata_rec, adata_emb


def train_multi_LT(model,train_loader,adata_slice,adata_cluster,ref_mask,optimizer,data_resolution,device,config,scheduler=None):
    set_random_seed(12345)
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        x_reconstruct, x1, cluster_logits = model(data.x,data.edge_index,adata_slice)

        if data_resolution=='spot':

            loss_cls = cross_entropy_loss_with_label_smoothing2(cluster_logits[ref_mask],adata_cluster[ref_mask])
            loss_spa = spatial_consistency_loss_LT(x1, data.edge_index)
            loss_fea = 0.5 * off_diagonal(x1) + 0.05 * torch.mean(torch.abs(x1)) - 0.1 * x1.std(dim=0).mean() #
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            loss_align = cross_slice_alignment_loss(x1, adata_slice, k=8, cutoff=0.5) #(x1, adata_slice, k=8, cutoff=0.5)
            
            loss_reg = 0
            for param in model.parameters():
                loss_reg += torch.mean(abs(param))
            
            loss = loss_cls + loss_recon + 0.5 * loss_spa + loss_fea + 0.1 * loss_align + 0.1 * loss_reg
            
        else:
            loss_cls = cross_entropy_loss_with_label_smoothing2(cluster_logits[ref_mask],adata_cluster[ref_mask])
            loss_spa = spatial_consistency_loss_LT(x1, data.edge_index, num_sample_edges=500000)
            loss_fea = 0.01 * off_diagonal(x1) + 0.001 * torch.mean(torch.abs(x1)) - 0.01 * x1.std(dim=0).mean() #
            loss_recon = F.mse_loss(x_reconstruct, data.x)
            # loss_align = cross_slice_alignment_loss_LT(x1, adata_slice, k=8, cutoff=0.5, sample_size=5000) #(x1, adata_slice, k=8, cutoff=0.5)
            
            # loss_reg = 0 # L2正则化项
            # for param in model.parameters():
            #     loss_reg += torch.mean(abs(param))
            
            loss = loss_cls + 0.1 * loss_spa + 0.01 * loss_recon + loss_fea
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if scheduler is not None:
            scheduler.step()
        
    return total_loss / len(train_loader)

def evaluate_multi_LT(model, train_loader, adata_slice, adata_cluster, ref_mask, config, data_name=None):

    model.eval()
    predictions = []
    true_labels = []
    embeddings = []
    with torch.no_grad():
        for data in train_loader:
            data = data.to(next(model.parameters()).device)
            x_reconstruct, x1, cluster_logits = model(data.x, data.edge_index, adata_slice)
            tar_clss_core = torch.softmax(cluster_logits, dim=1)[~ref_mask, :]
            embeddings.append(x1)
            if config.tar_labels:
                true_labels.append(adata_cluster[~ref_mask])

    ref_embeddings = x1[ref_mask, :].detach().cpu().numpy()
    tar_embeddings = x1[~ref_mask, :].detach().cpu().numpy()
    ref_label = adata_cluster[ref_mask].detach().cpu().numpy()
    
    invalid_mask = (ref_label == np.iinfo(np.int64).min) | np.isnan(ref_label.astype(float))
    if np.any(invalid_mask):
        print(f"[Warning] remove invalid ref labels: {invalid_mask.sum()}")
        ref_embeddings = ref_embeddings[~invalid_mask]
        ref_label = ref_label[~invalid_mask]

    neighbors = 20
    neigh = KNeighborsClassifier(n_neighbors=neighbors)
    neigh.fit(ref_embeddings, ref_label)

    top10_Dist, top10_neighbors = neigh.kneighbors(tar_embeddings, neighbors)

    a = 0.5
    b = 0.5

    tar_Kscore = compute_Kscore(top10_neighbors, ref_label)
    tar_Dscore = compute_Dscore(ref_label, tar_embeddings, ref_embeddings)

    if len(set(ref_label)) == cluster_logits.shape[1] - 1:
        tar_clss_core = tar_clss_core[:, 1:]

    if config.data_resolution == 'spot':
        tar_score = 0.5 * (a * tar_Kscore + b * tar_Dscore) + 0.5 * tar_clss_core.detach().cpu().numpy()
    else:
        tar_score = 0.2 * (a * tar_Kscore + b * tar_Dscore) + 0.8 * tar_clss_core.detach().cpu().numpy()

    tar_pre_labels = tar_score.argmax(1)
    embeddings = torch.cat(embeddings, dim=0)

    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)
    embedding_filename = f"./output/{data_name}_embeddings.txt"
    np.savetxt(embedding_filename, embeddings.cpu().numpy(), fmt="%.6f")

    tar_pre_labels_filename = os.path.join(output_dir, f"{data_name}_tar_pre_labels.txt")
    np.savetxt(tar_pre_labels_filename, tar_pre_labels, fmt="%d")
    tar_Dscore_filename = os.path.join(output_dir, f"{data_name}_tar_Dscore.txt")
    np.savetxt(tar_Dscore_filename, tar_Dscore, fmt="%.6f")
    
    return tar_pre_labels, tar_Dscore