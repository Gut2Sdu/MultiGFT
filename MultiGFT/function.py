import pdb
import scanpy as sc
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist,squareform
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix, block_diag
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import scipy.sparse.linalg as linalg
import SpaGFT as spg
from kneed import KneeLocator
import random
import torch
import os
import anndata
import pandas as pd
import mygene
import numpy as np
from scipy import io
import pandas as pd
import torch.nn as nn
import math
from matplotlib.pyplot import rc_context
import re
import torch.optim as optim
from tqdm.autonotebook import trange
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import glob
from scipy.sparse import issparse

def filter_genes_by_cell_count(adata_ref, adata_tar, min_cells=20, max_pct=0.99):
    
    gene_counts_ref = np.sum(adata_ref.X > 0, axis=0).A1
    gene_counts_tar = np.sum(adata_tar.X > 0, axis=0).A1 
    total_gene_counts = gene_counts_ref + gene_counts_tar

    total_gene_counts = gene_counts_ref + gene_counts_tar 
    total_cells = adata_ref.shape[0] + adata_tar.shape[0]
    gene_expression_ratio = total_gene_counts / total_cells

    high_quality_genes = (total_gene_counts >= min_cells) & (gene_expression_ratio <= max_pct)
    
    return high_quality_genes

def data_preprocessing(config):

    adata_ref = sc.read(config.ref_folder)
    adata_tar = sc.read(config.tar_folder)
    common_genes = adata_ref.var_names.intersection(adata_tar.var_names)
    adata_ref = adata_ref[:, common_genes]
    adata_tar = adata_tar[:, common_genes]
    adata_ref_com = adata_ref.copy()
    adata_tar_com = adata_tar.copy()
    high_quality_genes = filter_genes_by_cell_count(adata_ref,adata_tar, min_cells=20, max_pct=0.99)
    
    if adata_ref_com.X.shape[1] < 2000:

        adata_ref = adata_ref[:, high_quality_genes]
        adata_tar = adata_tar[:, high_quality_genes]
        sc.pp.normalize_total(adata_ref)
        sc.pp.log1p(adata_ref)
        sc.pp.normalize_total(adata_tar)
        sc.pp.log1p(adata_tar)
        adata_ref_sub = adata_ref[(adata_ref.obs[config.Domian_labels].notna()) & (adata_ref.obs[config.Domian_labels] != 'nan'), :]
        min_cells = 2
        group_counts = adata_ref_sub.obs[config.Domian_labels].value_counts()
        valid_groups = group_counts[group_counts >= min_cells].index.tolist()
        adata_ref_sub = adata_ref_sub[adata_ref_sub.obs[config.Domian_labels].isin(valid_groups)].copy()
        if len(valid_groups) > 1:
            sc.tl.rank_genes_groups(adata_ref_sub, groupby=config.Domian_labels, method='wilcoxon', n_genes=30) #50, 10
        clusters = adata_ref_sub.obs[config.Domian_labels].cat.categories
        de_genes = []
        for cluster in clusters:
            de_genes.extend(adata_ref_sub.uns['rank_genes_groups']['names'][cluster][:30]) 
        de_genes = list(set(de_genes))
        sc.pp.highly_variable_genes(adata_ref, flavor='seurat', n_top_genes=10)
        sc.pp.highly_variable_genes(adata_tar, flavor='seurat', n_top_genes=10)
        hvg_union = list(set(adata_ref.var[adata_ref.var['highly_variable']].index).union(set(adata_tar.var[adata_tar.var['highly_variable']].index)))
        (ratio_low_ref, ratio_high_ref) = spg.gft.determine_frequency_ratio(adata_ref, ratio_neighbors=1, spatial_info=['x', 'y']) # 空间可变基因
        (ratio_low_tar, ratio_high_tar) = spg.gft.determine_frequency_ratio(adata_tar, ratio_neighbors=1, spatial_info=['x', 'y'])
        gene_df_ref = spg.detect_svg(adata_ref, spatial_info=['x', 'y'], 
                                     ratio_low_freq=ratio_low_ref, ratio_high_freq=ratio_high_ref, ratio_neighbors=1, filter_peaks=True, S=6)
        gene_df_tar = spg.detect_svg(adata_tar, spatial_info=['x', 'y'], 
                                     ratio_low_freq=ratio_low_tar, ratio_high_freq=ratio_high_tar, ratio_neighbors=1, filter_peaks=True, S=6)
        svg_ref = gene_df_ref[gene_df_ref.cutoff_gft_score][gene_df_ref.fdr < 0.05].index.tolist()
        svg_tar = gene_df_tar[gene_df_tar.cutoff_gft_score][gene_df_tar.fdr < 0.05].index.tolist()
        svg_union = list(set(svg_ref).union(set(svg_tar)))
    
        genes_used = list(set(hvg_union).union(set(svg_union)).union(set(de_genes))) #list(set(hvg_union).union(set(de_genes)))
        adata_ref = adata_ref_com[:, genes_used]
        adata_tar = adata_tar_com[:, genes_used]
        sc.pp.normalize_total(adata_ref)
        sc.pp.normalize_total(adata_tar)
        sc.pp.log1p(adata_ref)
        sc.pp.log1p(adata_tar)
        sc.pp.scale(adata_ref, max_value=2)
        sc.pp.scale(adata_tar, max_value=2)
        
    else:
        adata_ref = adata_ref[:, high_quality_genes]
        adata_tar = adata_tar[:, high_quality_genes]
        sc.pp.normalize_total(adata_ref, target_sum=1e4) #
        sc.pp.log1p(adata_ref)
        sc.pp.normalize_total(adata_tar, target_sum=1e4) #
        sc.pp.log1p(adata_tar)
        adata_ref_sub = adata_ref[(adata_ref.obs[config.Domian_labels].notna()) & (adata_ref.obs[config.Domian_labels] != 'nan'), :]
        sc.tl.rank_genes_groups(adata_ref_sub, groupby=config.Domian_labels, method='wilcoxon', n_genes=100)
        clusters = adata_ref_sub.obs[config.Domian_labels].cat.categories
        de_genes = []
        for cluster in clusters:
            de_genes.extend(adata_ref_sub.uns['rank_genes_groups']['names'][cluster][:100])
        de_genes = list(set(de_genes))
        sc.pp.highly_variable_genes(adata_ref, flavor='seurat', n_top_genes=500)
        sc.pp.highly_variable_genes(adata_tar, flavor='seurat', n_top_genes=500)
        hvg_union = list(set(adata_ref.var[adata_ref.var['highly_variable']].index).union(set(adata_tar.var[adata_tar.var['highly_variable']].index)))
        (ratio_low_ref, ratio_high_ref) = spg.gft.determine_frequency_ratio(adata_ref, ratio_neighbors=1)
        (ratio_low_tar, ratio_high_tar) = spg.gft.determine_frequency_ratio(adata_tar, ratio_neighbors=1)
        gene_df_ref = spg.detect_svg(adata_ref, spatial_info=['array_row', 'array_col'], 
                                     ratio_low_freq=ratio_low_ref, ratio_high_freq=ratio_high_ref, ratio_neighbors=1, filter_peaks=True, S=6)
        gene_df_tar = spg.detect_svg(adata_tar, spatial_info=['array_row', 'array_col'], 
                                     ratio_low_freq=ratio_low_tar, ratio_high_freq=ratio_high_tar, ratio_neighbors=1, filter_peaks=True, S=6)
        svg_ref = gene_df_ref[gene_df_ref.cutoff_gft_score][gene_df_ref.fdr < 0.05].index.tolist()
        svg_tar = gene_df_tar[gene_df_tar.cutoff_gft_score][gene_df_tar.fdr < 0.05].index.tolist()
        svg_union = list(set(svg_ref).union(set(svg_tar)))
    
        genes_used = list(set(hvg_union).union(set(svg_union)).union(set(de_genes)))
        adata_ref = adata_ref_com[:, genes_used]
        adata_tar = adata_tar_com[:, genes_used]
        sc.pp.normalize_total(adata_ref, target_sum=1e3) #
        sc.pp.normalize_total(adata_tar, target_sum=1e3) #
        sc.pp.log1p(adata_ref)
        sc.pp.log1p(adata_tar)
        sc.pp.scale(adata_ref, max_value=6)
        sc.pp.scale(adata_tar, max_value=6)
            

    adata_ref.X = sp.csr_matrix(adata_ref.X)
    adata_tar.X = sp.csr_matrix(adata_tar.X)
    env_genes_1 = []
    env_genes_2 = []
    env_genes_3 = []
    for gene in genes_used:
        env_genes_1.append(f"{gene}")
        env_genes_2.append(f"{gene}_nbr_0")
        env_genes_3.append(f"{gene}_nbr_1")
    env_genes = env_genes_1 + env_genes_2 + env_genes_3
    if config.ref_env is not None:
        adata_ref_env = sc.read(config.ref_env)
        adata_ref_env = adata_ref_env[:,env_genes]
    else:
        adata_ref_env = None
    if config.tar_env is not None:
        adata_tar_env = sc.read(config.tar_env)
        adata_tar_env = adata_tar_env[:,env_genes]
    else:
        adata_tar_env = None
    
    return adata_ref,adata_tar,adata_ref_env,adata_tar_env

def construct_graph_inner(adata, adata_env=None, resolution='spot'):

    coords = adata.obsm['spatial']
    spot_num = coords.shape[0]
    k_pos = 6 if resolution == 'spot' else 4

    idx_spatial = NearestNeighbors(
        n_neighbors=k_pos + 1,
        metric='euclidean',
        algorithm='kd_tree'
    ).fit(coords).kneighbors(coords, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(spot_num), k_pos)
    cols = idx_spatial.ravel()
    adjacency = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(spot_num, spot_num))
    adjacency = adjacency.maximum(adjacency.T)

    if spot_num > 30000:
        
        if 'connectivities' in adata.obsp:
            exp_adj = adata.obsp['connectivities'].astype(np.int8).copy()
            exp_adj.data[:] = 1
        else:
            try:
                import pynndescent
                X = adata.obsm['X_pca'][:, :50] if 'X_pca' in adata.obsm else adata.X
                idx_exp, _ = pynndescent.NNDescent(X, n_neighbors=5,metric='cosine').neighbor_graph
                rows = np.repeat(np.arange(spot_num), 4)
                cols = idx_exp[:, 1:].ravel()
                exp_adj = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(spot_num, spot_num))
                
            except ImportError:
                X = adata.X
                idx_exp = NearestNeighbors(n_neighbors=5, metric='cosine', algorithm='brute').fit(X).kneighbors(X, return_distance=False)
                rows = np.repeat(np.arange(spot_num), 4)
                cols = idx_exp[:, 1:].ravel()
                exp_adj = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(spot_num, spot_num))

    else:

        X = adata.X
        idx_exp = NearestNeighbors(n_neighbors=5, metric='cosine',algorithm='brute').fit(X).kneighbors(X, return_distance=False)
        rows = np.repeat(np.arange(spot_num), 4)
        cols = idx_exp[:, 1:].ravel()
        exp_adj = sp.csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(spot_num, spot_num))
    adjacency = adjacency.maximum(exp_adj).maximum(exp_adj.T)

    X = adata.X
    if sp.issparse(X):
        sq = X.multiply(X).sum(axis=1).A1
        norm = np.sqrt(sq)
    else:
        sq = np.sum(X * X, axis=1)
        norm = np.linalg.norm(X, axis=1)
    cut_off_exp = np.quantile(sq / (norm + 1e-8), 0.99)
    
    if adata_env is not None:

        env_X = adata_env.X
        idx_env = NearestNeighbors(n_neighbors=5,metric='cosine',algorithm='brute').fit(env_X).kneighbors(env_X, return_distance=False)[:, 1:]
        rows = np.repeat(np.arange(spot_num), 4)
        cols = idx_env.ravel()
        env_adj = sp.csr_matrix((np.ones(rows.size, dtype=bool), (rows, cols)),shape=(spot_num, spot_num))
        mutual = env_adj.multiply(env_adj.T)
        adjacency = adjacency.maximum(mutual.astype(np.int8))

    adjacency.setdiag(0)
    adjacency.eliminate_zeros()

    return adjacency

def construct_graph_gss(adata, neighbor_graph, resolution = 'spot'):

    if resolution == 'spot':
        k_exp = 10
        spot_sumber = neighbor_graph.shape[0]
        knn_gss_to_gss = NearestNeighbors(n_neighbors=k_exp + 1, metric='cosine').fit(adata.X.toarray())
        _, indices_gss_to_gss = knn_gss_to_gss.kneighbors(adata.X.toarray())
        indices_gss_to_gss = np.delete(indices_gss_to_gss, 0, axis=1) 
        for i in range(spot_sumber):
            for j in indices_gss_to_gss[i]:
                if (i in indices_gss_to_gss[j]):
                    neighbor_graph[i, j] = 1
                    neighbor_graph[j, i] = 1
    else:
        k_exp = 35
        spot_sumber = neighbor_graph.shape[0]
        knn_gss_to_gss = NearestNeighbors(n_neighbors=k_exp + 1, metric='cosine').fit(adata.X.toarray())
        _, indices_gss_to_gss = knn_gss_to_gss.kneighbors(adata.X.toarray())
        indices_gss_to_gss = np.delete(indices_gss_to_gss, 0, axis=1) 
        for i in range(spot_sumber):
            for j in indices_gss_to_gss[i]:
                if (i in indices_gss_to_gss[j]):
                    neighbor_graph[i, j] = 1
                    neighbor_graph[j, i] = 1

    return neighbor_graph

def graph_signal_shift(adata, spatial_neighbor, resolution):

    adata_copy = adata.copy()
    X = adata_copy.X
    A = sp.csr_matrix(spatial_neighbor)
    max_lambda, _ = linalg.eigsh(A.astype(np.float64), k=1, which='LM')
    A_norm = sp.csr_matrix(A / max_lambda[0])
    if resolution == 'spot':
        adata_copy.X = 0.5 * X + 0.5 * (A_norm @ X)
    elif resolution == 'cell':
        adata_copy.X = 0.95 * X + 0.05 * (A_norm @ X)

    return adata_copy


def construct_graph_batch(adata_ref, adata_tar, ref_neighbor, tar_neighbor, label_num, resolution):

    k = 25
    X_ref = adata_ref.X
    X_tar = adata_tar.X
    n_ref = X_ref.shape[0]
    n_tar = X_tar.shape[0]
    adj_matrix = np.zeros((n_ref + n_tar, n_ref + n_tar))
    ref_to_tar_cos = cosine_similarity(X_ref.toarray(), X_tar.toarray())
    if label_num >3:
        cut_off = np.quantile(ref_to_tar_cos, 0.99) #0.95
    else:
        cut_off = np.quantile(ref_to_tar_cos, 0.98) #0.95
    cut_off2 = 0.95 * ref_to_tar_cos.max()
    knn_ref_to_tar = NearestNeighbors(n_neighbors=k, metric='cosine').fit(X_tar.toarray())
    _, indices_ref_to_tar = knn_ref_to_tar.kneighbors(X_ref.toarray())
    knn_tar_to_ref = NearestNeighbors(n_neighbors=k, metric='cosine').fit(X_ref.toarray())
    _, indices_tar_to_ref = knn_tar_to_ref.kneighbors(X_tar.toarray())

    for i in range(n_tar):
        for j in indices_tar_to_ref[i]:
            if ((i in indices_ref_to_tar[j]) & (ref_to_tar_cos[j,i] > cut_off)):
                adj_matrix[j, n_ref + i] = 1 
                adj_matrix[n_ref + i, j] = 1

    for i in range(n_ref):
        for j in indices_ref_to_tar[i]:
            if ((i in indices_tar_to_ref[j]) & (ref_to_tar_cos[i,j] > cut_off)):
                adj_matrix[i, n_ref + j] = 1
                adj_matrix[n_ref + j, i] = 1

    for i in range(n_ref):
        for j in range(n_tar):
            if ref_to_tar_cos[i, j] > cut_off2:
                adj_matrix[i, n_ref + j] = 1
                adj_matrix[n_ref + j, i] = 1

    adj_matrix[:n_ref, :n_ref] = ref_neighbor.toarray() if sp.issparse(ref_neighbor) else ref_neighbor
    adj_matrix[n_ref:, n_ref:] = tar_neighbor.toarray() if sp.issparse(tar_neighbor) else tar_neighbor
    adj_matrix = csr_matrix(adj_matrix)

    return adj_matrix

    

def GFT_batch_correct(adata_ref_tar, ref_tar_graph):
    
    ref_tar_graph.setdiag(0)
    degree_matrix = sp.diags(ref_tar_graph.sum(axis=1).A1)
    laplacian = degree_matrix - ref_tar_graph
    laplacian_dense = laplacian.toarray()
    eigvals, eigvecs = np.linalg.eigh(laplacian_dense)
    
    x = adata_ref_tar.X
    U = eigvecs
    U_inv = U.T 
    X = U_inv @ x
    H = np.diag(1/(1 + 2 * eigvals))
    X_filtered = H @ X 
    X_filtered = csr_matrix(X_filtered)

    return X_filtered


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)

mg = mygene.MyGeneInfo()
def obtain_genenet(adata, dataset='pearson', species='human', path='', percentile=0, cut=0.5, number = 8000):
    set_random_seed(12345)
    if dataset == 'COEXPEDIA':
        adata.var_names = [gene.upper() for gene in adata.var_names]
        gene_list = np.sort(adata.var_names)
        network = io.mmread(path + 'genenet/COEXPEDIA/coexpedia_network_' + species + '.mtx').toarray()
        netgene = np.load(path + 'genenet/COEXPEDIA/coexpedia_gene_names_' + species + '_symbol.npy')
        genes = [gene for gene in netgene]
        data_idtype = get_geneid_type(genes)
        if data_idtype != 'symbol':
            genes = id2symbol(genes, specise=species)
        else:
            genes = genes
        genes = [gene.upper() for gene in genes]
        result = pd.DataFrame(network, index=genes, columns=genes)
        common_genes = np.intersect1d(genes, gene_list)
        result = result.loc[common_genes, common_genes]
        net = result
        adata.uns['genenet_cutoff'] = genenet_cutoff(net)
        adata.uns['genenet'] = net

    elif dataset == 'pearson':
        if type(adata.X) == np.ndarray:
            X = adata.X.copy()
        else:
            X = adata.X.copy().todense()
        df = pd.DataFrame(X)
        if adata.shape[0] > number:
            spot_choose = np.random.choice(list(range(adata.shape[0])), number, replace=False)
            net_choose = df.loc[spot_choose, :]
            genenet = net_choose.corr(method='pearson')
        else:
            genenet = df.corr(method='pearson')
        if percentile != 0:
            genenet_num = genenet.values.reshape(-1)
            genenet_percentile = np.percentile(genenet_num, percentile)
            adata.uns['genenet'] = genenet * (genenet > genenet_percentile)
        else:
            cut_off = min(cut, 0.6 * genenet.values[~np.eye(genenet.shape[0], dtype=bool)].max())
            adata.uns['genenet'] = genenet * (genenet >= cut_off) #genenet * (genenet >= cut) #
        print('gene edges',(adata.uns['genenet'].values > 0).sum().sum(), 'spots', adata.shape[0])


def genenet_cutoff(net):
    max_value = net.max().max()
    net = net > 0
    net = net.astype(int)
    return net

def id2symbol(geneid, specise='human'):
    geneSyms = [get_gene(x) for x in
                mg.querymany(geneid, scopes=["ensemblgene", "entrezgene"], fields='symbol', species=specise)]
    return geneSyms

def get_geneid_type(genes):
    if genes[0][0:3] == 'ENS' or genes[0][0:3] == 'ens':
        return 'ensemble'
    if RepresentsInt(genes[0]):
        return 'entrez'
    return 'symbol'


def RepresentsInt(s):
    try:
        int(s)
        return True
    except ValueError:
        return False

def get_gene(x):
    if 'symbol' in x.keys():
        return x['symbol']
    return ''


def compute_Kscore(top10_neighbors,rna_label_knn):
    atac_K = np.zeros(top10_neighbors.shape)
    atac_K_score = np.zeros([top10_neighbors.shape[0],len(set(rna_label_knn))])
    if min(rna_label_knn) == 0:
        for i in range(top10_neighbors.shape[0]):
            for j in range(top10_neighbors.shape[1]):
                atac_K[i][j] = rna_label_knn[top10_neighbors[i][j]]
                k=int(rna_label_knn[top10_neighbors[i][j]])
                atac_K_score[i][k] +=1
    else:
        for i in range(top10_neighbors.shape[0]):
            for j in range(top10_neighbors.shape[1]):
                atac_K[i][j] = rna_label_knn[top10_neighbors[i][j]]
                k=int(rna_label_knn[top10_neighbors[i][j]]) - 1
                atac_K_score[i][k] +=1
    atac_K_score = atac_K_score/top10_neighbors.shape[1]
    return atac_K_score


def compute_Dscore(rna_label_knn,atac_embeddings,rna_embedding_knn):

    rna_sort_label = getIdx(torch.from_numpy(rna_label_knn))
    out = []
    rna_embedding = torch.from_numpy(rna_embedding_knn)
    rna_num = torch.zeros(len(rna_sort_label))
    for i in range(len(rna_sort_label)):
        rna_id = rna_sort_label[i]
        rna_embedding_id = rna_embedding[rna_id,:]
        rna_mean = torch.mean(rna_embedding_id,dim= 0)
        out.append(rna_mean)
        rna_mean = out
        rna_num[i]= len(rna_id)
        
    atac_Dist = torch.zeros(atac_embeddings.shape[0],len(rna_sort_label))
    rna_Distp = torch.zeros(len(rna_sort_label))
    pdist = nn.PairwiseDistance(p=2)
    for i in range(atac_embeddings.shape[0]):
        for j in range(len(rna_sort_label)):
            atac_array = torch.from_numpy(atac_embeddings[i,:])
            atac_Dist[i][j] = pdist(atac_array,rna_mean[j])
    for i in range(len(rna_sort_label)):
        rna_Dist = torch.zeros(rna_sort_label[i].size()[0])
        for j in range(rna_sort_label[i].size()[0]):
            rna_array = torch.from_numpy(rna_embedding_knn[j,:])
            rna_Dist[j] = pdist(rna_array,rna_mean[i])
        rna_Distp[i] = rna_Dist.max()
    atac_D_score = torch.zeros(atac_embeddings.shape[0],len(rna_sort_label))
    for i in range(atac_embeddings.shape[0]):
        for j in range(len(rna_sort_label)):
            atac_D_score[i][j] = math.exp(-atac_Dist[i][j])
    atac_D_score = atac_D_score.numpy()
    return atac_D_score

def getIdx(a):
    co = a.unsqueeze(1)-a.unsqueeze(0)
    uniquer = co.unique(dim=0)
    out = []
    for r in uniquer:
        cover = torch.arange(a.size(0))
        mask = r==0
        idx = cover[mask]
        out.append(idx)
    return out


def compute_frequency_gene_correlation(adata_expr, adata_freq, threshold=0.5,):

    X_expr = adata_expr.X.toarray() if sp.issparse(adata_expr.X) else np.asarray(adata_expr.X)
    X_freq = adata_freq.X.toarray() if sp.issparse(adata_freq.X) else np.asarray(adata_freq.X)
    X_expr = (X_expr - X_expr.mean(axis=0)) / X_expr.std(axis=0)
    X_freq = (X_freq - X_freq.mean(axis=0)) / X_freq.std(axis=0)
    corr_matrix = (X_freq.T @ X_expr) / (X_expr.shape[0] - 1)  # shape = (n_freq, n_gene)
    freq_names = (
        adata_freq.var_names
        if adata_freq.var_names is not None and len(adata_freq.var_names) == X_freq.shape[1]
        else [f"freq_{i}" for i in range(X_freq.shape[1])]
    )
    gene_names = adata_expr.var_names

    freq_idx, gene_idx = np.where(corr_matrix > threshold)
    df_corr = pd.DataFrame({
        "frequency": [freq_names[i] for i in freq_idx],
        "gene": [gene_names[j] for j in gene_idx],
        "correlation": corr_matrix[freq_idx, gene_idx]
    })

    return df_corr


def split_adata_frequency(adata_frequency, n_ref):
    n_obs = adata_frequency.n_obs
    if n_ref >= n_obs:
        raise ValueError(f"n_ref={n_ref} 超过总细胞数 {n_obs}")
    adata_ref_fre = adata_frequency[:n_ref, :].copy()
    adata_tar_fre = adata_frequency[n_ref:, :].copy()
    print(f"adata_ref_fre: {adata_ref_fre.n_obs} × {adata_ref_fre.n_vars}")
    print(f"adata_tar_fre: {adata_tar_fre.n_obs} × {adata_tar_fre.n_vars}")
    return adata_ref_fre, adata_tar_fre


def load_multi_slice(base_path, data_name):

    adata_dict = {}
    files = [f for f in os.listdir(base_path) if f.endswith(".h5ad")]
    for f in sorted(files):
        file_path = os.path.join(base_path, f)
        name = f.replace(".h5ad", "")
        parts = name.split("_")
        if len(parts) >= 2:
            if "banksy" in name:
                key = f"{data_name}_{parts[1]}_banksy"
            else:
                key = f"{data_name}_{parts[1]}"
        else:
            key = name
        adata_dict[key] = sc.read_h5ad(file_path)

    return adata_dict

def data_preprocessing_multi(adata_list, dir_use):

    for k in adata_list.keys():
        adata = adata_list[k]
        if not adata.var_names.is_unique:
            duplicated_genes = adata.var_names[adata.var_names.duplicated()]
            keep_genes = ~adata.var_names.duplicated()
            adata_list[k] = adata[:, keep_genes].copy()

    adata_keys = [k for k in adata_list.keys() if "banksy" not in k]
    adata_banksy_keys = [k for k in adata_list.keys() if "banksy" in k]
    common_genes = adata_list[adata_keys[0]].var_names
    for k in adata_keys[1:]:
        common_genes = common_genes.intersection(adata_list[k].var_names)

    genes_used_all = []
    adata_com_dict = {}
    for key in adata_keys:
        adata = adata_list[key][:, common_genes].copy()
        adata_com = adata.copy()
        adata_com_dict[key] = adata_com
        high_quality_genes = filter_genes_by_cell_count(adata, adata, min_cells=20, max_pct=0.99)

        if adata_com.X.shape[1] < 2000:
            genes_used = list(adata_com.var_names[high_quality_genes])
        else:
            adata = adata[:, high_quality_genes]
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

            sc.pp.highly_variable_genes(adata, flavor='seurat', n_top_genes=100) #50
            hvg_genes = list(adata.var[adata.var['highly_variable']].index)

            (ratio_low, ratio_high) = spg.gft.determine_frequency_ratio(adata, ratio_neighbors=1)
            gene_df = spg.detect_svg(adata, spatial_info=['array_row', 'array_col'], 
                                     ratio_low_freq=ratio_low, ratio_high_freq=ratio_high, ratio_neighbors=1, filter_peaks=True, S=6)
            svg_genes = gene_df[gene_df.cutoff_gft_score & (gene_df.fdr < 0.05)].index.tolist()
            genes_used = list(set(hvg_genes).union(set(svg_genes)))
        genes_used_all.extend(genes_used)


    all_genes = list(set(genes_used_all))
    adata_processed = {}
    for key in adata_keys:
        adata = adata_com_dict[key][:, [g for g in all_genes if g in adata_com_dict[key].var_names]].copy()
        sc.pp.normalize_total(adata, target_sum=1e3) #
        sc.pp.log1p(adata)
        sc.pp.scale(adata, max_value=5) #
        adata.X = sp.csr_matrix(adata.X)
        adata_processed[key] = adata

    adata_banksy_processed = {}
    env_genes_1 = [f"{g}" for g in all_genes]
    env_genes_2 = [f"{g}_nbr_0" for g in all_genes]
    env_genes_3 = [f"{g}_nbr_1" for g in all_genes]
    env_genes = env_genes_1 + env_genes_2 + env_genes_3

    for key in adata_banksy_keys:
        adata_bk = adata_list[key][:, [g for g in env_genes if g in adata_list[key].var_names]].copy()
        adata_banksy_processed[key] = adata_bk

    output_dir = dir_use
    os.makedirs(output_dir, exist_ok=True)
    for key, adata in adata_processed.items():
        save_path = os.path.join(output_dir, f"{key}.h5ad")
        adata.write(save_path)
    for key, adata in adata_banksy_processed.items():
        save_path = os.path.join(output_dir, f"{key}.h5ad")
        adata.write(save_path)
    return adata_processed, adata_banksy_processed

def reload_adatas_from_dir(folder_path, data_name):
    adata_list = {}
    adata_banksy_list = {}
    for file in os.listdir(folder_path):
        if (
            file.endswith(".h5ad")
            and file.startswith(data_name)
            and "_reconsitution" not in file
        ):
            key = os.path.splitext(file)[0]
            adata = sc.read(os.path.join(folder_path, file))
            if "banksy" in key:
                adata_banksy_list[key] = adata
            else:
                adata_list[key] = adata

    return adata_list, adata_banksy_list

def process_adata_list_with_gss(adata_list, resolution='spot', adata_env_dict=None):
    
    processed_adata_list = {}
    adjacency_blocks = []
    for key, adata in adata_list.items():
        if adata.X.shape[0] < 30000:
            adata_env = adata_env_dict[key + '_banksy'] if (adata_env_dict is not None and (key + '_banksy') in adata_env_dict) else None
            adjacency = construct_graph_inner(adata, adata_env=adata_env, resolution=resolution)
            adata_shifted = graph_signal_shift(adata, adjacency, resolution=resolution)
            adjacency_updated = construct_graph_gss(adata_shifted, adjacency, resolution=resolution)
            processed_adata_list[key] = adata_shifted
            adjacency_blocks.append(sp.csr_matrix(adjacency_updated))
        else:
            adata_env = None
            adjacency = construct_graph_inner(adata, adata_env=adata_env, resolution=resolution)
            adata_shifted = graph_signal_shift(adata, adjacency, resolution=resolution)
            processed_adata_list[key] = adata_shifted
            adjacency_blocks.append(sp.csr_matrix(adjacency))

    adjacency_all = sp.block_diag(adjacency_blocks, format='csr')
    
    return processed_adata_list, adjacency_all

def sample_and_merge_adata(adata_gss_list, select_cells):
    sampled_list = []
    for key, adata in adata_gss_list.items():
        n_cells = adata.shape[0]
        if n_cells <= select_cells:
            sampled_adata = adata.copy()
        else:
            selected_idx = np.random.choice(n_cells, select_cells, replace=False)
            sampled_adata = adata[selected_idx, :].copy()
        sampled_list.append(sampled_adata)
    merged_adata = sampled_list[0].concatenate(*sampled_list[1:], batch_key='slice_batch', index_unique=None)
    return merged_adata

def merge_adata_with_origin(adata_gss_list, origin_col='orig_slice'):

    adata_list = []
    
    for key, adata in adata_gss_list.items():
        adata_copy = adata.copy()
        adata_copy.obs[origin_col] = key
        adata_list.append(adata_copy)
    
    merged_adata = adata_list[0].concatenate(
        *adata_list[1:], 
        batch_key=None,
        index_unique=None
    )

    return merged_adata


def construct_graph_batch_multi(adata_recons, adjacency_all, sim_threshold=0.2, k=5):

    X = adata_recons.X.toarray() if not isinstance(adata_recons.X, np.ndarray) else adata_recons.X
    n_cells = X.shape[0]
    adjacency_all = sp.csr_matrix(adjacency_all)
    slices = adata_recons.obs['orig_slice'].astype(str).values
    unique_slices = np.unique(slices)
    adjacency_cross = sp.lil_matrix((n_cells, n_cells), dtype=int)
    for i in range(len(unique_slices)):
        for j in range(i + 1, len(unique_slices)):
            slice_i = unique_slices[i]
            slice_j = unique_slices[j]
            idx_i = np.where(slices == slice_i)[0]
            idx_j = np.where(slices == slice_j)[0]
            if len(idx_i) == 0 or len(idx_j) == 0:
                continue
            X_i, X_j = X[idx_i], X[idx_j]
            sim_matrix = cosine_similarity(X_i, X_j)
            for a in range(len(idx_i)):
                top_indices = np.argsort(sim_matrix[a])[::-1][:k]
                for b in top_indices:
                    if sim_matrix[a, b] >= sim_threshold:
                        adjacency_cross[idx_i[a], idx_j[b]] = 1
                        adjacency_cross[idx_j[b], idx_i[a]] = 1

    adjacency_updated = ((adjacency_all + adjacency_cross) > 0).astype(int).tocsr()

    return adjacency_updated

def Slice_Measures(adata, sorted_batch, key='pre', n_top_genes=3):

    sc.tl.rank_genes_groups(adata, groupby=key, method='wilcoxon', n_genes=n_top_genes)
    rg = adata.uns['rank_genes_groups']
    cluster_ids = sorted(np.unique(adata.obs[key]))
    cluster_top_genes = {}
    top_genes_set = set()
    for c in cluster_ids:
        genes = adata.uns['rank_genes_groups']['names'][c][:n_top_genes].tolist() #list(rg['names'][str(c)][:n_top_genes])
        cluster_top_genes[c] = genes
        top_genes_set.update(genes)
    top_genes_list = sorted(top_genes_set)
    gene_idx = [adata.var_names.get_loc(g) for g in top_genes_list]
    X = adata.X.toarray() if issparse(adata.X) else adata.X
    feature_names = []
    for g in top_genes_list:
        feature_names.extend([
            f"{g}_mean",
            f"{g}_max",
            f"{g}_std",
        ])
    proportion_feature_names = [f"Cluster{c}_proportion" for c in cluster_ids]
    feature_names.extend(proportion_feature_names)
    slice_features = []
    for bid in sorted_batch:
        mask_batch = (adata.obs['batch_name'] == bid)
        X_batch = X[mask_batch][:, gene_idx]
        mean_vec = X_batch.mean(axis=0)
        max_vec  = X_batch.max(axis=0)
        min_vec  = - X_batch.std(axis=0)
        batch_n = mask_batch.sum()
        proportions_batch = []
        for c in cluster_ids:
            mask_cluster = (adata.obs[key] == str(c)) & mask_batch
            proportion = mask_cluster.sum() / batch_n
            proportions_batch.append(proportion)
        stats = []
        for i in range(len(top_genes_list)):
            stats.extend([
                mean_vec[i],
                max_vec[i],
                min_vec[i],
            ])
        stats.extend(proportions_batch)
        slice_features.append(stats)
    slice_features = np.array(slice_features)
    # slice_features = (slice_features - slice_features.mean(axis=0)) / slice_features.std(axis=0)
    adata_slice = anndata.AnnData(X=slice_features, obs=pd.DataFrame(index=sorted_batch), var=pd.DataFrame(index=feature_names))
    adata_slice.obs.index.name = "Sample"

    return adata_slice, cluster_top_genes



    
class SliceDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.X[idx])
        y = torch.LongTensor([self.y[idx]])
        return x, y

def train_Prediction_Model_multiclass(adata_train, adata_test, hidden_dim=64, n_epochs=50, lr=0.001,
                                      batch_size=8, gradient_clipping=5, weight_decay=1e-5,
                                      device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):

    set_random_seed(12345)
    X_train = adata_train.X.astype(np.float32)
    y_train = np.array(adata_train.uns['grading'])
    X_test = adata_test.X.astype(np.float32)
    y_test = np.array(adata_test.uns['grading'])
    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)
    feat_dim = X_train.shape[1] 
    num_classes = len(np.unique(y_train))
    train_dataset = SliceDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    class SimpleClassifier(nn.Module):
        def __init__(self, feat_dim, hidden_dim, num_classes):
            super().__init__()
            self.fc1 = nn.Linear(feat_dim, hidden_dim)
            self.bn1 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.bn2 = nn.LayerNorm(hidden_dim)
            self.out = nn.Linear(hidden_dim, num_classes)
        def forward(self, x):
            x = F.relu(self.bn1(self.fc1(x)))
            return self.out(x)
    model = SimpleClassifier(feat_dim, hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.view(-1).to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {total_loss/len(train_loader):.4f}")

    model.eval()
    with torch.no_grad():
        logits_test = model(torch.FloatTensor(X_test).to(device))
        probs_test = F.softmax(logits_test, dim=1).cpu().numpy()
        preds_test = np.argmax(probs_test, axis=1)
    adata_test.uns['pred_grading'] = preds_test

    return adata_test, model

def compute_stage_feature_importance(adata_train, model, device=None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    X = torch.tensor(adata_train.X, dtype=torch.float32, device=device)
    X.requires_grad = True
    y_unique = np.unique(adata_train.uns["grading"])
    num_stage = len(y_unique)
    feat_dim = X.shape[1]
    importance = np.zeros((num_stage, feat_dim))
    
    for stage in y_unique:
        model.zero_grad()
        out = model(X)
        target_output = out[:, stage].sum()
        target_output.backward(retain_graph=True)
        grad_input = (X.grad * X).mean(dim=0).detach().cpu().numpy() #(X.grad).mean(dim=0).detach().cpu().numpy() #
        importance[stage, :] = grad_input
        X.grad.zero_()
    stage_labels = [f"Stage_{i}" for i in y_unique]
    df_importance = pd.DataFrame(importance, index=stage_labels, columns=adata_train.var_names)

    return df_importance



def compute_stage_cluster_importance_signed(df_feat_imp, cluster_top_genes, method = 'sum'):

    valid_features = [f for f in df_feat_imp.columns if "std" not in f]
    df_feat_imp = df_feat_imp[valid_features]
    stages = df_feat_imp.index
    clusters = sorted(cluster_top_genes.keys())
    num_clusters = len(clusters)
    df_cluster = pd.DataFrame(np.zeros((len(stages), num_clusters)), index=stages, columns=[f"Cluster_{c}" for c in clusters])
    feature_to_cluster = {}
    for feat in df_feat_imp.columns:
        assigned = False
        for c in clusters:
            for gene in cluster_top_genes[c]:
                if feat.startswith(gene + "_"):
                    feature_to_cluster[feat] = c
                    assigned = True
                    break
            if assigned:
                break
        if not assigned and "Cluster" in feat and "proportion" in feat:
            # cluster_id = int(feat.replace("Cluster", "").replace("_proportion", ""))
            cluster_id = feat[len("Cluster"):-len("_proportion")] 
            feature_to_cluster[feat] = cluster_id
            assigned = True
        if not assigned:
            feature_to_cluster[feat] = None
    if method == 'sum':
        for stage in stages:
            for feat, c in feature_to_cluster.items():
                if c is None:
                    continue
                df_cluster.loc[stage, f"Cluster_{c}"] += df_feat_imp.loc[stage, feat]
    if method == 'mean':
        for stage in stages:
            for c in clusters:
                feats_in_cluster = [feat for feat, cid in feature_to_cluster.items() if cid == c]
                if len(feats_in_cluster) == 0:
                    continue
                df_cluster.loc[stage, f"Cluster_{c}"] = df_feat_imp.loc[stage, feats_in_cluster].mean()

    return df_cluster


    

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, checkpoint_file=''):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.loss_min = np.Inf
        self.checkpoint_file = checkpoint_file

    def __call__(self, loss, model):
        if np.isnan(loss):
            self.early_stop = True
        score = -loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(loss, model)
        elif score <= self.best_score:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                model.load_model(self.checkpoint_file)
        else:
            self.best_score = score
            self.save_checkpoint(loss, model)
            self.counter = 0

    def save_checkpoint(self, loss, model):
        if self.verbose:
            print(f'Loss decreased ({self.loss_min:.6f} --> {loss:.6f}).  Saving model ...')
        if self.checkpoint_file:
            torch.save(model.state_dict(), self.checkpoint_file)
        self.loss_min = loss


def data_preprocessing_multi_LT(config, dir_use):

    ref_files=sorted([f for f in glob.glob(f"{config.DB_list}/{config.ref}*.h5ad") if "_banksy" not in f])
    tar_files=sorted([f for f in glob.glob(f"{config.DB_list}/{config.tar}*.h5ad") if "_banksy" not in f])
    ref_list=[sc.read(f) for f in ref_files]
    tar_list=[sc.read(f) for f in tar_files]
    for ad in ref_list + tar_list:
        if not hasattr(ad.X, 'A1'):
            ad.X = sp.csr_matrix(ad.X)
    for ad,f in zip(ref_list,ref_files): ad.uns["file_name"]=os.path.splitext(os.path.basename(f))[0]
    for ad,f in zip(tar_list,tar_files): ad.uns["file_name"]=os.path.splitext(os.path.basename(f))[0]
    common=set(ref_list[0].var_names)
    for ad in ref_list[1:]: common&=set(ad.var_names)
    for ad in tar_list: common&=set(ad.var_names)
    common=sorted(list(common))

    ref_list=[ad[:,common].copy() for ad in ref_list]
    tar_list=[ad[:,common].copy() for ad in tar_list]
    tmp_r=sc.concat(ref_list,join="inner"); tmp_t=sc.concat(tar_list,join="inner")
    good=filter_genes_by_cell_count(tmp_r,tmp_t,min_cells=20,max_pct=0.99)
    good_names=list(tmp_r.var_names[good])
    ref_list=[ad[:,good_names].copy() for ad in ref_list]
    tar_list=[ad[:,good_names].copy() for ad in tar_list]

    if config.data_resolution == 'spot':
        ref_hvg=ref_svg=ref_deg=set(); tar_hvg=tar_svg=set()
        for ad in ref_list:
            x=ad.copy(); sc.pp.normalize_total(x); sc.pp.log1p(x)
            sc.pp.highly_variable_genes(x,flavor="seurat",n_top_genes=min(500,x.shape[1]))
            ref_hvg|=set(x.var_names[x.var["highly_variable"]])
            sub=x[(x.obs[config.Domian_labels].notna())&(x.obs[config.Domian_labels]!="nan"),:].copy()
            if sub.n_obs>0 and sub.obs[config.Domian_labels].nunique()>1:
                sc.tl.rank_genes_groups(sub,groupby=config.Domian_labels,method="wilcoxon",n_genes=100)
                for c in sub.obs[config.Domian_labels].astype("category").cat.categories:
                    ref_deg|=set(sub.uns["rank_genes_groups"]["names"][c][:100])
            r1,r2=spg.gft.determine_frequency_ratio(x,ratio_neighbors=1)
            df=spg.detect_svg(x,spatial_info=["array_row","array_col"],ratio_low_freq=r1,ratio_high_freq=r2,ratio_neighbors=1,filter_peaks=True,S=6)
            ref_svg|=set(df[(df.cutoff_gft_score)&(df.fdr<0.05)].index)
    
        for ad in tar_list:
            x=ad.copy(); sc.pp.normalize_total(x); sc.pp.log1p(x)
            sc.pp.highly_variable_genes(x,flavor="seurat",n_top_genes=min(500,x.shape[1]))
            tar_hvg|=set(x.var_names[x.var["highly_variable"]])
            r1,r2=spg.gft.determine_frequency_ratio(x,ratio_neighbors=1)
            df=spg.detect_svg(x,spatial_info=["array_row","array_col"],ratio_low_freq=r1,ratio_high_freq=r2,ratio_neighbors=1,filter_peaks=True,S=6)
            tar_svg|=set(df[(df.cutoff_gft_score)&(df.fdr<0.05)].index)
        genes = sorted(list(ref_hvg | ref_svg | ref_deg | tar_hvg | tar_svg))
        genes = sorted(list(set(genes).intersection(common)))
    else:
        genes = sorted(list(set(good_names).intersection(common)))


    print("Selected genes:",len(genes))
    for i in range(len(ref_list)):
        ref_list[i]=ref_list[i][:,genes].copy()
        sc.pp.normalize_total(ref_list[i],target_sum=1e3); sc.pp.log1p(ref_list[i]); sc.pp.scale(ref_list[i],max_value=6)
        ref_list[i].X=sp.csr_matrix(ref_list[i].X)
    for i in range(len(tar_list)):
        tar_list[i]=tar_list[i][:,genes].copy()
        sc.pp.normalize_total(tar_list[i],target_sum=1e3); sc.pp.log1p(tar_list[i]); sc.pp.scale(tar_list[i],max_value=6)
        tar_list[i].X=sp.csr_matrix(tar_list[i].X)

    env_genes=[]
    for g in genes: env_genes+=[g,f"{g}_nbr_0",f"{g}_nbr_1"]

    ref_env_files=sorted([f for f in glob.glob(f"{config.DB_list}/{config.ref}*.h5ad") if "_banksy" in f])
    tar_env_files=sorted([f for f in glob.glob(f"{config.DB_list}/{config.tar}*.h5ad") if "_banksy" in f])
    ref_env_list=[sc.read(f) for f in ref_env_files]
    tar_env_list=[sc.read(f) for f in tar_env_files]
    for ad,f in zip(ref_env_list,ref_env_files): ad.uns["file_name"]=os.path.splitext(os.path.basename(f))[0]
    for ad,f in zip(tar_env_list,tar_env_files): ad.uns["file_name"]=os.path.splitext(os.path.basename(f))[0]
    for i in range(len(ref_env_list)):
        genes_keep = [g for g in env_genes if g in ref_env_list[i].var_names]
        ref_env_list[i] = ref_env_list[i][:, genes_keep].copy()
    for i in range(len(tar_env_list)):
        genes_keep = [g for g in env_genes if g in tar_env_list[i].var_names]
        tar_env_list[i] = tar_env_list[i][:, genes_keep].copy()
    
    out = dir_use
    os.makedirs(out,exist_ok=True);
    for ad,f in zip(ref_list,ref_files):
        n=os.path.splitext(os.path.basename(f))[0]
        ad.write(f"{out}/{n}.h5ad");
    for ad,f in zip(tar_list,tar_files):
        n=os.path.splitext(os.path.basename(f))[0]
        ad.write(f"{out}/{n}.h5ad");
    for ad,f in zip(ref_env_list,ref_env_files):
        n=os.path.splitext(os.path.basename(f))[0]
        ad.write(f"{out}/{n}.h5ad");
    for ad,f in zip(tar_env_list,tar_env_files):
        n=os.path.splitext(os.path.basename(f))[0]
        ad.write(f"{out}/{n}.h5ad");    

    return ref_list, tar_list, ref_env_list, tar_env_list