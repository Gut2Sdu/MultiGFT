# Tutorial 4. Unsupervised multi-slice spatial domain phenotype association analysis.

import scanpy as sc
from MultiGFT.config import Config
from MultiGFT.function import *
from MultiGFT.train import *
from torch.optim import Adam
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.optim import Adam
from scipy.sparse import csr_matrix, save_npz, load_npz
from scipy import sparse
import anndata
from torch.optim.lr_scheduler import StepLR
from matplotlib.pyplot import rc_context
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, adjusted_rand_score
import matplotlib.pyplot as plt
from MultiGFT.model_regress import GATModel_multi
set_random_seed(12345)

config = Config(DB="TNBC")
DB_list = config.DB_list
data_name = config.data_name
data_resolution = config.data_resolution
device = config.device

adata_list = load_multi_slice(DB_list, data_name)
adata_list, adata_banksy_list = data_preprocessing_multi(adata_list, dir_use = "/home/chenzhitong/czt/MultiGFT/4-test/temp/")
# adata_list, adata_banksy_list = reload_adatas_from_dir("/home/chenzhitong/czt/MultiGFT/4-test/temp/", data_name)
print("Data loaded successfully")
adata_gss_list, adjacency_all = process_adata_list_with_gss(adata_list, resolution=data_resolution)
print("Graph signal shifting complete")
select_cells = min(500, min(adata.shape[0] for adata in adata_gss_list.values()))
select_adata = sample_and_merge_adata(adata_gss_list, select_cells)
obtain_genenet(select_adata, cut=0.5, number = 10000)
gene_net = select_adata.uns['genenet']
adata_merged = merge_adata_with_origin(adata_gss_list)
adata_reconsitution = GFT_batch_correct(adata_merged.T, csr_matrix(gene_net))
adata_reconsitution = adata_reconsitution.T
print("Batch connection complete")
adata_reconsitution = anndata.AnnData(X = adata_reconsitution, obs = adata_merged.obs.copy())
ref_tar_graph = construct_graph_batch_multi(adata_reconsitution, adjacency_all, sim_threshold=0.3, k=6)
print("Batch-to-batch edge connection complete")

adata_reconsitution.write(f"./temp/{data_name}_reconsitution.h5ad")
sparse.save_npz(f"./temp/{data_name}_graph.npz", ref_tar_graph)
# adata_reconsitution = sc.read(f"./temp/{data_name}_reconsitution.h5ad")
# ref_tar_graph = load_npz(f"./temp/{data_name}_graph.npz")

slice_codes = pd.Categorical(adata_reconsitution.obs['orig_slice']).codes
adata_slice = torch.tensor(slice_codes, dtype=torch.long).to(device)
adata_slice_str = adata_reconsitution.obs['orig_slice']

# GAT

adata_X = torch.tensor(adata_reconsitution.X.toarray(), dtype=torch.float32).to(device=device)
edge_index = torch.tensor([ref_tar_graph.tocoo().row, ref_tar_graph.tocoo().col], dtype=torch.long).to(device=device)
data = Data(x=adata_X, edge_index=edge_index, y = adata_slice)
g = torch.Generator()
g.manual_seed(12345)
train_loader = GeoDataLoader([data], shuffle=True, generator=g)
model = GATModel_multi(input_dim=adata_X.shape[1], hidden_dim=64, slice_label = adata_slice, num_heads=8)
model.to(device=device)
optimizer = Adam(model.parameters(), lr=0.005)
for epoch in range(100):
    loss = train_multi(model, train_loader, adata_slice, optimizer, data_resolution, device) #, scheduler
    print(f'Epoch {epoch+1}, Loss: {loss}')
adata_rec, adata_emb = evaluate_multi(model, train_loader, adata_slice_str, data_name, plot = True)
adata_rec.write(f"./temp/{data_name}_gat_rec.h5ad")
adata_emb.write(f"./temp/{data_name}_gat_emb.h5ad")

# Slice phenotype information.
adata_rec.var_names = ['Fre ' + name for name in adata_rec.var_names]
records = []
for name, adata in adata_list.items():
    uns = adata.uns
    records.append({
        "Sample": name,
        "Age": uns.get("Age"),
        "Days_to_death": uns.get("Days_to_death"),
        "Overall_Surival": uns.get("Overall_Surival"),
        "Relapse_free_survival": uns.get("Relapse_free_survival"),
        "Stage": uns.get("Stage")
    })
df_metadata = pd.DataFrame(records).set_index("Sample").sort_index()
df_metadata.index = df_metadata.index.astype(str)
adata_rec.obs['Stage'] = adata_rec.obs['orig_slice'].map(df_metadata['Stage'])
adata_rec.obsm['X_umap'] = adata_emb.obsm['X_umap'].copy()

# cluster
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=10, random_state=0)
adata_rec.obs["kmeans"] = kmeans.fit_predict(adata_rec.obsm["X_umap"])
adata_rec.obs['kmeans'] = adata_rec.obs['kmeans'].astype('category')
sc.settings.figdir = "./plot/"
# sc.pl.umap(adata_rec, color='kmeans', title=f"{data_name}_cluster",save = f".{data_name}_cluster.pdf")
# sc.pl.umap(adata_rec, color='orig_slice', title=f"{data_name}_batch",save = f".{data_name}_batch.pdf")
adata_rec.obs['pre'] = adata_rec.obs['kmeans']
adata_rec.write(f"./temp/{data_name}_cluster_rec.h5ad")
adata_emb.write(f"./temp/{data_name}_cluster_emb.h5ad")

# Domain-phenotype 

sorted_batch = sorted(adata_rec.obs['orig_slice'].unique())
adata_rec.obs['batch_name'] = adata_rec.obs['orig_slice']
adata_rec.obs['pre'] = adata_rec.obs['pre'].astype(str)
adata_slice, cluster_top_genes = Slice_Measures(adata_rec, sorted_batch, n_top_genes=10)
adata_slice.obs['batch_name'] = adata_slice.obs.index
common = adata_slice.obs_names.intersection(df_metadata.index)
adata_slice.obs = df_metadata.loc[common].copy()
sc.pp.scale(adata_slice, zero_center=True, max_value=None)
obs_df = adata_slice.obs.copy()
obs_df['Stage'] = obs_df['Stage'].astype(str)
stage_categories = sorted(obs_df['Stage'].unique())
train_samples, test_samples = train_test_split(
    obs_df.index,
    test_size=0.5,
    stratify=obs_df['Stage'],
    random_state=12
)
adata_train = adata_slice[adata_slice.obs.index.isin(train_samples)].copy()
adata_test  = adata_slice[adata_slice.obs.index.isin(test_samples)].copy()
cat_train = pd.Categorical(adata_train.obs["Stage"], categories=stage_categories)
adata_train.uns["grading"] = cat_train.codes
adata_train.uns["grading_mapping"] = stage_categories
cat_test = pd.Categorical(adata_test.obs["Stage"], categories=stage_categories)
adata_test.uns["grading"] = cat_test.codes
adata_test, model_1 = train_Prediction_Model_multiclass(adata_train, adata_test, hidden_dim=48, lr=0.005, n_epochs=60)
y_true = adata_test.uns['grading']
y_pred = adata_test.uns['pred_grading']
acc_1 = accuracy_score(y_true, y_pred)
adata_train, model_2 = train_Prediction_Model_multiclass(adata_test, adata_train, hidden_dim=48, lr=0.005, n_epochs=60)
y_true = adata_train.uns['grading']
y_pred = adata_train.uns['pred_grading']
acc_2 = accuracy_score(y_true, y_pred)
print(f"adata_train predict adata_test（acc Score）: {acc_1:.4f}")
print(f"adata_test predict adata_train（acc Score）: {acc_2:.4f}")
print(f"average（acc Score）: {(acc_1 + acc_2)/2:.4f}")

adata_test.obs['dataset'] = 'test'
adata_train.obs['dataset'] = 'train'
adata_all = sc.concat([adata_train, adata_test], join='inner', label='batch', keys=['train','test'])
adata_train.obs['grading'] = pd.Series(adata_train.uns['grading'], index=adata_train.obs_names)
adata_train.obs['pred_grading'] = pd.Series(adata_train.uns['pred_grading'], index=adata_train.obs_names)
adata_test.obs['grading'] = pd.Series(adata_test.uns['grading'], index=adata_test.obs_names)
adata_test.obs['pred_grading'] = pd.Series(adata_test.uns['pred_grading'], index=adata_test.obs_names)
adata_all = sc.concat([adata_train, adata_test], join='inner')
mapping = adata_train.uns["grading_mapping"]
mapping_dict = dict(enumerate(mapping))
adata_all.obs['Stage_true'] = pd.Series(adata_all.obs['grading']).map(mapping_dict).values
adata_all.obs['Stage_pred'] = pd.Series(adata_all.obs['pred_grading']).map(mapping_dict).values

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
y_true = adata_all.obs['Stage_true']
y_pred = adata_all.obs['Stage_pred']
labels = sorted(y_true.unique())
cm = confusion_matrix(y_true, y_pred, labels=labels)
cm_ratio = cm.astype(float) / cm.sum(axis=1, keepdims=True)
cmap_custom = LinearSegmentedColormap.from_list("custom_cmap",["#ffffff", "#ff7f50", "#8b0000"])
plt.figure(figsize=(5,4))
sns.heatmap(
    cm_ratio,
    annot=True,
    fmt='.2f',
    cmap=cmap_custom, #'Blues',
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 12} 
)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Pred", fontsize=14)
plt.ylabel("True", fontsize=14)
plt.title(f"Acc Score: {(acc_1 + acc_2)/2:.2f}", fontsize=16)
plt.tight_layout()
plt.savefig(f"/home/chenzhitong/czt/MultiGFT/4-test/plot/{config.data_name}_Fig1.pdf", bbox_inches='tight')
plt.show()

model = model_1 #model_2
df_feat_imp = compute_stage_feature_importance(adata_train, model)
# df_feat_imp = compute_stage_feature_importance(adata_test, model)
df_stage_cluster = compute_stage_cluster_importance_signed(df_feat_imp, cluster_top_genes, method = 'sum')
df_stage_cluster.index = stage_categories
import matplotlib.pyplot as plt
import seaborn as sns
cmap_custom = LinearSegmentedColormap.from_list("custom_cmap",["#6f8cbd", "#ffffff", "#8b0000"])
plt.figure(figsize=(8, 3))
sns.heatmap(
    df_stage_cluster,
    cmap=cmap_custom, #'bwr',
    annot=False,
    # fmt=".3f",
    # linewidths=0.5,
    # cbar_kws={"shrink": 0.8}
)
plt.title("Phenotype–domain importance", fontsize=18)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.xlabel("Domain")
plt.ylabel("Phenotype")
plt.tight_layout()
plt.savefig(f"/home/chenzhitong/czt/MultiGFT/4-test/plot/{config.data_name}_Fig2.pdf", bbox_inches='tight')
plt.show()