# Tutorial 3. Multi-slice spatial domain label transfer and spatial domain phenotype association analysis

import scanpy as sc
from MultiGFT.config import Config
from MultiGFT.function import *
from MultiGFT.model_regress import GATModel
from MultiGFT.train import *
from torch.optim import Adam
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from scipy.sparse import csr_matrix, save_npz, load_npz
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, adjusted_rand_score
import anndata
from torch.optim.lr_scheduler import StepLR
from matplotlib.pyplot import rc_context
from MultiGFT.model_regress import GATModel_multi_LT
set_random_seed(12345)

config = Config(DB="IPF")

adata_ref,adata_tar,adata_ref_env,adata_tar_env = data_preprocessing_multi_LT(config, dir_use = "/home/chenzhitong/czt/MultiGFT/4-test/temp/")
adata_list, adata_banksy_list = reload_adatas_from_dir("/home/chenzhitong/czt/MultiGFT/4-test/temp/", config.data_name)
for slice_name, adata in adata_list.items():
    adata.obs['orig_slice'] = slice_name
print("Data loaded successfully")
adata_gss_list, adjacency_all = process_adata_list_with_gss(adata_list, resolution=config.data_resolution, adata_env_dict=adata_banksy_list)
print("Graph signal shifting complete")
select_cells = min(500, min(adata.shape[0] for adata in adata_gss_list.values()))
select_adata = sample_and_merge_adata(adata_gss_list, select_cells)
obtain_genenet(select_adata, cut=0.5, number = 10000) #0.5
gene_net = select_adata.uns['genenet']
adata_merged = merge_adata_with_origin(adata_gss_list)
adata_reconsitution = GFT_batch_correct(adata_merged.T, csr_matrix(gene_net))
adata_reconsitution = adata_reconsitution.T
print("Batch connection complete")
adata_reconsitution = anndata.AnnData(X = adata_reconsitution, obs = adata_merged.obs.copy())
ref_tar_graph = construct_graph_batch_multi(adata_reconsitution, adjacency_all, sim_threshold=0.3, k=6)
print("Batch-to-batch edge connection complete")
adata_reconsitution.write(f"./temp/{config.data_name}_reconsitution.h5ad")
sparse.save_npz(f"./temp/{config.data_name}_graph.npz", ref_tar_graph)
# adata_reconsitution = sc.read(f"./temp/{config.data_name}_reconsitution.h5ad")
# ref_tar_graph = load_npz(f"./temp/{config.data_name}_graph.npz")

slice_codes = pd.Categorical(adata_reconsitution.obs['orig_slice']).codes
adata_slice = torch.tensor(slice_codes, dtype=torch.long).to(config.device)
adata_slice_str = adata_reconsitution.obs['orig_slice']
ref_cells = adata_reconsitution.obs['orig_slice'].astype(str).str.startswith(config.ref)
ref_categories = sorted(adata_reconsitution.obs.loc[ref_cells, 'cluster'].dropna().unique())
label_dict = {c:i for i,c in enumerate(ref_categories)}
cluster_codes = adata_reconsitution.obs['cluster'].map(label_dict)
adata_cluster = torch.tensor(cluster_codes.values,dtype=torch.long).to(config.device)
n_cluster = len(label_dict)
ref_mask = torch.tensor(adata_reconsitution.obs['orig_slice'].astype(str).str.startswith(config.ref).values,dtype=torch.bool).to(config.device)
ref_mask_label = (ref_mask & (adata_cluster >= 0))

# GAT

adata_X = torch.tensor(adata_reconsitution.X.toarray(), dtype=torch.float32).to(device=config.device)
edge_index = torch.tensor([ref_tar_graph.tocoo().row, ref_tar_graph.tocoo().col], dtype=torch.long).to(device=config.device)
data = Data(x=adata_X, edge_index=edge_index, y = adata_slice)
g = torch.Generator()
g.manual_seed(12345)
train_loader = GeoDataLoader([data], shuffle=True, generator=g)
model = GATModel_multi_LT(input_dim=adata_X.shape[1],hidden_dim=32,slice_label=adata_slice,n_cluster=n_cluster,num_heads=4)
model.to(device=config.device)
optimizer = Adam(model.parameters(), lr=0.005)
for epoch in range(100):
    loss = train_multi_LT(model, train_loader, adata_slice, adata_cluster, ref_mask_label, optimizer, config.data_resolution, config.device, config) #, scheduler
    print(f'Epoch {epoch+1}, Loss: {loss}')
tar_pre_labels, tar_Dscore = evaluate_multi_LT(model,train_loader,adata_slice,adata_cluster,ref_mask,config,data_name=config.data_name)

# tar_pre_labels = np.loadtxt(f"./output/{config.data_name}_tar_pre_labels.txt", dtype=int)
# tar_Dscore = np.loadtxt(f"./output/{config.data_name}_tar_Dscore.txt")
idx2label = {v: k for k, v in label_dict.items()}
tar_labels_pre_save = [idx2label[int(label)] for label in tar_pre_labels]
with open(f"./output/{config.data_name}_predictions.txt", "w") as f:
    for item in tar_labels_pre_save:
        f.write(f"{item}\n")
adata_tar = adata_reconsitution[~ref_mask.cpu().numpy(), :]
row_max_indices = tar_pre_labels
tar_labels_new = [
    "Unknown" if (tar_Dscore[i, idx] < 0.00008) else label
    for i, (label, idx) in enumerate(zip(tar_labels_pre_save, row_max_indices))
]
adata_tar.obs['predictions'] = tar_labels_new
adata_tar.obs['predictions'].value_counts(normalize=True)
with open(f"./output/{config.data_name}_predictions_new.txt", 'w') as f:
    for item in tar_labels_new:
        f.write(f"{item}\n")
# with open(f"./output/{config.data_name}_predictions_new.txt", 'r') as f:
#     lines = f.readlines()
# predictions = [line.strip() for line in lines]

# Plot

use = 'IPF_d1'
adata_use = sc.read(f'/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/{use}.h5ad')
file_path = f"./output/{config.data_name}_predictions_new.txt"
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()
    lines = content.split('\n')
lines = lines[:-1]
adata_use.obs['predictions'] = adata_tar[adata_tar.obs['orig_slice'] == f'{use}'].copy().obs['predictions']
all_clusters = ['Airway','Alveolar','Immune','Macrophage_FABP4','Macrophage_SPP1','SMCs_Adv_Meso','Unknown']
cluster_colors = dict(zip(all_clusters, ['#1f77b4','#ff7f0e','#2ca02c','#e377c2','#9467bd','#8c564b','#d62728']))
cluster_colors = dict(zip(all_clusters, ['#BDBDBD','#BDBDBD','#BDBDBD','#BDBDBD','#BDBDBD','#BDBDBD','#d62728']))
adata_use.obs['predictions'] = adata_use.obs['predictions'].astype('category').cat.set_categories(all_clusters); 
adata_use.uns['predictions_colors'] = [cluster_colors[c] for c in all_clusters]
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 6))
with rc_context({'figure.figsize': (6, 6)}):
    sc.pl.spatial(
        adata_use, 
        color='predictions',
        basis='spatial',
        img_key=None,
        alpha_img=0.6,
        size=1.5,
        ax=ax,
        show=False,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_title('')
    plt.savefig(f"/home/chenzhitong/czt/MultiGFT/4-test/plot/IPF_Fig1_{use}_unknow.pdf", bbox_inches='tight', pad_inches=0)
    plt.show()

all_clusters = ['Airway','Alveolar','Immune','Macrophage_FABP4','Macrophage_SPP1','SMCs_Adv_Meso','Unknown']
cluster_colors = dict(zip(all_clusters, ['#1f77b4','#ff7f0e','#2ca02c','#e377c2','#9467bd','#8c564b','#d62728']))
sample_pred = {}
for use in ['IPF_d1','IPF_d2','IPF_d3','IPF_d4','IPF_d5']:
    adata_use = sc.read(f'/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/{use}.h5ad')
    adata_use.obs['predictions'] = adata_tar[adata_tar.obs['orig_slice'] == use].copy().obs['predictions']
    adata_use.obs['predictions'] = adata_use.obs['predictions'].astype('category').cat.set_categories(all_clusters)
    sample_pred[use] = adata_use.obs['predictions']
for use in ['IPF_h1','IPF_h2','IPF_h3','IPF_h4','IPF_h5','IPF_h6']:
    adata_use = sc.read(f'/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/{use}.h5ad')
    adata_use.obs['predictions'] = adata_use.obs['cluster'].astype('category').cat.set_categories(all_clusters)
    sample_pred[use] = adata_use.obs['predictions']
composition = pd.DataFrame({sample: data.value_counts(normalize=True) for sample, data in sample_pred.items()}).T.fillna(0)
composition = composition[all_clusters]
fig, ax = plt.subplots(figsize=(8,3))
bottom = pd.Series(0, index=composition.index)
for cluster in all_clusters:
    ax.bar(
        composition.index,
        composition[cluster],
        bottom=bottom,
        label=cluster,
        color=cluster_colors[cluster]
    )
    bottom += composition[cluster]
ax.set_ylabel('Domain proportion', fontsize=13)
ax.set_xlabel('', fontsize=12)
ax.set_ylim(0,1)
ax.tick_params(axis='x', rotation=45, labelsize=14)
ax.tick_params(axis='y', labelsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('/home/chenzhitong/czt/MultiGFT/4-test/plot/IPF_Fig2_domain_composition.pdf',bbox_inches='tight')
plt.show()

# Domain-phenotype 

adata_ref = adata_reconsitution[ref_mask.cpu().numpy(), :]
adata_ref.obs['predictions'] = adata_ref.obs['cluster']
adata_ref.obs['Stage'] = 'Healthy'
adata_tar.obs['Stage'] = 'Disease'
adata = anndata.concat([adata_ref, adata_tar],axis=0,join='outer',label='batch',keys=['ref', 'tar'],index_unique='-',merge='same')
adata.obs['Stage'] = adata.obs['Stage'].astype('category')
sorted_batch = sorted(adata.obs['orig_slice'].unique())
adata.obs['batch_name'] = adata.obs['orig_slice']
adata_slice, cluster_top_genes = Slice_Measures(adata, sorted_batch, key='predictions', n_top_genes=10)
adata_slice.obs['batch_name'] = adata_slice.obs.index
adata_slice.obs["Stage"] = ["Healthy" if "_h" in x else "Disease" for x in adata_slice.obs_names]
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
adata_test, model_1 = train_Prediction_Model_multiclass(adata_train, adata_test, hidden_dim=24, lr=0.005, n_epochs=60)
y_true = adata_test.uns['grading']
y_pred = adata_test.uns['pred_grading']
acc_1 = accuracy_score(y_true, y_pred)
adata_train, model_2 = train_Prediction_Model_multiclass(adata_test, adata_train, hidden_dim=24, lr=0.005, n_epochs=60)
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
plt.figure(figsize=(4.5,4))
sns.heatmap(
    cm_ratio,
    annot=True,
    fmt='.1f',
    cmap=cmap_custom, #'Blues',
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 20} 
)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.xlabel("Pred", fontsize=18)
plt.ylabel("True", fontsize=18)
plt.title(f"Acc Score: {(acc_1 + acc_2)/2:.2f}", fontsize=20)
plt.tight_layout()
plt.savefig(f"/home/chenzhitong/czt/MultiGFT/4-test/plot/IPF_Fig3.pdf", bbox_inches='tight')
plt.show()

model = model_2 #model_1
df_feat_imp = compute_stage_feature_importance(adata_train, model)
df_stage_cluster = compute_stage_cluster_importance_signed(df_feat_imp, cluster_top_genes, method = 'sum')
df_stage_cluster.index = stage_categories
df_stage_cluster.columns = df_stage_cluster.columns.str.replace("Cluster_", "", regex=False)
import matplotlib.pyplot as plt
import seaborn as sns
cmap_custom = LinearSegmentedColormap.from_list("custom_cmap",["#6f8cbd", "#ffffff", "#8b0000"])
plt.figure(figsize=(8, 4))
sns.heatmap(
    df_stage_cluster,
    cmap=cmap_custom, #'bwr',
    annot=False,
    # fmt=".3f",
    # linewidths=0.5,
    # cbar_kws={"shrink": 0.8}
)
plt.title("Phenotype–domain importance", fontsize=18)
plt.xticks(fontsize=13, rotation=45)
plt.yticks(fontsize=13)
plt.xlabel("Domain")
plt.ylabel("Phenotype")
plt.tight_layout()
plt.savefig(f"/home/chenzhitong/czt/MultiGFT/4-test/plot/IPF_Fig4.pdf", bbox_inches='tight')
plt.show()