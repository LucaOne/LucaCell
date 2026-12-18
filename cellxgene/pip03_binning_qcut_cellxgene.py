import os
home_dir = os.path.expanduser('~')
print(home_dir)
os.chdir(f'{home_dir}/cellxgene')

import pandas as pd
import scanpy as sc
import re

cellxgene_dataset_table = pd.read_csv(f'{home_dir}/cellxgene/cellxgene_dataset_list.csv',sep='\t')
cellxgene_dataset_table.Assay.value_counts()
assays = cellxgene_dataset_table.Assay.value_counts().index.tolist()
scRNA_seq_assays = ["10x 3' v3", 
                    "10x 3' v2", 
                    'sci-RNA-seq3', 
                    "10x 5' v1", 
                    'Smart-seq2', 
                    "10x 3' v1", 
                    "10x 3' transcription profiling", 
                    "10x 5' v2", 
                    'single-cell RNA sequencing', 
                    '10x multiome', 
                    'Smart-seq v4', 
                    'Drop-seq', 
                    'Patch-seq', 
                    'Seq-Well', 
                    'BD Rhapsody Targeted mRNA', 
                    "10x 5' transcription profiling", 
                    'TruDrop',  
                    'sci-Plex', 
                    '10x gene expression flex', 
                    'BD Rhapsody Whole Transcriptome Analysis', 
                    'ScaleBio single cell RNA sequencing', 
                    'CEL-seq2', 
                    'modified STRT-seq', 
                    'SPLiT-seq', 
                    'Seq-Well S3', 
                    'MARS-seq', 
                    'Smart-seq', 
                    'microwell-seq']

cellxgene_dataset_table['dataset_id'] = [re.sub('.h5ad','',re.sub('.*/','',i)) for i in cellxgene_dataset_table['url']]
scRNA_seq_dataset_ids = cellxgene_dataset_table[cellxgene_dataset_table.Assay.isin(scRNA_seq_assays)]['dataset_id'].tolist()

import pandas as pd
import numpy as np
import pickle 
import glob
import os
import re
from Bio import SeqIO
import csv
import pyarrow.parquet as pq

gene_info = pq.read_table('gene_info.parquet').to_pandas()

max_feature_length = 10240
max_n_pos_features = 2048
n_pos_bins = 50
max_n_neg_features = 1200
neg_bin = 0
gene_frequence_cutoff = 0.05

gene_info = gene_info.loc[gene_info['feature_length'] <= max_feature_length].copy()
sorted_seq_ids = gene_info.index.values
sorted_seq_ids_index = pd.Index(sorted_seq_ids)
# sorted_seq_ids_series = pd.Series(range(len(sorted_seq_ids)), index=sorted_seq_ids)
# sorted_seq_ids_set = set(sorted_seq_ids)
ENSG_idx = gene_info.index.str.startswith('ENSG')
high_frequence_idx = gene_info['express_raio'] > gene_frequence_cutoff
huamn_high_frequence_seq_set = set(gene_info.loc[(ENSG_idx) & high_frequence_idx].index.values)
huamn_low_frequence_seq_set = set(gene_info.loc[(ENSG_idx) & (~high_frequence_idx)].index.values)
mouse_high_frequence_seq_set = set(gene_info.loc[(~ENSG_idx) & (high_frequence_idx)].index.values)
mouse_low_frequence_seq_set = set(gene_info.loc[(~ENSG_idx) & (~high_frequence_idx)].index.values)

# load pickle
pkl_file_path = './batch/'
if os.path.exists(pkl_file_path):
    pkl_files = [f for f in os.listdir(pkl_file_path) if f.endswith('.pkl')]
    # pkl_files = [i for i in pkl_files if re.sub('_batch.*','',i) in scRNA_seq_dataset_ids]

## 对文件进行分组，每组1e6个细胞
# 提取 ncells 的函数
def extract_ncells(filename):
    match = re.search(r'_ncells(\d+)_', filename)
    if match:
        return int(match.group(1))
    else:
        raise ValueError(f"无法从文件名 {filename} 中提取 _ncells")

# 构造带 ncells 的元组列表：(filename, ncells)
file_info = [(f, extract_ncells(f)) for f in pkl_files]

# 按照 ncells 降序排序（这样大文件优先分配，有助于减少碎片）
file_info.sort(key=lambda x: x[1], reverse=True)

# 分组逻辑
target = 1_000_000
groups = []
current_group = []
current_total = 0
for filename, ncells in file_info:
    if current_total + ncells <= target:
        current_group.append((filename, ncells))
        current_total += ncells
    else:
        # 放不下了，保存当前组并新建一个
        groups.append((current_group, current_total))
        current_group = [(filename, ncells)]
        current_total = ncells

# 别忘了把最后一组也加上
if current_group:
    groups.append((current_group, current_total))

# # 输出结果
# for i, (group, total) in enumerate(groups):
#     print(f"\nGroup {i+1}（共 {total:,} cells）:")
#     for filename, ncells in group:
#         print(f"  {filename} -> {ncells:,} cells")

# sample_id, sample_type, gene_id.list, gene_seq.list, gene_expr.list, bin1, bin2

# from scipy.stats import rankdata
# def get_non_zero_bins(top_values, n_bins=100):
#     v_rank = rankdata(top_values, method='min')
#     # 将 rank 映射到 1-100
#     binned_values = np.ceil(v_rank / v_rank.max() * n_bins).astype(int)
#     return binned_values


def _digitize(x: np.ndarray, bins: np.ndarray, side="both") -> np.ndarray:
    """
    Digitize the data into bins. This method spreads data uniformly when bins
    have same values.

    Args:

    x (:class:`np.ndarray`):
        The data to digitize.
    bins (:class:`np.ndarray`):
        The bins to use for digitization, in increasing order.
    side (:class:`str`, optional):
        The side to use for digitization. If "one", the left side is used. If
        "both", the left and right side are used. Default to "one".

    Returns:

    :class:`np.ndarray`:
        The digitized data.
    """
    assert x.ndim == 1 and bins.ndim == 1
    left_digits = np.digitize(x, bins)
    if side == "one":
        return left_digits
    right_difits = np.digitize(x, bins, right=True)
    rands = np.random.rand(len(x))  # uniform random numbers
    digits = rands * (right_difits - left_digits) + left_digits
    digits = np.ceil(digits).astype(np.int64)
    return digits

def binning_nonzero_values(top_values, n_bins=100):          # from scgpt
    bins = np.quantile(top_values, np.linspace(0, 1, n_bins))
    binned_row = _digitize(top_values, bins)
    return binned_row


# for i in range(len(groups)):
def binning_group(i):
    print(f'group {i}: {groups[i]}',flush=True)
    group_files = groups[i][0]
    n_cells = groups[i][1]
    csv_file = f'binning_{max_n_pos_features}pos/group{i}.csv'
    csv_file_done = f'binning_{max_n_pos_features}pos/group{i}.done.csv'
    import glob
    files = glob.glob(csv_file_done)
    # with open(csv_file, 'r', encoding='utf-8') as f:
    #     num_rows = sum(1 for line in f)
    if len(files) > 0:
        print(f'{csv_file_done} exists ...')
        return
    import csv
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['sample_id', 'sample_type', 'organism', 'n_gene',
                         'feature_ids', 'qcut_bins', 'zero_feature_ids'])
        #
        for filename, ncells in group_files:
            if filename=='960a6515-d76e-4b49-8643-afc526b93b47_batch0_ncells44588_nfeatures26986_Raw.pkl':
                continue
            print(f"{filename}",flush=True)
            # load pkl
            import os
            file_path = os.path.join(pkl_file_path, filename)
            with open(file_path, 'rb') as f:
                normalized_data = pickle.load(f)
            count_matrix = normalized_data['count_matrix']
            obs = normalized_data['obs']
            var = normalized_data['var']
            fasta_file = normalized_data['fasta_file']
            # sort gene by chr
            sorted_index = sorted_seq_ids_index[sorted_seq_ids_index.isin(var.index)].tolist()
            count_matrix = count_matrix[:,var.index.get_indexer(sorted_index)]
            count_matrix.eliminate_zeros()
            # cpm_matrix = cpm_matrix[:,var.index.get_indexer(sorted_index)]
            var = var.loc[sorted_index]
            sample_type = 'RNA'
            if var.index[0].startswith('ENSG'):
                neg_seq_pool_hf = huamn_high_frequence_seq_set
                neg_seq_pool_lf = huamn_low_frequence_seq_set
                organism = 'human'
            elif var.index[0].startswith('ENSMUSG'):
                neg_seq_pool_hf = mouse_high_frequence_seq_set
                neg_seq_pool_lf = mouse_low_frequence_seq_set
                organism = 'mouse'
            neg_pool_hf_all_set = set(neg_seq_pool_hf)
            neg_pool_lf_all_set = set(neg_seq_pool_lf)
            #
            for cell_i in range(obs.shape[0]):
                sample_id = obs.index[cell_i]
                row = count_matrix[cell_i,]
                if row.nnz < 100:
                    print(f'{filename} {cell_i} {sample_id} no enough features')
                    continue
                # 获取该行中非零值的列索引和对应的值
                non_zero_indices0 = row.indices         # 所有非零值所在的列索引
                non_zero_values0 = row.data          # 所有非零值
                n_gene_raw = len(row.data)
                # 排序前先打乱，防止表达量为1的基因大量重复
                shuffle_idx = np.random.permutation(len(non_zero_values0))
                non_zero_indices = non_zero_indices0[shuffle_idx]
                non_zero_values = non_zero_values0[shuffle_idx]
                # # 按值从大到小排序，得到排序后的索引
                # sorted_indices = non_zero_indices[np.argsort(-non_zero_values)]
                # 从非0基因中完全随机抽样
                sorted_indices = non_zero_indices
                # 步骤2: 在这些非零值中找到最大的前max_n_features个值的索引
                top_indices = sorted_indices[:max_n_pos_features]
                top_indices = np.sort(top_indices)
                # 找出对应基因和表达量
                non_zero_feature_ids = var.index[top_indices]
                non_zero_expr = row[:,top_indices].toarray().flatten()
                # 分桶
                # binned_values_qcut = pd.qcut(non_zero_expr, q=n_pos_bins, labels=False, duplicates='drop') +1
                # binned_values = get_non_zero_bins(non_zero_expr,n_bins=n_pos_bins)
                binned_values = binning_nonzero_values(non_zero_expr,n_bins=n_pos_bins)
                # # 统计
                # values, counts = np.unique(binned_values_qcut, return_counts=True)
                # 0表达基因
                import random
                non_zero_feature_ids_set = set(var.index[top_indices])
                # 在预先筛选过的池子里减去当前细胞表达的基因
                current_hf_pool = list(neg_pool_hf_all_set - non_zero_feature_ids_set)
                current_lf_pool = list(neg_pool_lf_all_set - non_zero_feature_ids_set)
                num_hf = max_n_neg_features // 2
                zero_feature_ids_hf = random.sample(current_hf_pool, min(len(current_hf_pool), num_hf))
                num_lf = max_n_neg_features - len(zero_feature_ids_hf)
                zero_feature_ids_lf = random.sample(current_lf_pool, min(len(current_lf_pool), num_lf))
                zero_feature_ids = zero_feature_ids_hf+zero_feature_ids_lf
                # 保存
                n_gene = len(non_zero_feature_ids)
                n_bin = len(np.unique(binned_values))
                cell_record = [sample_id,sample_type,organism,
                               #fasta_file,
                               #'fa',
                               f'{n_gene_raw}genesRaw_{n_gene}genes_{n_bin}bins',
                               non_zero_feature_ids.tolist(),
                               binned_values.tolist(),
                               zero_feature_ids,
                               ]
                # print(pd.Series(binned_values).value_counts())
                writer.writerow(cell_record)
    os.rename(csv_file, csv_file_done)


from joblib import Parallel, delayed
import tqdm
Parallel(n_jobs=9)(
    delayed(binning_group)(i) for i in tqdm.tqdm(range(len(groups)))
)


# 960a6515-d76e-4b49-8643-afc526b93b47_batch0_ncells44588_nfeatures26986_Raw.pkl
