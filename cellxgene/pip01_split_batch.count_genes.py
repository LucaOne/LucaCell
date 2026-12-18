import os
home_dir = os.path.expanduser('~')
print(home_dir)
os.chdir(f'{home_dir}/cellxgene')
os.makedirs('batch',exist_ok=True)
os.makedirs('batch_gene',exist_ok=True)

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


url_list_file = f'{home_dir}/cellxgene/all_url.txt'
url_list = pd.read_csv(url_list_file,header=None)
dataset_id_list = [re.sub('.h5ad','',re.sub('.*/','',i)) for i in url_list[0]]

# grep '.* (' nohup.out*|sed 's#.*(##'|sed 's#,.*##'|sort | uniq -c | sort -rn|head -30
dataset_id_to_rm = ['04839ec9-2dca-4a3e-8a4c-4d161cab93aa',
                    '0f89caf2-2f9e-4a78-9c70-3017b01394ed',
                    '138df08f-c0e1-4100-9c7b-e6458d283014',
                    '16cf4e50-b3f2-44ff-88e2-dcd23723c8f5',
                    '34d857fa-ec90-4315-b576-148be74dec89',
                    '56a67dce-5577-4bf8-a8e8-9c6a3e503856',
                    '66b25932-6527-4186-91a8-bb5a919380b2',
                    '7024c270-466a-461f-8210-5e1842aea485',
                    '766b0b75-3c58-4c9c-b831-58fadaed27b6',
                    '7bb71564-0439-4a60-ac72-268b179d5e54',
                    '86720916-22ab-4544-b433-97f947c2b9ff',
                    '8eeafb85-2892-4833-97c3-64d2b2d45911',
                    '944d1832-f114-425a-bba8-d1b6ae640753',
                    '95ce1f9e-32ae-4386-afd4-b3cc969cb843',
                    'e1326f4d-e950-4693-83f9-0843d86dd74f',
                    ]

dataset_id_list = list(set(dataset_id_list) - set(dataset_id_to_rm))

# fa_file = 'hg38.ensGene_genes.fa' # mm10.ensGene_genes.fa
# fa_len_list = pd.read_csv(f"{fa_file}.len",sep='\t')
# all_genes = fa_len_list.iloc[:,0].tolist()
fa_file_list = [f'{home_dir}/cellxgene/hg38.ensGene_genes.fa',
                f'{home_dir}/cellxgene/mm10.ensGene_genes.fa']
all_genes = []
for f in fa_file_list:
    fa_len_list = fa_len_list = pd.read_csv(f"{f}.len",sep='\t')
    all_genes = all_genes + fa_len_list.iloc[:,0].tolist()

def normalize_data_cellxgene(dataset_id):
    import pandas as pd
    import scanpy as sc
    import re
    import numpy as np
    import pickle
    from scipy.sparse import csr_matrix
    import glob
    import os
    import gc
    in_dir = f'{home_dir}/cellxgene/datasets/'
    h5ad_file = f"{in_dir}/{dataset_id}.h5ad"
    if not os.path.exists(h5ad_file):
        print(f"no file {h5ad_file}",flush=True)
        return
    # #
    out_dir = f'{home_dir}/data/cellxgene/batch/'
    # file_path = f'{out_dir}/{dataset_id}_*.pkl_for_none'
    # if len(glob.glob(file_path)) > 0:
    #     print(f"file for {dataset_id} exists...",flush=True)
    #     return
    file_path = f'{out_dir}/{dataset_id}*.pkl*'
    files = glob.glob(file_path)
    files = [file for file in files if '_ncells100000_' not in file]
    if len(files) > 0:
        print(f"file for {dataset_id} exists...",flush=True)
        return
    # 
    normalized_data = {}
    cellxgene_id = np.where([dataset_id in x for x in cellxgene_dataset_table['url']])[0][0]
    # Assay 
    Assay = cellxgene_dataset_table.iloc[cellxgene_id,]['Assay']
    if Assay not in scRNA_seq_assays:
        print(f"{dataset_id} not scRNA-seq",flush=True)
        # out_file = f"{out_dir}/{dataset_id}_not_scRNA-seq.pkl_for_none"
        # with open(out_file, 'wb') as f:
        #     pickle.dump(normalized_data, f)
        # return
    # # Disease
    # Disease = cellxgene_dataset_table.iloc[cellxgene_id,]['Disease']
    # if Disease not in ['normal']:
    #     print(f"{dataset_id} not Disease normal",flush=True)
    #     out_file = f"{out_dir}/{dataset_id}_not_Disease_normal.pkl_for_none"
    #     with open(out_file, 'wb') as f:
    #         pickle.dump(normalized_data, f)
    #     return
    # Organism
    Organism = cellxgene_dataset_table.iloc[cellxgene_id,]['Organism']
    if Organism not in ['Homo sapiens','Mus musculus']:
        print(f"{dataset_id} not human or mouse",flush=True)
        # out_file = f"{out_dir}/{dataset_id}_not_human_or_mouse.pkl_for_none"
        # with open(out_file, 'wb') as f:
        #     pickle.dump(normalized_data, f)
        # return
    if cellxgene_dataset_table.iloc[cellxgene_id,]['Organism'] == 'Homo sapiens':
        fa_file = f'{home_dir}/sunyan4/data/cellxgene/hg38.ensGene_genes.fa'
    elif cellxgene_dataset_table.iloc[cellxgene_id,]['Organism'] == 'Mus musculus':
        fa_file = f'{home_dir}/sunyan4/data/cellxgene/mm10.ensGene_genes.fa'
    else:
        fa_file = ''
    #
    # fa_len_list = pd.read_csv(f"{fa_file}.len",sep='\t')
    # all_genes = fa_len_list.iloc[:,0].tolist()
    adata = sc.read_h5ad(h5ad_file)
    print(f"{dataset_id} {adata.shape}",flush=True)
    # 保留疾病样本
    print(f"{dataset_id} {adata.obs['disease'].value_counts()}",flush=True)
    # adata = adata[adata.obs['disease'].isin(['normal','Normal']),:].copy()
    # 只取人和小鼠
    print(f"{dataset_id} {adata.obs['organism'].value_counts()}",flush=True)
    # if not all(adata.obs['organism'].isin(['Homo sapiens','Mus musculus'])):
    #     adata = adata[adata.obs['organism'].isin(['Homo sapiens','Mus musculus']),:].copy() 
    #     gc.collect()
    # 只取scRNA-Seq
    print(f"{dataset_id} {adata.obs['assay'].value_counts()}",flush=True)
    # if not all(adata.obs['assay'].isin(scRNA_seq_assays)):
    #     adata = adata[adata.obs['assay'].isin(scRNA_seq_assays),:].copy() 
    #     gc.collect()
    # 只取primary data
    adata.obs.is_primary_data.value_counts()
    print(f"{dataset_id} {adata.obs['is_primary_data'].value_counts()}",flush=True)
    if not any(adata.obs['is_primary_data']):
        print(f'{dataset_id} has no primary data',flush=True)
        out_file = f"{out_dir}/{dataset_id}_no_primary_data.pkl_for_none"
        with open(out_file, 'wb') as f:
            pickle.dump(normalized_data, f)
        return
    #
    raw_lable = 'Raw'
    if adata.raw is None:
        print(f'{dataset_id} has no adata.raw, use adata',flush=True)
        raw_lable = 'NoRaw'
        # return
    else:
        adata = adata.raw.to_adata()
    #
    if np.any(np.abs(np.mod(adata.X.data, 1)) > 1e-6):
        print(f'{dataset_id} count not interger',flush=True)
        out_file = f"{out_dir}/{dataset_id}_count_not_interger.pkl_for_none"
        with open(out_file, 'wb') as f:
            pickle.dump(normalized_data, f)
        return
    #
    # 筛选细胞
    mask = (adata.obs['organism'].isin(['Homo sapiens','Mus musculus'])) & \
       (adata.obs['assay'].isin(scRNA_seq_assays)) & \
       (adata.obs['is_primary_data'] == True)
    #
    cells = adata.obs.index[mask].tolist()
    if len(cells) <= 0:
        print(f'{dataset_id} has no cells',flush=True)
        out_file = f"{out_dir}/{dataset_id}_no_cells.pkl_for_none"
        with open(out_file, 'wb') as f:
            pickle.dump(normalized_data, f)
        return
    # 筛选基因
    genes = [i for i in all_genes if i in adata.var.index]
    if len(genes) <= 0:
        print(f'{dataset_id} has no genes',flush=True)
        out_file = f"{out_dir}/{dataset_id}_no_genes.pkl_for_none"
        with open(out_file, 'wb') as f:
            pickle.dump(normalized_data, f)
        return
    #
    # cells = [cells[i] for i in [1,2]]
    # genes = [genes[i] for i in [0,15832]]
    #
    batch_size = 100000
    cells_batchs = [cells[i:(i + batch_size)] for i in range(0, len(cells), batch_size)]
    #
    for batch in range(len(cells_batchs)):
        file_path = f'{out_dir}/{dataset_id}_batch{batch}*.pkl'
        if len(glob.glob(file_path)) > 0:
            print(f"file for {dataset_id} batch{batch} exists...",flush=True)
            continue
        print(f"{dataset_id} batch {batch}",flush=True)
        cells_in_batch = cells_batchs[batch]
        adata_raw1 = adata[cells_in_batch,genes].copy()
        count_matrix = adata_raw1.X #.toarray()
        var = adata_raw1.var.copy()
        obs = adata.obs.loc[cells_in_batch,:].copy()
        obs['raw_cell_id'] = obs.index.to_list()
        obs['unique_cell_id'] = [f"{dataset_id}_batch{batch}_{i}" for i in range(obs.shape[0])]
        obs.index = obs['unique_cell_id'].to_list()
        #
        # 去掉全为0的列（基因）
        # Step 1: 找出哪些列不全为 0
        non_zero_cols = (count_matrix.getnnz(axis=0) > 0)
        if not np.all(non_zero_cols):
            # Step 2: 过滤 count_matrix
            count_matrix = count_matrix[:, non_zero_cols]
            # Step 3: 过滤 var DataFrame
            var = var[non_zero_cols]
            # genes = np.array(genes)[non_zero_cols].tolist()
        #
        # 去掉全为0的行（细胞）
        # Step 1: 找出哪些行不全为 0
        non_zero_rows = (count_matrix.getnnz(axis=1) > 0)  # 布尔数组，True 表示该细胞非全零
        if not np.all(non_zero_rows):
            # Step 2: 过滤 count_matrix
            count_matrix = count_matrix[non_zero_rows, :]
            # Step 3: 过滤 obs DataFrame
            obs = obs[non_zero_rows]
        #
        cell_count = count_matrix.getnnz(axis=0)
        gene_ids = var.index.values
        gene_expr_count = {}
        gene_expr_count['count'] = cell_count
        gene_expr_count['gene_id'] = gene_ids
        # 保存基因频率文件
        out_dir_gene = f'{home_dir}/cellxgene/batch_gene/'
        out_file_gene = f"{out_dir_gene}/{dataset_id}_batch{batch}_ncells{count_matrix.shape[0]}_nfeatures{count_matrix.shape[1]}_gene_count.pkl"
        with open(out_file_gene, 'wb') as f:
            pickle.dump(gene_expr_count, f)
        #
        normalized_data = {}
        normalized_data['count_matrix'] = count_matrix
        normalized_data['obs'] = obs
        normalized_data['var'] = var
        normalized_data['n_cell'] = count_matrix.shape[0]
        normalized_data['fasta_file'] = fa_file
        #
        # 保存 normalized_data 到文件
        out_file = f"{out_dir}/{dataset_id}_batch{batch}_ncells{count_matrix.shape[0]}_nfeatures{count_matrix.shape[1]}_{raw_lable}.pkl"
        with open(out_file, 'wb') as f:
            pickle.dump(normalized_data, f)
        #
        # # 从文件中加载 normalized_data
        # with open(out_file, 'rb') as f:
        #     loaded_normalized_data = pickle.load(f)


# for dataset_id in dataset_id_list:
#     normalize_data_cellxgene(dataset_id)

from joblib import Parallel, delayed
import tqdm
Parallel(n_jobs=3)(
    delayed(normalize_data_cellxgene)(dataset_id)
    for dataset_id in tqdm.tqdm(dataset_id_list)
)

################ count genes ################
import pandas as pd
import numpy as np
import pickle 
import glob
import os
import re
from Bio import SeqIO
import csv
import tqdm 

fa_file_list = [f'{home_dir}/cellxgene/hg38.ensGene_genes.fa',
                f'{home_dir}/cellxgene/mm10.ensGene_genes.fa']
all_genes = []
for f in fa_file_list:
    fa_len_list = fa_len_list = pd.read_csv(f"{f}.len",sep='\t')
    all_genes = all_genes + fa_len_list.iloc[:,0].tolist()

gene_info = pd.DataFrame(
    {'gene_id':all_genes}
)
gene_info.index = gene_info['gene_id'].values
#
gene_info['species'] = ''
gene_info.loc[gene_info['gene_id'].str.startswith('ENSG'),'species'] = 'human'
gene_info.loc[gene_info['gene_id'].str.startswith('ENSMUSG'),'species'] = 'mouse'

### load gene order
sorted_seq_ids = [] 
sorted_seq_ids = sorted_seq_ids + pd.read_csv(f'{home_dir}/cellxgene/hg38.ensGene.sorted.gene.list',
                                              header=None)[0].tolist()
sorted_seq_ids = sorted_seq_ids + pd.read_csv(f'{home_dir}/cellxgene/mm10.ensGene.sorted.gene.list',
                                              header=None)[0].tolist()
gene_info['genome_loc'] = -1
gene_info.loc[sorted_seq_ids,'genome_loc'] = range(1,len(sorted_seq_ids)+1)

### feature length
file_paths = [
    f'{home_dir}/cellxgene/hg38.ensGene_genes.fa.len',
    f'{home_dir}/cellxgene/mm10.ensGene_genes.fa.len'
]

dfs = []
for file_path in file_paths:
    # 读取文件，跳过注释行（以#开头的行）
    df = pd.read_csv(file_path, sep='\t', comment='#', header=None, names=['name', 'length'])
    dfs.append(df)

feature_length_df = pd.concat(dfs, ignore_index=True)
gene_info['feature_length'] = -1
gene_info.loc[feature_length_df['name'],'feature_length'] = feature_length_df['length'].values

### count gene expression
# 初始化
gene_info['n_expresed_cells'] = 0
n_human_cells = 0
n_mouse_cells = 0

# 获取文件列表
out_dir_gene = f'{home_dir}/cellxgene/batch_gene/'
files_gene = glob.glob(f'{out_dir_gene}/*.pkl*')

for fg in tqdm.tqdm(files_gene):
    # 提取细胞数
    match = re.search(r'_ncells(\d+)', fg)
    if not match: continue
    n_cells = int(match.group(1))
    with open(fg, 'rb') as f:
        data = pickle.load(f)
        # 构造 Series 性能更好，因为只有一列数据
        batch_series = pd.Series(data['count'], index=data['gene_id'])
    # 1. 过滤掉不在 gene_info 里的基因，防止 KeyError
    common_genes = batch_series.index.intersection(gene_info.index)
    batch_series = batch_series.loc[common_genes]
    if len(batch_series) == 0: continue
    # 2. 判断物种 (取第一个基因 ID 判断即可，效率更高)
    # first_gene = batch_series.index[0]
    if np.all(batch_series.index.str.startswith('ENSG')):
        n_human_cells += n_cells
    elif np.all(batch_series.index.str.startswith('ENSMUSG')):
        n_mouse_cells += n_cells
    else:
        print('multiple species')
    # 3. 安全累加
    # fill_value=0 确保如果某个基因在当前 batch 没出现，也不会变 NaN
    gene_info['n_expresed_cells'] = gene_info['n_expresed_cells'].add(batch_series, fill_value=0)

print(f"Total Human Cells: {n_human_cells}")
print(f"Total Mouse Cells: {n_mouse_cells}")

#
gene_info['n_total_cells'] = 0
gene_info.loc[gene_info['species'] == 'human','n_total_cells'] = n_human_cells
gene_info.loc[gene_info['species'] == 'mouse','n_total_cells'] = n_mouse_cells
gene_info['express_raio'] = gene_info['n_expresed_cells']/gene_info['n_total_cells']
np.sum(gene_info['express_raio'] > 0.05)
# gene_info = gene_info.sort_values('express_raio',ascending=False)
gene_info.to_parquet('gene_info.parquet')

gene_info = pq.read_table('gene_info.parquet').to_pandas()
gene_loc_human = gene_info[gene_info['species']=='human'].copy()
gene_loc_mouse = gene_info[gene_info['species']=='mouse'].copy()
gene_loc_mouse['genome_loc'] = (gene_loc_mouse['genome_loc']-min(gene_loc_mouse['genome_loc'])+1)

gene_loc_human[['gene_id','genome_loc']].to_csv('gene_loc_human.csv',index=False)
gene_loc_mouse[['gene_id','genome_loc']].to_csv('gene_loc_mouse.csv',index=False)

##########################
#### check 
import glob
out_dir = f'{home_dir}/cellxgene/batch/'
file_path = f'{out_dir}/*.pkl*'
files = glob.glob(file_path)

import pickle

def is_pkl_file_valid(file):
    try:
        with open(file, 'rb') as f:
            data = pickle.load(f)
        print(f"file {file} complete")
        return True
    except (pickle.UnpicklingError, EOFError, FileNotFoundError, Exception) as e:
        print(f"file {file} not complete: {e} *********************************")
        return False

# for file in files:
#     is_pkl_file_valid(file)

from joblib import Parallel, delayed
import tqdm
Parallel(n_jobs=10)(
    delayed(is_pkl_file_valid)(file)
    for file in tqdm.tqdm(files)
)
