import os
home_dir = os.path.expanduser('~')
print(home_dir)
os.chdir(f'{home_dir}/cellxgene')

import pandas as pd
import numpy as np
import pickle 
import glob
import os
import re
from Bio import SeqIO
import pyarrow.parquet as pq

# load pickle list
pkl_file_path = 'batch/'
if os.path.exists(pkl_file_path):
    pkl_files = [f for f in os.listdir(pkl_file_path) if f.endswith('.pkl')]

# read obs
import pandas as pd
import numpy as np
import pickle
import tqdm
from joblib import Parallel, delayed
import pyarrow as pa
from pyarrow import Table, concat_tables
import re

# 统一的Schema
schema = pa.schema(
    [
        ("unique_cell_id", pa.string()),
        ("raw_cell_id", pa.string()),
        ("dataset_id", pa.dictionary(pa.int32(), pa.string())),
        ("collection_id", pa.dictionary(pa.int32(), pa.string())),
        ("sample_uuid", pa.dictionary(pa.int32(), pa.string())),
        ("organism", pa.dictionary(pa.int32(), pa.string())),
        ("assay", pa.dictionary(pa.int32(), pa.string())),
        ("assay_ontology_term_id", pa.dictionary(pa.int32(), pa.string())),
        ("cell_type", pa.dictionary(pa.int32(), pa.string())),
        ("cell_type_ontology_term_id", pa.dictionary(pa.int32(), pa.string())),
        ("development_stage", pa.dictionary(pa.int32(), pa.string())),
        (
            "development_stage_ontology_term_id",
            pa.dictionary(pa.int32(), pa.string()),
        ),
        ("disease", pa.dictionary(pa.int32(), pa.string())),
        ("disease_ontology_term_id", pa.dictionary(pa.int32(), pa.string())),
        ("donor_id", pa.dictionary(pa.int32(), pa.string())),
        ("is_primary_data", pa.bool_()),
        ("self_reported_ethnicity", pa.dictionary(pa.int32(), pa.string())),
        (
            "self_reported_ethnicity_ontology_term_id",
            pa.dictionary(pa.int32(), pa.string()),
        ),
        ("sex", pa.dictionary(pa.int32(), pa.string())),
        ("sex_ontology_term_id", pa.dictionary(pa.int32(), pa.string())),
        ("suspension_type", pa.dictionary(pa.int32(), pa.string())),
        ("tissue", pa.dictionary(pa.int32(), pa.string())),
        ("tissue_ontology_term_id", pa.dictionary(pa.int32(), pa.string())),
        ("tissue_general", pa.float64()),
        ("tissue_general_ontology_term_id", pa.float64()),
        ("raw_sum", pa.float64()),
        ("nnz", pa.float64()),
        ("raw_mean_nnz", pa.float64()),
        ("raw_variance_nnz", pa.float64()),
        ("n_measured_vars", pa.float64()),
        ("Cell", pa.string()),  # 修改这里，确保Cell字段存在于schema中
    ]
)
# 提取所有列名
all_columns = schema.names

# 重命名并填充缺失列
adjusted_tables = []

def process_single_table(pkl_file):
    print(pkl_file,flush=True)
    dataset_id = re.sub('_.*','',pkl_file)
    file_path = os.path.join(pkl_file_path, pkl_file)
    with open(file_path, 'rb') as f:
        normalized_data = pickle.load(f)
        df = normalized_data['obs']
        df['dataset_id']=dataset_id
        obs_type = type(df)
    # 重命名列
    if "Cell" in df.columns:
        df.rename(columns={"Cell": "__index_level_0__"}, inplace=True)
    # 一次性构造缺失列，效率更高
    missing_cols = list(set(all_columns) - set(df.columns))
    if missing_cols:
        # 构造一个全为空的数据框一次性合并
        empty_df = pd.DataFrame(pd.NA, index=df.index, columns=missing_cols)
        df = pd.concat([df, empty_df], axis=1)
    # # 确保所有列都存在，不存在的填充为0或NA
    # for col in all_columns:
    #     if col not in df.columns:
    #         # 根据数据类型填充
    #         df[col] = pd.NA
    # 按照 schema 的顺序排列列
    df = df[all_columns].copy() 
    # 遍历所有列，自动根据 schema 调整 DF 的有序属性
    for col_name in df.columns:
        # 检查是否为分类类型 (使用最新的推荐语法)
        if isinstance(df[col_name].dtype, pd.CategoricalDtype):
            try:
                field = schema.field(col_name)
                # 如果 schema 中定义的也是字典类型（分类类型）
                if isinstance(field.type, pa.DictionaryType):
                    # 如果有序属性不一致
                    if df[col_name].dtype.ordered != field.type.ordered:
                        if field.type.ordered:
                            df[col_name] = df[col_name].cat.as_ordered()
                        else:
                            df[col_name] = df[col_name].cat.as_unordered()
                        print(f"已修复列 '{col_name}' 的有序属性为 {field.type.ordered}")
            except KeyError:
                continue
    # 转换为 pyarrow.Table 并应用 schema
    adjusted_table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    # adjusted_tables.append(adjusted_table)
    return adjusted_table

# 每100个batch合并一个临时文件
import gc
batch_size = 100
for i in range(0, len(pkl_files), batch_size):
    current_files = pkl_files[i:i+batch_size]
    results = Parallel(n_jobs=20)(delayed(process_single_table)(f) for f in current_files)
    # 立即合并这 100 个并写入磁盘
    temp_table = pa.concat_tables(results)
    pq.write_table(temp_table, f"temp_{i}.parquet")
    del results, temp_table # 强制释放内存
    gc.collect()

# 合并临时文件
import pyarrow.parquet as pq
import os
import glob
import re

# 1. 找到所有临时文件并按数字顺序排序（防止顺序错乱）
temp_files = glob.glob("temp_*.parquet")
temp_files.sort(key=lambda x: int(re.search(r'temp_(\d+)', x).group(1)))

if temp_files:
    print(f"开始合并 {len(temp_files)} 个临时文件...", flush=True)
    # 2. 初始化 ParquetWriter
    # 先读取第一个文件的 schema
    first_table = pq.read_table(temp_files[0])
    writer = pq.ParquetWriter('obs.parquet', first_table.schema)
    # 写入第一个表
    writer.write_table(first_table)
    del first_table # 及时释放内存
    # 3. 逐个读取剩下的文件并追加
    for f in temp_files[1:]:
        print(f"正在合并: {f}", flush=True)
        table = pq.read_table(f)
        writer.write_table(table)
        del table # 及时释放内存
    # 4. 关闭写入流
    writer.close()
    print("所有文件已成功合并至 obs_final.parquet", flush=True)
    # 5. 删除临时文件
    for f in temp_files:
        try:
            os.remove(f)
        except Exception as e:
            print(f"删除文件 {f} 失败: {e}")
    print("临时文件已清理完毕。", flush=True)
else:
    print("没有发现可合并的临时文件。")


import pyarrow.parquet as pq
import pandas as pd

obs0 = pq.read_table('obs.parquet')
obs0 = obs0.to_pandas()

