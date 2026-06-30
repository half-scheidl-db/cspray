# Databricks notebook source
# MAGIC %pip install git+https://github.com/databricks-solutions/cspray.git@main 
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,Cell 2
import yaml
import os
os.environ['NUMBA_CACHE_DIR'] = '/tmp'  # or disable entirely


with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
CATALOG = config.get("catalog", "")
SCHEMA = config.get("schema", "")


# COMMAND ----------

# DBTITLE 1,Reload cspray
# force module reload for cspray
import importlib
importlib.reload(cspray)

# COMMAND ----------

# DBTITLE 1,Run cspray workflow


import os

# Pre-warm Spark workers: set NUMBA_CACHE_DIR *inside* each worker via a UDF before
# cspray/scanpy is first imported there. spark.conf.set("spark.executorEnv.*") and
# os.environ on the driver are both driver-only in Serverless Spark Connect.
# This UDF runs IN the worker, sets the env var, then imports cspray so that
# scanpy's @njit(cache=True) fires with a writable NUMBA_CACHE_DIR already set.
# Must be defined before `import cspray` so cloudpickle doesn't capture the
# driver-side cspray module object in the closure (which would retrigger the error).
from pyspark.sql.functions import udf as _spark_udf
from pyspark.sql.types import IntegerType as _IntegerType

@_spark_udf(returnType=_IntegerType())
def _prewarm_numba(x):
    import os
    os.makedirs("/tmp/numba_cache", exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
    import cspray  # noqa: F401 — triggers scanpy @njit(cache=True) with NUMBA_CACHE_DIR set
    return x

# Run across 2× logical cores to warm up all potential worker slots
spark.range(2 * os.cpu_count()).repartition(2 * os.cpu_count()).select(_prewarm_numba("id")).collect()

import cspray

# CLEAR CACHE is not supported on Serverless Spark Connect.
# cspray uses spark.catalog.clearCache() (a CatalogCommand), not spark.sql("CLEAR CACHE"),
# so we must patch the catalog method directly.
spark.catalog.clearCache = lambda: None

sdata.to_tables_and_reset(spark, table_base=f'{CATALOG}.{SCHEMA}', join_char=f'.{BASE_prefix}_bronze_')

cs.pp.calculate_qc_metrics(sdata)
cs.pp.filter_cells(sdata)
cs.pp.filter_genes(sdata)
cs.pp.apply_samplewise_mt_statistic(sdata)
cs.pp.filter_cells_on_mt(sdata)
cs.pp.normalize(sdata)
cs.pp.log1p_counts(sdata)
sdata.to_tables_and_reset(spark, table_base=f'{CATALOG}.{SCHEMA}', join_char=f'.{BASE_prefix}_silver_pp_')

cs.pp.calculate_hvg(sdata, n_hvg=1000)
sdata.to_tables_and_reset(spark,table_base=f'{CATALOG}.{SCHEMA}', join_char=f'.{BASE_prefix}_silver_hvg_') 

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as _SklearnPCA
from pyspark.sql import functions as F, types as T
from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.ml.functions import vector_to_array
import cspray._pca as _cspray_pca

def _pca_connect_safe(sdata, n_hvg=1000, n_components=50, hard_repartion_n=None):
    sdf_per_cell = sdata.X.groupby(['fp_int', 'cell_idx']).agg(
        F.map_from_entries(
            F.collect_list(F.struct('gene_idx', 'log1p_norm_counts'))
        ).alias('gene_expression_map')
    )
    sdf_per_cell = sdf_per_cell.join(F.broadcast(sdata.file_mapping), on='fp_int', how='left')
    sparse_vectors_all = sdf_per_cell.withColumn(
        'sparse_vector',
        F.udf(lambda gene_expression_map: SparseVector(n_hvg + 1, gene_expression_map), VectorUDT())('gene_expression_map')
    )

    result_pdfs = []
    files = sdata.sam.select('file_path').toPandas().file_path.unique().tolist()
    for file_path in files:
        print('doing : ', file_path)
        features_pdf = (
            sparse_vectors_all
            .filter(F.col('file_path') == file_path)
            .select('fp_int', 'cell_idx', vector_to_array('sparse_vector').alias('features'))
            .orderBy('fp_int', 'cell_idx')
            .toPandas()
        )
        pca_features = _SklearnPCA(n_components=n_components).fit_transform(
            np.vstack(features_pdf['features'].to_numpy())
        )
        result_pdfs.append(pd.DataFrame({
            'fp_int': features_pdf['fp_int'].astype('int32'),
            'cell_idx': features_pdf['cell_idx'].astype('int64'),
            'pca_features_array': pca_features.tolist(),
        }))

    final_pdf = pd.concat(result_pdfs, ignore_index=True)
    return spark.createDataFrame(
        final_pdf,
        schema=T.StructType([
            T.StructField('fp_int', T.IntegerType(), True),
            T.StructField('cell_idx', T.LongType(), True),
            T.StructField('pca_features_array', T.ArrayType(T.DoubleType()), True),
        ]),
    )

_original_cspray_pca = _cspray_pca.pca
_cspray_pca.pca = _pca_connect_safe
try:
    cs.pp.pca(sdata)
finally:
    _cspray_pca.pca = _original_cspray_pca
sdata.to_tables_and_reset(spark,table_base=f'{CATALOG}.{SCHEMA}', join_char=f'.{BASE_prefix}_silver_pca_', subset=['obs'])

scores_pdf = cs.tl.kmeans(sdata, ks=[2,3,4,5])
sdf_rank = cs.tl.rank_marker_genes(sdata, fc_cutoff=0.15)
sdata.to_tables_and_reset(spark,table_base=f'{CATALOG}.{SCHEMA}', join_char=f'.{BASE_prefix}_silver_end_')


cs.tl.as_gold_mart_data(sdata)
sdata.to_tables_and_reset(spark,table_base=f'{CATALOG}.{SCHEMA}', join_char='.gold_') 

t1 = time.time()
print(f"Total time: {(t1-t0)} seconds")
print(f"Total time: {(t1-t0)/60.} minutes")
print(f"Total time: {(t1-t0)/60./60.} hours")

# COMMAND ----------

# DBTITLE 1,Cell 3
from cspray.data import SprayData
import cspray as cs
import pandas as pd
import os
import psutil

# (optionally) prevent mlflow logging of PCA and kmeans
import mlflow
mlflow.autolog(disable=True)

# Serverless is always single-node — no separate workers/executors
# WORKER_RAM and TOTAL_CORES are derived dynamically so this cell works on both CPU and GPU serverless
WORKER_RAM : int = int(psutil.virtual_memory().total / (1024**3))  # usable GB RAM on this node
TOTAL_CORES = os.cpu_count()   # logical cores
NUM_WORKERS = 1                # single-node serverless
CORES_PER_WORKER = TOTAL_CORES // NUM_WORKERS
print(f"Node specs — RAM: {WORKER_RAM} GB | Cores: {TOTAL_CORES} logical ({psutil.cpu_count(logical=False)} physical) | Workers: {NUM_WORKERS}")
MAX_PARTITIONS = 200

BASE_prefix = "cspray"

# COMMAND ----------

# DBTITLE 1,Cell 4
datasets = list(spark.table(f"{CATALOG}.{SCHEMA}.cellxgene_datasets_processed").toPandas()['dataset_id'].values)
root_path = f"/Volumes/{CATALOG}/{SCHEMA}/raw_h5ad/"

path = [
    root_path + d + '.h5ad' for d in datasets
]

ensembl_reference_df = spark.createDataFrame(cs.utils.get_gene_table())

# COMMAND ----------

# DBTITLE 1,Cell 5
import time

t0 = time.time()

sdata = SprayData.from_h5ads(
    spark,
    path=path, 
    force_partitioning = 2 * os.cpu_count(),  # 32 on 1xA10
    chunk_size=int(6_000_000*(WORKER_RAM/16)),
    from_raw=True,
    fallback_default=False,
    broadcast_genes=True,
    ensembl_reference_df=ensembl_reference_df,
)
