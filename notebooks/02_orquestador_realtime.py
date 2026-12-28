# Databricks notebook source
# MAGIC %md
# MAGIC # Orquestador Real-Time de retención
# MAGIC
# MAGIC Wrapper delgado del pipeline oficial. Toda la lógica vive en `src/ml_realtime/`.
# MAGIC
# MAGIC Ejecuta preparación de features y entrenamiento. El registro en Unity Catalog
# MAGIC asigna el alias del entorno. El endpoint de serving se declara en el bundle.

# COMMAND ----------

dbutils.widgets.text("env", "pt", "Entorno (pt/qa/prod)")

# COMMAND ----------

import sys
from pathlib import Path

notebook_path = Path.cwd()
for candidate in (notebook_path, notebook_path.parent, notebook_path.parent.parent):
    src_dir = candidate / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
        break

from ml_realtime.config_loader import load_config
from ml_realtime.data_prep import run_data_prep
from ml_realtime.serving import resolve_model_version_by_alias
from ml_realtime.train import run_training

# COMMAND ----------

env = dbutils.widgets.get("env")
config = load_config(env=env)

print(
    f"Entorno={config['environment']} | alias={config['model_alias']} | "
    f"endpoint={config['endpoint_name']}"
)

# COMMAND ----------

# La preparación oficial nunca genera datos sintéticos: lee input_table
# compartida con ml-template-batch.
features_df = run_data_prep(
    config,
    spark=spark,
    for_training=True,
    require_target=True,
)
print(f"Features escritas en {config['features_table']}: {len(features_df)} filas")

# COMMAND ----------

resultado = run_training(config, spark=spark, features_df=features_df)
print("Entrenamiento finalizado")
print(f"URI de consumo: {resultado['model_uri']}")
print(f"Métricas: {resultado['metrics']}")

# La versión numérica se resuelve desde el alias para el posterior deploy del endpoint.
version_resuelta = resolve_model_version_by_alias(
    config["model_name"],
    config["model_alias"],
)
print(
    f"Alias {config['model_alias']} resuelto a entity_version={version_resuelta}. "
    "Usar esa versión en databricks bundle deploy --var model_version=<n>."
)
dbutils.notebook.exit(str(resultado["model_uri"]))
