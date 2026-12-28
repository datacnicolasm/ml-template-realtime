# Databricks notebook source
# MAGIC %md
# MAGIC # Exploración del entorno PT
# MAGIC
# MAGIC Notebook delgado de orquestación. No contiene lógica de negocio:
# MAGIC carga la configuración del entorno y muestra esquema y conteos de las
# MAGIC tablas de retención compartidas con `ml-template-batch`.

# COMMAND ----------

dbutils.widgets.text("env", "pt", "Entorno (pt/qa/prod)")

# COMMAND ----------

import sys
from pathlib import Path

# Permite importar ml_realtime cuando el notebook corre desde el bundle sincronizado.
notebook_path = Path.cwd()
for candidate in (notebook_path, notebook_path.parent, notebook_path.parent.parent):
    src_dir = candidate / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
        break

from ml_realtime.config_loader import load_config

# COMMAND ----------

env = dbutils.widgets.get("env")
config = load_config(env=env)

print(f"Entorno: {config['environment']}")
print(f"Dominio: {config['domain']}")
print(f"Modo de serving: {config['serving_mode']}")
print(f"Tabla fuente: {config['input_table']}")
print(f"Tabla de features: {config['features_table']}")
print(f"Modelo: {config['model_name']}@{config['model_alias']}")
print(f"Endpoint: {config['endpoint_name']}")

# COMMAND ----------

def explorar_tabla(table_name: str) -> None:
    """Muestra existencia, conteo y esquema de una tabla de Unity Catalog."""
    if not spark.catalog.tableExists(table_name):
        print(f"La tabla {table_name} aún no existe en este entorno.")
        return

    sdf = spark.table(table_name)
    print(f"=== {table_name} | filas: {sdf.count()} ===")
    sdf.printSchema()
    display(sdf.limit(20))


explorar_tabla(config["input_table"])
explorar_tabla(config["features_table"])
