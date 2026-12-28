#!/usr/bin/env python3
"""Verifica que la tabla fuente compartida exista y cumpla el esquema.

``base_afiliados`` se comparte con ml-template-batch. Este script no genera
datos sintéticos ni escribe tablas: solo inspecciona Unity Catalog.
Debe ejecutarse en Azure Databricks (o con Spark disponible).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ml_realtime.config_loader import get_spark_session, load_config, require_columns  # noqa: E402
from ml_realtime.data_prep import SchemaValidationError, validate_schema  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Define los argumentos de línea de comandos.

    Args:
        None.

    Returns:
        Argumentos parseados.

    Raises:
        SystemExit: Si argparse detecta un uso inválido.
    """
    parser = argparse.ArgumentParser(
        description="Verifica existencia y esquema de la tabla fuente de retención."
    )
    parser.add_argument("--env", required=True, choices=("pt", "qa", "prod"))
    parser.add_argument(
        "--require-target",
        action="store_true",
        default=True,
        help="Exige la columna objetivo. Activo por defecto.",
    )
    parser.add_argument(
        "--allow-missing-target",
        action="store_true",
        help="Permite verificar la fuente sin ind_retiro (escenario de inferencia).",
    )
    return parser.parse_args()


def main() -> None:
    """Carga config, lee la tabla fuente y valida el esquema."""
    args = parse_args()
    config = load_config(env=args.env, config_dir=str(ROOT / "config"))
    spark = get_spark_session()
    table_name = config["input_table"]

    if not spark.catalog.tableExists(table_name):
        raise SystemExit(
            f"La tabla {table_name} no existe. Debe poblarse desde ml-template-batch "
            "antes de ejecutar esta plantilla Real-Time."
        )

    pdf = spark.table(table_name).limit(50).toPandas()
    required = list(require_columns(config, "required_columns"))
    require_target = not args.allow_missing_target
    if not require_target:
        required = [column for column in required if column != config["target_column"]]

    try:
        validate_schema(pdf, required)
    except SchemaValidationError as exc:
        raise SystemExit(str(exc)) from exc

    row_count = spark.table(table_name).count()
    print(f"Tabla verificada: {table_name}")
    print(f"Filas: {row_count}")
    print(f"Columnas: {', '.join(pdf.columns)}")
    print(f"require_target={require_target}")


if __name__ == "__main__":
    main()
