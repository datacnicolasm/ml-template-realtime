"""Carga dinámica de configuración por entorno.

Ningún módulo del pipeline debe hardcodear tablas, modelos, alias, endpoints ni
hiperparámetros: todos esos valores se leen desde ``config/<env>.yml``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Sequence

import yaml

# Entornos soportados por la plantilla.
SUPPORTED_ENVIRONMENTS = ("pt", "qa", "prod")

# Claves mínimas que todo archivo de entorno debe declarar.
REQUIRED_CONFIG_KEYS = (
    "environment",
    "domain",
    "template_version",
    "serving_mode",
    "catalog",
    "schema",
    "input_table",
    "features_table",
    "model_name",
    "model_alias",
    "experiment_name",
    "endpoint_name",
    "id_column",
    "target_column",
    "high_risk_fund_value",
    "write_mode",
    "required_columns",
    "numeric_features",
    "categorical_features",
    "numeric_feature_columns",
    "categorical_columns",
    "derived_feature_columns",
    "null_handling",
    "hyperparameters",
    "training",
    "serving",
)

ENV_VAR_NAME = "ML_REALTIME_ENV"
CONFIG_DIR_VAR_NAME = "ML_REALTIME_CONFIG_DIR"


class ConfigError(ValueError):
    """Error de configuración del pipeline Real-Time."""


def resolve_environment(env: Optional[str] = None) -> str:
    """Resuelve el entorno a partir del argumento, widget o variable de entorno.

    Args:
        env: Entorno explícito. Si es ``None``, se usa ``ML_REALTIME_ENV``.

    Returns:
        Nombre de entorno normalizado (`pt`, `qa` o `prod`).

    Raises:
        ConfigError: Si el entorno está vacío o no está soportado.
    """
    candidate = (env or os.environ.get(ENV_VAR_NAME) or "").strip().lower()
    if not candidate:
        raise ConfigError(
            "No se indicó el entorno. Use el argumento env, el widget del notebook "
            f"o la variable {ENV_VAR_NAME}."
        )
    if candidate not in SUPPORTED_ENVIRONMENTS:
        raise ConfigError(
            f"Entorno '{candidate}' no soportado. Valores válidos: "
            f"{', '.join(SUPPORTED_ENVIRONMENTS)}."
        )
    return candidate


def _candidate_config_dirs(explicit_dir: Optional[str] = None) -> list[Path]:
    """Construye la lista de directorios donde puede vivir ``config/``.

    Args:
        explicit_dir: Directorio indicado por el llamador, si existe.

    Returns:
        Rutas candidatas en orden de prioridad, sin duplicados.

    Raises:
        None.
    """
    candidates: list[Path] = []

    if explicit_dir:
        candidates.append(Path(explicit_dir))

    env_dir = os.environ.get(CONFIG_DIR_VAR_NAME)
    if env_dir:
        candidates.append(Path(env_dir))

    # Ejecución local desde la raíz del repositorio.
    candidates.append(Path.cwd() / "config")

    # Paquete instalado en layout src/: .../src/ml_realtime/config_loader.py
    package_dir = Path(__file__).resolve().parent
    candidates.append(package_dir.parent.parent / "config")
    candidates.append(package_dir.parent / "config")

    # Notebooks Databricks: el cwd suele ser .../files/notebooks o .../files.
    cwd = Path.cwd()
    candidates.append(cwd.parent / "config")
    candidates.append(cwd.parent.parent / "config")

    # Rutas típicas de Asset Bundles en el workspace.
    for parent in [cwd, *cwd.parents]:
        candidates.append(parent / "config")
        candidates.append(parent / "files" / "config")

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def find_config_file(env: str, config_dir: Optional[str] = None) -> Path:
    """Localiza ``config/<env>.yml`` en local o en la ruta sincronizada del bundle.

    Args:
        env: Entorno ya normalizado.
        config_dir: Directorio opcional que contiene los YAML de entorno.

    Returns:
        Ruta absoluta o relativa al archivo de configuración.

    Raises:
        ConfigError: Si el archivo no existe en ninguna ruta candidata.
    """
    filename = f"{env}.yml"
    searched: list[str] = []
    for directory in _candidate_config_dirs(config_dir):
        candidate = directory / filename
        searched.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise ConfigError(
        f"No se encontró el archivo de configuración '{filename}'. "
        f"Rutas inspeccionadas: {searched}"
    )


def _validate_serving_block(config: Mapping[str, Any], env: str) -> None:
    """Valida el bloque ``serving`` del YAML de entorno.

    Args:
        config: Configuración cargada.
        env: Entorno declarado, usado en el mensaje de error.

    Returns:
        None.

    Raises:
        ConfigError: Si faltan claves de serving o los valores son inválidos.
    """
    serving = config["serving"]
    if not isinstance(serving, Mapping):
        raise ConfigError(f"serving debe ser un diccionario en config/{env}.yml.")

    required_serving = ("workload_size", "scale_to_zero_enabled")
    missing = [key for key in required_serving if key not in serving]
    if missing:
        raise ConfigError(
            f"Faltan claves de serving en config/{env}.yml: {', '.join(missing)}"
        )

    workload_size = str(serving["workload_size"]).strip()
    if workload_size not in {"Small", "Medium", "Large"}:
        raise ConfigError(
            f"workload_size inválido '{serving['workload_size']}'. "
            "Use 'Small', 'Medium' o 'Large'."
        )


def _validate_config(config: Mapping[str, Any], env: str) -> None:
    """Valida claves obligatorias y coherencia básica del YAML.

    Args:
        config: Configuración cargada.
        env: Entorno solicitado.

    Returns:
        None.

    Raises:
        ConfigError: Si faltan claves o hay valores inconsistentes.
    """
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ConfigError(
            f"Faltan claves obligatorias en config/{env}.yml: {', '.join(missing)}"
        )

    declared_env = str(config["environment"]).strip().lower()
    if declared_env != env:
        raise ConfigError(
            f"El archivo config/{env}.yml declara environment='{declared_env}', "
            f"que no coincide con el entorno solicitado '{env}'."
        )

    write_mode = str(config["write_mode"]).strip().lower()
    if write_mode not in {"overwrite", "append"}:
        raise ConfigError(
            f"write_mode inválido '{config['write_mode']}'. Use 'overwrite' o 'append'."
        )

    alias = str(config["model_alias"]).strip()
    if not alias:
        raise ConfigError("model_alias no puede estar vacío.")

    endpoint_name = str(config["endpoint_name"]).strip()
    if not endpoint_name:
        raise ConfigError("endpoint_name no puede estar vacío.")

    serving_mode = str(config["serving_mode"]).strip().lower()
    if serving_mode != "realtime":
        raise ConfigError(
            f"serving_mode inválido '{config['serving_mode']}'. Esta plantilla exige 'realtime'."
        )

    hyperparameters = config["hyperparameters"]
    if not isinstance(hyperparameters, Mapping) or not hyperparameters:
        raise ConfigError("hyperparameters debe ser un diccionario no vacío.")

    _validate_serving_block(config, env)


def load_config(
    env: Optional[str] = None,
    config_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Carga y valida la configuración del entorno indicado.

    Args:
        env: Entorno (`pt`, `qa` o `prod`). Si es ``None``, se usa ``ML_REALTIME_ENV``.
        config_dir: Directorio opcional que contiene los YAML de entorno.

    Returns:
        Diccionario de configuración validado.

    Raises:
        ConfigError: Si el entorno, el archivo o las claves obligatorias son inválidos.
    """
    resolved_env = resolve_environment(env)
    config_path = find_config_file(resolved_env, config_dir=config_dir)

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, MutableMapping):
        raise ConfigError(f"El archivo {config_path} no contiene un diccionario YAML.")

    config = dict(loaded)
    _validate_config(config, resolved_env)
    config["_config_path"] = str(config_path)
    return config


def get_governance_tags(config: Mapping[str, Any]) -> dict[str, str]:
    """Devuelve los tags de gobierno que deben registrarse en MLflow.

    Args:
        config: Configuración del entorno.

    Returns:
        Tags ``environment``, ``domain``, ``template_version`` y ``serving_mode``.

    Raises:
        KeyError: Si falta alguna clave de gobierno en la configuración.
    """
    return {
        "environment": str(config["environment"]),
        "domain": str(config["domain"]),
        "template_version": str(config["template_version"]),
        "serving_mode": str(config["serving_mode"]),
    }


def build_model_uri(config: Mapping[str, Any]) -> str:
    """Construye la URI de consumo del modelo exclusivamente por alias.

    Nunca se usa un número de versión fijo: ``models:/<nombre>@<alias>``.

    Args:
        config: Configuración del entorno, incluye ``model_name`` y ``model_alias``.

    Returns:
        URI de MLflow basada en alias.

    Raises:
        ConfigError: Si el nombre o el alias están vacíos.
    """
    model_name = str(config["model_name"]).strip()
    model_alias = str(config["model_alias"]).strip()
    if not model_name or not model_alias:
        raise ConfigError("model_name y model_alias son obligatorios para construir la URI.")
    return f"models:/{model_name}@{model_alias}"


def require_columns(config: Mapping[str, Any], key: str) -> Sequence[str]:
    """Obtiene una lista de columnas desde la configuración.

    Args:
        config: Configuración del entorno.
        key: Clave que debe contener una lista de nombres de columna.

    Returns:
        Lista de columnas.

    Raises:
        ConfigError: Si la clave no es una lista de columnas.
    """
    value = config.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigError(f"La clave '{key}' debe ser una lista de columnas.")
    return list(value)


def get_model_input_columns(config: Mapping[str, Any]) -> list[str]:
    """Devuelve las columnas crudas que el Pipeline y el endpoint esperan.

    Args:
        config: Configuración del entorno.

    Returns:
        Columnas numéricas seguidas de categóricas, en el orden de entrenamiento.

    Raises:
        ConfigError: Si las listas de features no son válidas.
    """
    numeric = list(require_columns(config, "numeric_features"))
    categorical = list(require_columns(config, "categorical_features"))
    return [*numeric, *categorical]


def get_spark_session():
    """Obtiene la sesión Spark activa (Databricks) o crea una si es necesario.

    Spark solo se usa en los bordes de lectura/escritura de tablas Delta.
    Las pruebas unitarias locales no invocan esta función.

    Args:
        None.

    Returns:
        Sesión Spark activa.

    Raises:
        RuntimeError: Si PySpark no está disponible en el entorno.
    """
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise RuntimeError(
            "PySpark no está disponible. Ejecute la lectura/escritura de tablas "
            "en un cluster de Azure Databricks."
        ) from exc

    spark = SparkSession.getActiveSession()
    if spark is None:
        spark = SparkSession.builder.getOrCreate()
    return spark
