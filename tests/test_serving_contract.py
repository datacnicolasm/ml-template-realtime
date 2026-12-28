"""Pruebas de contrato JSON de serving y del Pipeline con categorías no vistas."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from ml_realtime.config_loader import build_model_uri, load_config
from ml_realtime.serving import (
    ServingContractError,
    build_sample_payload,
    resolve_model_version_by_alias,
    validate_inference_payload,
)
from ml_realtime.train import build_training_pipeline, select_training_matrices

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "config")


@pytest.fixture
def config_pt():
    return load_config(env="pt", config_dir=CONFIG_DIR)


@pytest.fixture
def config_prod():
    return load_config(env="prod", config_dir=CONFIG_DIR)


@pytest.fixture
def training_frame() -> pd.DataFrame:
    """Muestra etiquetada suficiente para ajustar el Pipeline en local."""
    return pd.DataFrame(
        {
            "edad": [28, 35, 41, 52, 33, 47, 39, 58, 26, 44],
            "antiguedad_meses": [6, 24, 12, 48, 8, 36, 18, 60, 4, 30],
            "saldo_acumulado_cop": [
                2_000_000.0,
                8_500_000.0,
                4_200_000.0,
                15_000_000.0,
                3_100_000.0,
                11_000_000.0,
                6_400_000.0,
                18_000_000.0,
                1_200_000.0,
                9_700_000.0,
            ],
            "frecuencia_aportes_12m": [4, 10, 8, 12, 5, 11, 7, 12, 2, 9],
            "canales_digitales_activos": [1, 2, 1, 3, 0, 2, 1, 2, 0, 1],
            "solicitudes_servicio_6m": [3, 1, 2, 0, 4, 1, 2, 0, 5, 1],
            "tipo_fondo": [
                "moderado",
                "conservador",
                "mayor_riesgo",
                "moderado",
                "mayor_riesgo",
                "conservador",
                "moderado",
                "conservador",
                "mayor_riesgo",
                "desconocido",
            ],
            "ind_retiro": [1, 0, 1, 0, 1, 0, 0, 0, 1, 0],
        }
    )


def test_uri_modelo_usa_alias_y_no_version(config_pt, config_prod):
    uri_pt = build_model_uri(config_pt)
    uri_prod = build_model_uri(config_prod)

    assert uri_pt == "models:/mlops_pt.retencion.modelo_retencion_rt@Challenger"
    assert uri_prod == "models:/mlops_prod.retencion.modelo_retencion_rt@Champion"
    assert "@Challenger" in uri_pt
    assert "@Champion" in uri_prod
    assert uri_pt.count("@") == 1


def test_sample_payload_cumple_contrato(config_pt):
    payload = build_sample_payload(config_pt)
    frame = validate_inference_payload(payload, config_pt)

    assert "dataframe_records" in payload
    assert len(frame) == 1
    for column in config_pt["numeric_features"] + config_pt["categorical_features"]:
        assert column in frame.columns
    assert frame.loc[0, "tipo_fondo"] == "moderado"


def test_validate_payload_rechaza_columnas_faltantes(config_pt):
    payload = build_sample_payload(config_pt)
    del payload["dataframe_records"][0]["tipo_fondo"]
    with pytest.raises(ServingContractError, match="tipo_fondo"):
        validate_inference_payload(payload, config_pt)


def test_validate_payload_rechaza_tipo_numerico_invalido(config_pt):
    payload = build_sample_payload(config_pt)
    payload["dataframe_records"][0]["edad"] = "treinta"
    with pytest.raises(ServingContractError, match="edad"):
        validate_inference_payload(payload, config_pt)


def test_validate_payload_rechaza_formato_invalido(config_pt):
    with pytest.raises(ServingContractError, match="dataframe_records"):
        validate_inference_payload({"instances": []}, config_pt)


def test_resolve_alias_mockeado(config_pt):
    fake_version = SimpleNamespace(version="7")
    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.return_value = fake_version

    with patch("ml_realtime.serving.configure_mlflow"), patch(
        "mlflow.MlflowClient", return_value=fake_client
    ):
        version = resolve_model_version_by_alias(
            config_pt["model_name"],
            config_pt["model_alias"],
        )

    assert version == "7"
    fake_client.get_model_version_by_alias.assert_called_once_with(
        config_pt["model_name"],
        config_pt["model_alias"],
    )


def test_pipeline_acepta_categoria_nueva_en_tipo_fondo(training_frame, config_pt):
    features, target = select_training_matrices(training_frame, config_pt)
    pipeline = build_training_pipeline(config_pt)
    pipeline.fit(features, target)

    unseen = features.head(1).copy()
    # Categoría no observada en el entrenamiento; handle_unknown=ignore debe absorberla.
    unseen.loc[unseen.index[0], "tipo_fondo"] = "fondo_emergente"
    predictions = pipeline.predict(unseen)

    assert len(predictions) == 1
    assert int(predictions[0]) in {0, 1}


def test_config_serving_por_entorno(config_pt, config_prod):
    assert config_pt["endpoint_name"] == "ml-retencion-rt-pt"
    assert config_pt["serving"]["scale_to_zero_enabled"] is True
    assert config_prod["model_alias"] == "Champion"
    assert config_prod["serving"]["scale_to_zero_enabled"] is False
    assert config_prod["serving"]["workload_size"] == "Small"
