#!/usr/bin/env python3
"""Invoca el endpoint de Model Serving con un payload de contrato.

Las credenciales se leen de DATABRICKS_HOST / DATABRICKS_TOKEN o del perfil
de la CLI. Este script no contiene tokens ni hosts quemados.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ml_realtime.config_loader import load_config  # noqa: E402
from ml_realtime.serving import build_sample_payload, validate_inference_payload  # noqa: E402


def _read_cli_profile(profile: str) -> tuple[Optional[str], Optional[str]]:
    """Lee host y token desde ~/.databrickscfg para el perfil indicado.

    Args:
        profile: Nombre del perfil (PT, QA o PROD).

    Returns:
        Tupla ``(host, token)``. Cualquiera puede ser ``None`` si no está definido.

    Raises:
        None.
    """
    config_path = Path.home() / ".databrickscfg"
    if not config_path.is_file():
        return None, None

    current: Optional[str] = None
    host: Optional[str] = None
    token: Optional[str] = None
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            continue
        if current != profile or "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key == "host":
            host = value
        elif key == "token":
            token = value
    return host, token


def resolve_auth(profile: Optional[str]) -> tuple[str, str]:
    """Resuelve host y token sin hardcodear credenciales.

    Prioridad: variables de entorno, luego perfil de la CLI.

    Args:
        profile: Perfil opcional de Databricks CLI.

    Returns:
        Tupla ``(host, token)``.

    Raises:
        SystemExit: Si no hay host o token disponibles.
    """
    host = os.environ.get("DATABRICKS_HOST", "").strip()
    token = os.environ.get("DATABRICKS_TOKEN", "").strip()

    if (not host or not token) and profile:
        profile_host, profile_token = _read_cli_profile(profile)
        host = host or (profile_host or "").strip()
        token = token or (profile_token or "").strip()

    if not host or not token:
        raise SystemExit(
            "Faltan credenciales. Defina DATABRICKS_HOST y DATABRICKS_TOKEN "
            "o indique --profile con un perfil autenticado de la CLI."
        )
    return host.rstrip("/"), token


def invoke_endpoint(
    host: str,
    token: str,
    endpoint_name: str,
    payload: dict[str, Any],
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Envía POST /serving-endpoints/<endpoint_name>/invocations.

    Args:
        host: URL del workspace.
        token: Token de autenticación.
        endpoint_name: Nombre efectivo del endpoint.
        payload: Cuerpo JSON validado.
        timeout_seconds: Tiempo máximo de espera, incluye cold start.

    Returns:
        Respuesta JSON del endpoint.

    Raises:
        SystemExit: Si la invocación HTTP falla.
    """
    url = f"{host}/serving-endpoints/{endpoint_name}/invocations"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"El endpoint respondió HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"No fue posible invocar el endpoint: {exc}") from exc

    return json.loads(body) if body else {}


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
        description="Smoke test del endpoint Real-Time de retención."
    )
    parser.add_argument("--env", required=True, choices=("pt", "qa", "prod"))
    parser.add_argument(
        "--endpoint-name",
        default=None,
        help=(
            "Nombre efectivo del endpoint. Útil en pt porque development mode "
            "prefija el nombre declarado en config/<env>.yml."
        ),
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Perfil de Databricks CLI (PT, QA o PROD) si no hay variables de entorno.",
    )
    parser.add_argument(
        "--payload-file",
        default=None,
        help="Ruta opcional a un JSON con dataframe_records. Por defecto se usa el payload de ejemplo.",
    )
    return parser.parse_args()


def main() -> None:
    """Carga configuración, valida el payload e invoca el endpoint."""
    args = parse_args()
    config = load_config(env=args.env, config_dir=str(ROOT / "config"))
    endpoint_name = (args.endpoint_name or config["endpoint_name"]).strip()

    if args.payload_file:
        payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
    else:
        payload = build_sample_payload(config)

    validate_inference_payload(payload, config)
    host, token = resolve_auth(args.profile)
    result = invoke_endpoint(host, token, endpoint_name, payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
