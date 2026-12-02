# ==============================================================================
# Автор: Кучерявых Филипп Михайлович
# Направление: 09.03.03 Прикладная информатика (Искусственный интеллект и анализ данных)
# Тема работы: Разработка программного модуля «Информационно-аналитическая система
#              прогнозирования оттока клиентов» (ИАС ПОК)
# Репозиторий: https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice
# ==============================================================================
"""
Командный интерфейс (CLI) пакетного скоринга ИАС ПОК (без графического интерфейса).

Загружает сохраненный чекпоинт полносвязной нейронной сети PyTorch
(по умолчанию целевую модель model_mlp_optimized.pt либо базовую model_mlp_baseline.pt)
и сериализованные трансформеры предобработки/сегментации (artifacts/preprocessors.joblib),
извлекает обезличенные клиентские данные из Parquet через DuckDB (с лимитом памяти),
выполняет скоринг, интерпретацию факторов риска методом SHAP строго для группы риска
и атомарно сохраняет валидированный JSON-файл для импорта в корпоративную CRM.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

# Предотвращение системного предупреждения loky/wmic в Windows 11 при вызове KMeans
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
import torch
import torch.nn as nn

# Настройка структурированного журналирования этапов пайплайна
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ias_pok")

# Базовый публичный URL для автоматической загрузки Parquet-витрин при пустом локальном кэше
DEFAULT_DATASET_BASE_URL = os.environ.get(
    "IAS_POK_DATASET_BASE_URL",
    "https://raw.githubusercontent.com/philippkuch/Kucheriavykh_pre_diploma_prictice/main/data",
)

# Эталонный контракт входных таблиц Parquet (для режима инференса метка is_churn не обязательна)
REQUIRED_PARQUET_SCHEMAS: dict[str, list[str]] = {
    "clients_profile.parquet": [
        "client_id",
        "region_zone",
        "onboarding_channel",
        "tenure_days",
    ],
    "telemetry_summary.parquet": [
        "client_id",
        "active_days",
        "usage_units_total",
        "usage_volatility",
        "usage_trend_diff",
    ],
    "billing_summary.parquet": [
        "client_id",
        "billing_tx_count",
        "total_paid_amount",
        "avg_billing_cycle_days",
        "autopay_enabled",
        "cancel_request_flag",
        "last_discount_amount",
        "days_since_last_payment",
        "cost_per_active_day",
    ],
}

FORBIDDEN_PII_COLUMNS = {
    "fio",
    "full_name",
    "first_name",
    "last_name",
    "phone",
    "email",
    "passport",
    "gender",
    "age",
    "birth_date",
    "address",
}


class DataContractError(RuntimeError):
    """Исключение нарушения контракта входных/выходных данных или отсутствия артефактов."""


class ChurnMLP(nn.Module):
    """Полносвязная нейронная сеть (MLP) для бинарной классификации оттока клиентов."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout_rates: tuple[float, ...] = (0.3, 0.2),
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim, drop_p in zip(hidden_dims, dropout_rates):
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if drop_p > 0.0:
                layers.append(nn.Dropout(drop_p))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_model_checkpoint(
    model_path: Path,
    fallback_bundle: dict[str, Any],
    device: torch.device,
) -> tuple[ChurnMLP, float, str]:
    """Загружает самодостаточный чекпоинт модели (архитектуру, порог и веса state_dict)."""
    raw_ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt and "architecture" in raw_ckpt:
        arch = raw_ckpt["architecture"]
        model_code = str(raw_ckpt.get("model_code", model_path.stem))
        default_thr = float(raw_ckpt.get("threshold", fallback_bundle["optimal_threshold"]))
        state_dict = raw_ckpt["state_dict"]
    else:
        arch = fallback_bundle["mlp_config"]
        model_code = model_path.stem
        default_thr = float(fallback_bundle["optimal_threshold"])
        state_dict = raw_ckpt

    model = ChurnMLP(
        input_dim=int(arch["input_dim"]),
        hidden_dims=tuple(arch["hidden_dims"]),
        dropout_rates=tuple(arch["dropout_rates"]),
        use_batchnorm=bool(arch.get("use_batchnorm", True)),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, default_thr, model_code


def ensure_dataset_available(
    data_dir: Path,
    base_url: str = DEFAULT_DATASET_BASE_URL,
) -> dict[str, Path]:
    """Проверяет локальный кэш Parquet-витрин; при отсутствии скачивает их по прямой веб-ссылке."""
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        fname
        for fname in REQUIRED_PARQUET_SCHEMAS
        if not (data_dir / fname).is_file()
    ]

    if missing and base_url:
        for fname in list(missing):
            url = f"{base_url.rstrip('/')}/{fname}"
            dest = data_dir / fname
            fd, tmp_name = tempfile.mkstemp(prefix=".dl_", suffix=".parquet", dir=str(data_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                logger.info("Загрузка витрины по прямой ссылке: %s", url)
                req = urllib.request.Request(url, headers={"User-Agent": "IAS-POK/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp, tmp_path.open("wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                os.replace(tmp_path, dest)
                missing.remove(fname)
            except Exception as exc:  # noqa: BLE001
                tmp_path.unlink(missing_ok=True)
                logger.warning("Прямая загрузка %s недоступна (%s).", fname, exc)

    return {fname: data_dir / fname for fname in REQUIRED_PARQUET_SCHEMAS}


def validate_parquet_sources(data_dir: Path) -> dict[str, Path]:
    """Валидация наличия файлов и соответствия схемы входных данных (ГС-02, ГС-03, 152-ФЗ)."""
    paths: dict[str, Path] = {}
    for fname, req_cols in REQUIRED_PARQUET_SCHEMAS.items():
        fpath = data_dir / fname
        if not fpath.is_file():
            raise DataContractError(f"ГС-02: отсутствует входной файл {fpath}")
        try:
            pf = pq.ParquetFile(fpath)
        except Exception as exc:  # noqa: BLE001
            raise DataContractError(
                f"ГС-02: поврежден формат Parquet в файле {fpath}: {exc}"
            ) from exc

        if pf.metadata.num_rows == 0:
            raise DataContractError(f"ГС-03: входной файл {fpath} содержит 0 записей")

        actual_cols = set(pf.schema.names)
        pii_found = actual_cols.intersection(FORBIDDEN_PII_COLUMNS)
        if pii_found:
            raise DataContractError(
                f"Нарушение 152-ФЗ: обнаружены запрещенные поля ПДн {sorted(pii_found)}"
            )

        missing_cols = [c for c in req_cols if c not in actual_cols]
        if missing_cols:
            raise DataContractError(
                f"ГС-03: в файле {fname} отсутствуют обязательные столбцы: {missing_cols}"
            )
        paths[fname] = fpath
    return paths
