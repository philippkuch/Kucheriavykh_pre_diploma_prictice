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
