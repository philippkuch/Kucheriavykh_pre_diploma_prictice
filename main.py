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

# Предотвращение системного предупреждения loky/wmic в Windows 11 (в loky проверка строго < os.cpu_count())
os.environ["LOKY_MAX_CPU_COUNT"] = str(max((os.cpu_count() or 4) // 2, 1))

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


def extract_feature_mart(
    paths: dict[str, Path],
    memory_limit: str = "6GB",
    min_tenure_days: int = 7,
) -> pd.DataFrame:
    """Извлечение и SQL-конструирование признаков через DuckDB с фильтром холодного старта."""
    tmp_dir = paths["clients_profile.parquet"].parent / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
        con.execute("SET preserve_insertion_order=false")

        p_path = paths["clients_profile.parquet"].as_posix()
        t_path = paths["telemetry_summary.parquet"].as_posix()
        b_path = paths["billing_summary.parquet"].as_posix()

        cold_start_cnt = con.execute(
            f"""
            SELECT COUNT(*)
            FROM '{p_path}'
            WHERE tenure_days IS NOT NULL AND tenure_days < {min_tenure_days}
            """
        ).fetchone()[0]
        if cold_start_cnt > 0:
            logger.info(
                "ГС-05 (Холодный старт): исключено новых клиентов со сроком жизни < %d сут.: %d",
                min_tenure_days,
                cold_start_cnt,
            )

        query = f"""
        SELECT
            CAST(p.client_id AS VARCHAR) AS client_id,
            p.region_zone,
            p.onboarding_channel,
            p.tenure_days,
            COALESCE(t.active_days, 0.0) AS active_days,
            COALESCE(t.usage_units_total, 0.0) AS usage_units_total,
            CASE
                WHEN COALESCE(t.active_days, 0.0) > 0 AND COALESCE(t.usage_units_total, 0.0) > 0
                THEN t.usage_units_total / NULLIF(t.active_days, 0.0)
                ELSE 0.0
            END AS usage_daily_avg,
            COALESCE(t.usage_volatility, 0.0) AS usage_volatility,
            CASE
                WHEN COALESCE(t.active_days, 0.0) > 0
                THEN CAST(t.active_days AS DOUBLE)
                     / NULLIF(GREATEST(COALESCE(p.tenure_days, 30.0), 1.0), 0.0)
                ELSE 0.0
            END AS activity_ratio,
            COALESCE(t.usage_trend_diff, 0.0) AS usage_trend_diff,
            COALESCE(b.billing_tx_count, 0.0) AS billing_tx_count,
            COALESCE(b.total_paid_amount, 0.0) AS total_paid_amount,
            CASE
                WHEN COALESCE(b.billing_tx_count, 0.0) > 0 AND COALESCE(b.total_paid_amount, 0.0) > 0
                THEN b.total_paid_amount / NULLIF(b.billing_tx_count, 0.0)
                ELSE 0.0
            END AS avg_payment_amount,
            COALESCE(b.avg_billing_cycle_days, 30.0) AS avg_billing_cycle_days,
            COALESCE(b.autopay_enabled, 0) AS autopay_enabled,
            COALESCE(b.cancel_request_flag, 0) AS cancel_request_flag,
            COALESCE(b.last_discount_amount, 0.0) AS last_discount_amount,
            COALESCE(b.days_since_last_payment, 0.0) AS days_since_last_payment,
            COALESCE(b.cost_per_active_day, 0.0) AS cost_per_active_day
        FROM '{p_path}' p
        LEFT JOIN '{t_path}' t ON p.client_id = t.client_id
        LEFT JOIN '{b_path}' b ON p.client_id = b.client_id
        WHERE p.tenure_days IS NULL OR p.tenure_days >= {min_tenure_days}
        """
        df_mart = con.execute(query).df()
    finally:
        con.close()

    logger.info("ПС-1 (ETL DuckDB): извлечено %d записей для скоринга.", len(df_mart))
    return df_mart


def transform_with_artifacts(df: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    """Применение сохраненных статистик предобработки (ГС-01: NaN, <0, IQR, Scaler, OHE)."""
    work = df.copy()
    non_neg_cols: list[str] = bundle["non_negative_cols"]
    kept_num_cols: list[str] = bundle["kept_num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    medians: dict[str, float] = bundle["medians"]
    iqr_bounds: dict[str, tuple[float, float]] = bundle["iqr_bounds"]

    neg_fixed = 0
    for col in non_neg_cols:
        if col in work.columns:
            s = pd.to_numeric(work[col], errors="coerce")
            neg_mask = s < 0
            neg_fixed += int(neg_mask.sum())
            work[col] = s.mask(neg_mask, 0.0)

    nan_fixed = 0
    for col, med_val in medians.items():
        if col in work.columns:
            s = pd.to_numeric(work[col], errors="coerce")
            nan_fixed += int(s.isna().sum())
            work[col] = s.fillna(med_val)

    for col, (low_b, high_b) in iqr_bounds.items():
        if col in work.columns:
            work[col] = np.clip(work[col].to_numpy(dtype=np.float64), low_b, high_b)

    for col in cat_cols:
        work[col] = work[col].fillna("UNKNOWN").astype(str)

    x_num = bundle["scaler"].transform(work[kept_num_cols])
    x_cat = bundle["ohe"].transform(work[cat_cols])
    x_mat = np.hstack([x_num, x_cat]).astype(np.float32)

    if np.isnan(x_mat).any() or np.isinf(x_mat).any():
        raise DataContractError("ПС-2: обнаружены NaN или Inf после предобработки.")

    logger.info(
        "ПС-2 (Предобработка): исправлено отрицательных=%d, импутировано пропусков=%d.",
        neg_fixed,
        nan_fixed,
    )
    return x_mat


def compute_top_risk_factors(
    model: nn.Module,
    x_risk: np.ndarray,
    background: np.ndarray,
    feature_groups: dict[str, list[int]],
    device: torch.device,
) -> list[list[str]]:
    """Расчет SHAP строго для клиентов группы риска и выбор топ-3 факторов оттока (ФТ-08)."""
    bg_tensor = torch.tensor(background, dtype=torch.float32, device=device)
    risk_tensor = torch.tensor(x_risk, dtype=torch.float32, device=device)

    try:
        explainer = shap.DeepExplainer(model, bg_tensor)
        raw_shap = explainer.shap_values(risk_tensor, check_additivity=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Переключение на SHAP GradientExplainer (%s)", exc)
        explainer = shap.GradientExplainer(model, bg_tensor)
        raw_shap = explainer.shap_values(risk_tensor)

    if isinstance(raw_shap, list):
        shap_arr = np.asarray(raw_shap[0], dtype=np.float64)
    else:
        shap_arr = np.asarray(raw_shap, dtype=np.float64)
    if shap_arr.ndim == 3 and shap_arr.shape[-1] == 1:
        shap_arr = shap_arr[..., 0]

    group_names = list(feature_groups.keys())
    agg_shap = np.zeros((x_risk.shape[0], len(group_names)), dtype=np.float64)
    for j, g_name in enumerate(group_names):
        idxs = feature_groups[g_name]
        agg_shap[:, j] = shap_arr[:, idxs].sum(axis=1)

    top_factors_all: list[list[str]] = []
    for row_vals in agg_shap:
        # Сортировка строго по убыванию алгебраического (положительного) вклада в класс 1
        top_idx = np.argsort(-row_vals)[:3]
        top_factors_all.append([group_names[i] for i in top_idx])
    return top_factors_all


def validate_and_write_json(records: list[dict[str, Any]], output_path: Path) -> None:
    """Строгая проверка схемы выходного JSON и атомарная запись через временный файл (ФТ-09)."""
    expected_keys = {"client_id", "churn_probability", "risk_segment", "top_risk_factors"}
    for idx, rec in enumerate(records):
        if set(rec.keys()) != expected_keys:
            raise DataContractError(f"ФТ-09: неверный набор ключей в записи #{idx}")
        if not isinstance(rec["client_id"], str) or len(rec["client_id"].strip()) == 0:
            raise DataContractError(f"ФТ-09: невалидный client_id в записи #{idx}")
        prob = rec["churn_probability"]
        if (
            not isinstance(prob, (int, float))
            or isinstance(prob, bool)
            or math.isnan(prob)
            or math.isinf(prob)
            or not (0.0 <= float(prob) <= 1.0)
        ):
            raise DataContractError(f"ФТ-09: невалидный churn_probability в записи #{idx}")
        seg = rec["risk_segment"]
        if not isinstance(seg, str) or not seg.startswith("segment_"):
            raise DataContractError(f"ФТ-09: невалидный risk_segment в записи #{idx}")
        factors = rec["top_risk_factors"]
        if (
            not isinstance(factors, list)
            or len(factors) != 3
            or not all(isinstance(f, str) and len(f) > 0 for f in factors)
        ):
            raise DataContractError(f"ФТ-09: невалидный top_risk_factors в записи #{idx}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_churn_", suffix=".json", dir=str(output_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f_out:
            json.dump(records, f_out, ensure_ascii=False, indent=2)
        # Повторное чтение для гарантии 100% синтаксической валидности перед заменой
        with tmp_path.open("r", encoding="utf-8") as f_chk:
            json.load(f_chk)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def run_scoring_pipeline(
    data_dir: Path,
    model_path: Path,
    artifacts_path: Path,
    output_json_path: Path,
    threshold_override: float | None = None,
    memory_limit: str = "6GB",
) -> list[dict[str, Any]]:
    """Сквозной конвейер пакетного инференса ИАС ПОК (ПС-1 -> ПС-5)."""
    # 1. Проверка целостности артефактов модели (ГС-07) до любых операций с выходным JSON
    if not model_path.is_file():
        raise DataContractError(f"ГС-07: отсутствует файл весов модели {model_path}")
    if not artifacts_path.is_file():
        raise DataContractError(f"ГС-07: отсутствует файл трансформеров {artifacts_path}")

    try:
        bundle: dict[str, Any] = joblib.load(artifacts_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, model_default_thr, model_code = load_model_checkpoint(
            model_path=model_path, fallback_bundle=bundle, device=device
        )
    except Exception as exc:  # noqa: BLE001
        raise DataContractError(f"ГС-07: повреждение артефактов модели: {exc}") from exc

    # 2. Валидация схемы и извлечение признаков в DuckDB (ПС-1)
    parquet_paths = validate_parquet_sources(data_dir)
    df_mart = extract_feature_mart(parquet_paths, memory_limit=memory_limit)
    if df_mart.empty:
        logger.info("ГС-04: после фильтрации холодного старта выборка пуста -> экспорт []")
        validate_and_write_json([], output_json_path)
        return []

    # 3. Предобработка и поведенческая сегментация PCA + K-Means (ПС-2, ПС-3)
    client_ids = df_mart["client_id"].astype(str).to_numpy()
    x_mat = transform_with_artifacts(df_mart, bundle)
    x_pca = bundle["pca"].transform(x_mat)
    clusters = bundle["kmeans"].predict(x_pca)
    segments = np.array([f"segment_{int(c)}" for c in clusters], dtype=object)

    # 4. Пакетный скоринг нейронной сетью PyTorch и фильтрация по порогу (ПС-4)
    with torch.no_grad():
        probs = (
            model(torch.tensor(x_mat, dtype=torch.float32, device=device))
            .cpu()
            .numpy()
            .reshape(-1)
        )

    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else model_default_thr
    )
    risk_mask = probs >= threshold
    risk_indices = np.where(risk_mask)[0]

    # Сортировка клиентов группы риска по убыванию вероятности оттока
    risk_indices = risk_indices[np.argsort(-probs[risk_indices])]
    logger.info(
        "ПС-4 (Скоринг [%s]): порог=%.4f, выявлено клиентов группы риска: %d из %d.",
        model_code,
        threshold,
        len(risk_indices),
        len(probs),
    )

    # 5. Обработка пустой выборки риска (ГС-04) или расчет SHAP (ПС-5)
    if len(risk_indices) == 0:
        logger.info("ГС-04: ни один клиент не превысил порог -> пропуск SHAP и запись [].")
        validate_and_write_json([], output_json_path)
        return []

    top_factors = compute_top_risk_factors(
        model=model,
        x_risk=x_mat[risk_indices],
        background=bundle["background_data"],
        feature_groups=bundle["feature_groups"],
        device=device,
    )

    records: list[dict[str, Any]] = []
    for pos, idx in enumerate(risk_indices):
        records.append(
            {
                "client_id": str(client_ids[idx]),
                "churn_probability": round(float(probs[idx]), 4),
                "risk_segment": str(segments[idx]),
                "top_risk_factors": top_factors[pos],
            }
        )

    validate_and_write_json(records, output_json_path)
    logger.info("ПС-5 (Экспорт): записано %d записей в %s", len(records), output_json_path)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Пакетный инференс программного модуля ИАС ПОК (PyTorch MLP + SHAP)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Каталог с входными Parquet-витринами (по умолчанию ./data)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model_mlp_optimized.pt"),
        help="Путь к чекпоинту модели PyTorch (model_mlp_optimized.pt или model_mlp_baseline.pt)",
    )
    parser.add_argument(
        "--artifacts-path",
        type=Path,
        default=Path("artifacts/preprocessors.joblib"),
        help="Путь к сериализованным трансформерам предобработки и сегментации",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/churn_risk_predictions.json"),
        help="Целевой путь выходного JSON-файла для импорта в CRM",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Переопределение порога отсечения риска оттока [0.0..1.0]",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default="6GB",
        help="Лимит оперативной памяти для движка DuckDB (например, 6GB)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ensure_dataset_available(args.data_dir)
        run_scoring_pipeline(
            data_dir=args.data_dir,
            model_path=args.model_path,
            artifacts_path=args.artifacts_path,
            output_json_path=args.output,
            threshold_override=args.threshold,
            memory_limit=args.memory_limit,
        )
        return 0
    except DataContractError as exc:
        logger.error("Контролируемая остановка пайплайна: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        logger.exception("Непредвиденная ошибка выполнения: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
