# Информационно-аналитическая система прогнозирования оттока клиентов (ИАС ПОК)

**Автор:** Кучерявых Филипп Михайлович  
**Направление подготовки:** `09.03.03 Прикладная информатика` (профиль «Искусственный интеллект и анализ данных»)  
**Репозиторий проекта:** [https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice](https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice)

Исследовательский прототип фонового программного модуля пакетного прогнозирования оттока клиентов, поведенческой сегментации и интерпретации факторов риска для Отдела поддержки клиентов облачного IaaS/SaaS-провайдера (в соответствии с ТЗ по **ГОСТ 34.602-2020**).

---

## 1. Архитектура и состав проекта

Модуль функционирует в пакетном режиме (`Batch Processing`) без собственного графического интерфейса (результаты выгружаются в валидированный `JSON`-файл для штатной корпоративной CRM-системы):

* **`ias_pok_prototype.ipynb`** — полный исследовательский цикл в Jupyter Notebook: прямая загрузка данных, SQL-конструирование признаков в `DuckDB` поверх `Parquet`, очистка и предобработка без утечек данных (`IQR`, `StandardScaler`, `OneHotEncoder`), разведочный анализ (EDA), сегментация (`PCA` + `K-Means`), проектирование и двухэтапное обучение полносвязной нейронной сети `PyTorch` (`MLP v1` → `MLP v2`), интерпретация `SHAP` для группы риска, экспорт `JSON` и автоматизированные приемочные тесты (`КП-01` – `КП-12`).
* **`main.py`** — командный скрипт (CLI) для автономного пакетного инференса любой из сохраненных моделей (`model_mlp_optimized.pt` или `model_mlp_baseline.pt`) без повторного обучения.
* **`model_mlp_baseline.pt`** — самодостаточный чекпоинт базовой конфигурации нейронной сети (`MLP Baseline`: веса, описание слоев, порог `0.50`).
* **`model_mlp_optimized.pt`** — самодостаточный чекпоинт целевой оптимизированной нейронной сети (`MLP Optimized`: веса, описание слоев, калиброванный порог отсечения).
* **`artifacts/preprocessors.joblib`** — сериализованные статистики импутации, границы `IQR`, `StandardScaler`, `OneHotEncoder`, `PCA`, `K-Means`, оптимальный порог `threshold` и фоновая подвыборка для `SHAP`.
* **`data/*.parquet`** — три нормализованные обезличенные витрины данных IaaS/SaaS (`clients_profile.parquet`, `telemetry_summary.parquet`, `billing_summary.parquet`).
* **`output/churn_risk_predictions.json`** — эталонный выходной JSON-файл (`UTF-8`) по контракту интеграции с CRM.

---

## 2. Источник набора данных

Прототип построен на реальном открытом наборе данных об оттоке подписчиков облачного сервиса (**WSDM — KKBox's Churn Prediction Challenge**: [https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)), адаптированном и русифицированном под предметную область IaaS/SaaS-провайдера (`5 000` клиентов, доля оттока `6.4%`, демографические ПДн исключены в соответствии с 152-ФЗ).

В коде предусмотрена автоматическая прямая загрузка подготовленных обезличенных `Parquet`-витрин по веб-ссылке из публичного репозитория ([https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice/tree/main/data](https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice/tree/main/data), базовый raw-URL: `https://raw.githubusercontent.com/philippkuch/Kucheriavykh_pre_diploma_prictice/main/data`, переопределяется через переменную окружения `IAS_POK_DATASET_BASE_URL`) при отсутствии локального кэша в `./data/`.

---

## 3. Установка и развертывание в чистом окружении

Требуется **Python 3.10+**. Все зависимости фиксированы в `requirements.txt` и не требуют платных ключей или аккаунтов.

```bash
# 1. Клонирование репозитория
git clone https://github.com/philippkuch/Kucheriavykh_pre_diploma_prictice.git
cd Kucheriavykh_pre_diploma_prictice

# 2. Создание и активация чистого виртуального окружения
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Установка зависимостей с фиксированными версиями
pip install -r requirements.txt
```

---

## 4. Основные команды и сценарии использования

### Сценарий 1. Полное воспроизведение исследования, обучения и приемочных тестов (Jupyter Notebook)
Откройте и выполните все ячейки `ias_pok_prototype.ipynb` (`Restart & Run All`) в Jupyter Lab / VS Code / Google Colab:
```bash
jupyter notebook ias_pok_prototype.ipynb
```

### Сценарий 2. Автономный пакетный скоринг через `main.py` (поддержка обеих сохраненных моделей)
```bash
# Штатный запуск целевой оптимизированной модели (по умолчанию model_mlp_optimized.pt)
python main.py

# Запуск базовой конфигурации нейросети для сравнительной проверки
python main.py --model-path model_mlp_baseline.pt --output output/baseline_predictions.json

# Запуск с пользовательским путем выгрузки, лимитом RAM DuckDB и порогом риска
python main.py --data-dir data --model-path model_mlp_optimized.pt --output output/churn_risk_predictions.json --memory-limit 6GB

# Проверка граничного сценария пустой группы риска (ГС-04 -> формирует [])
python main.py --threshold 1.0 --output output/empty_check.json
```
