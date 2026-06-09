# Uplift Modeling — прогнозирование эффекта рекламной кампании

Веб-приложение для прогнозирования изменения вероятности конверсии клиента под воздействием рекламной кампании на основе методов Uplift Modeling.

Система определяет:
- **кому стоит показать** рекламу (Persuadables);
- **кому реклама не нужна** (Sure Things, Lost Causes);
- **кому реклама может навредить** (Do Not Disturb);
- **ожидаемый прирост** конверсии для каждого клиента.

---

## Содержание

- [Архитектура](#архитектура)
- [Установка и запуск](#установка-и-запуск)
- [Пользователи системы](#пользователи-системы)
- [Входные данные](#входные-данные)
- [Интерфейс Streamlit](#интерфейс-streamlit)
- [Диаграммы](#диаграммы)
- [Критерии готовности](#критерии-готовности)

---

## Архитектура

```
project/
├── app.py                  # Streamlit-приложение
├── train_pipeline.py       # CLI-скрипт обучения
├── requirements.txt        # зависимости
├── data/                   # CSV-датасеты
├── models/                 # сохранённые модели
├── src/
│   ├── data_loader.py      # загрузка CSV / Hillstrom
│   ├── preprocessing.py    # очистка, кодирование, split, scale
│   ├── uplift_model.py     # T-Learner (TwoModels + XGBoost)
│   ├── evaluator.py        # метрики и Qini Curve
│   └── predictor.py        # прогноз одного / массовый
├── outputs/
│   ├── predictions.csv     # результаты массового прогноза
│   └── reports/            # графики (Qini Curve, EDA)
└── docs/                   # документация
```

---

## Установка и запуск

### Требования

- Python 3.11
- OpenMP (`brew install libomp` на macOS)

### Установка

```bash
git clone <repo> && cd frilance
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Запуск

**Streamlit UI:**
```bash
source venv/bin/activate
streamlit run app.py
```

**CLI-обучение (без UI):**
```bash
source venv/bin/activate
python train_pipeline.py
```

---

## Пользователи системы

### Аналитик
- загружает датасет;
- обучает модель T-Learner;
- оценивает качество (Uplift@K, AUUC, Qini);
- просматривает Qini Curve.

### Маркетолог
- загружает файл клиентов;
- получает прогноз uplift;
- выгружает список клиентов для кампании.

---

## Входные данные

CSV-файл с обязательными колонками `treatment` и `conversion`:

| age | income | purchases | treatment | conversion |
|-----|--------|-----------|-----------|------------|
| 25  | 50000  | 3         | 1         | 1          |
| 41  | 70000  | 7         | 0         | 0          |

- **X** — признаки клиента (любые колонки кроме treatment/conversion)
- **T** — воздействие: `1` — реклама показана, `0` — не показана
- **Y** — конверсия: `1` — совершил покупку, `0` — не совершил

Встроенный датасет: **Hillstrom Email Marketing** (64 000 записей, 3 группы, конверсия ~0.9%).

---

## Интерфейс Streamlit

### Вкладка 1 — Обучение модели
- выбор источника: Hillstrom или свой CSV;
- отображение загруженных данных;
- кнопка **«Обучить модель»** — запускает полный pipeline.

### Вкладка 2 — Метрики качества
- **Uplift@30%** — средний uplift среди топ-30% клиентов;
- **AUUC** — Area Under Uplift Curve (качество ранжирования);
- **Qini Coefficient** — прирост над случайной моделью;
- **Qini Curve** — график с кривыми модели, идеала и случайной модели.

### Вкладка 3 — Прогноз одного клиента
- ручной ввод признаков;
- результат: вероятности с/без рекламы и ожидаемый uplift.

### Вкладка 4 — Массовый прогноз
- загрузка CSV с клиентами;
- выгрузка `predictions.csv` с колонками:
  - `client_id` — идентификатор;
  - `uplift` — ожидаемый прирост;
  - `rank` — место в рейтинге;
  - `recommended` — рекомендация показать рекламу (1 — да, 0 — нет).

---

## Диаграммы

### Диаграмма компонентов

```mermaid
flowchart TD
    A[CSV-файл] --> B[Data Loader]
    B --> C[Preprocessing]
    C --> D[T-Learner]
    D --> E[Evaluator]
    E --> F[Streamlit UI]

    subgraph src
        B
        C
        D
        E
    end

    F --> G[Predictions CSV]
    F --> H[Qini Curve]
    F --> I[Метрики]
```

### Диаграмма классов

```mermaid
classDiagram
    class DataLoader {
        +load_csv(path) DataFrame
        +load_hillstrom() DataFrame
        +validate_treatment(df)
    }

    class Preprocessor {
        +separate_columns(df) X, y, t
        +prepare_hillstrom(df) DataFrame
        +encode_categoricals(X) DataFrame
        +scale_features(X_train, X_test) X_train, X_test, Scaler
        +split_data(X, y, t) X_train, X_test, y_train, y_test, t_train, t_test
    }

    class UpliftModel {
        -model: TwoModels
        +fit(X, y, t)
        +predict_uplift(X) ndarray
        +predict_proba_control(X) ndarray
        +predict_proba_treatment(X) ndarray
    }

    class Evaluator {
        +compute_uplift_at_k(y_true, uplift, treatment, k) float
        +compute_auuc(y_true, uplift, treatment) float
        +compute_qini(y_true, uplift, treatment) float
        +plot_qini(y_true, uplift, treatment, ax)
        +create_report(y_true, uplift, treatment, save_path) dict
    }

    class Predictor {
        -model: UpliftModel
        -feature_names: list
        +predict_single(features) dict
        +predict_batch(X, client_ids) DataFrame
    }

    DataLoader --> Preprocessor : передаёт DataFrame
    Preprocessor --> UpliftModel : передаёт X_train, y_train, t_train
    UpliftModel --> Evaluator : передаёт uplift, y_test, t_test
    UpliftModel --> Predictor : передаёт обученную модель
```

### Диаграмма последовательности (обучение)

```mermaid
sequenceDiagram
    participant User as Пользователь
    participant UI as Streamlit
    participant DL as Data Loader
    participant PP as Preprocessor
    participant Model as UpliftModel
    participant Eval as Evaluator

    User->>UI: загружает CSV
    UI->>DL: load_csv(path)
    DL-->>UI: DataFrame

    User->>UI: нажимает «Обучить»
    UI->>PP: separate_columns(df)
    UI->>PP: encode_categoricals(X)
    UI->>PP: split_data(X, y, t)

    UI->>Model: fit(X_train, y_train, t_train)
    Model-->>UI: модель обучена

    UI->>Model: predict_uplift(X_test)
    Model-->>UI: uplift

    UI->>Eval: create_report(y_test, uplift, t_test)
    Eval-->>UI: метрики + Qini Curve

    UI-->>User: отображение результатов
```

### Диаграмма последовательности (прогноз)

```mermaid
sequenceDiagram
    participant User as Пользователь
    participant UI as Streamlit
    participant Pred as Predictor
    participant Model as UpliftModel

    User->>UI: вводит признаки / загружает CSV
    UI->>Pred: predict_single(features) / predict_batch(df)
    Pred->>Model: predict_uplift(X)
    Model-->>Pred: uplift
    Pred-->>UI: результат с ранжированием
    UI-->>User: отображение + выгрузка CSV
```

---

## Критерии готовности

- [x] загружается CSV;
- [x] выполняется обучение T-Learner;
- [x] строится Qini Curve;
- [x] вычисляется Uplift@K;
- [x] выполняется прогноз одного клиента;
- [x] выполняется прогноз набора клиентов;
- [x] результаты сохраняются в CSV;
- [x] присутствует пользовательский интерфейс Streamlit;
- [x] подготовлена документация.

Полный цикл причинно-следственного моделирования: данные → обучение → uplift → ранжирование → оценка → рекомендации маркетологу.
