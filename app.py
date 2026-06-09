import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_csv
from src.preprocessing import (
    prepare_hillstrom,
    separate_columns,
    encode_categoricals,
    scale_features,
    split_data,
)
from src.uplift_model import UpliftModel
from src.evaluator import create_report, plot_qini
from src.predictor import Predictor

st.set_page_config(page_title="Uplift Modeling", layout="wide")
st.title("Uplift Modeling — прогнозирование эффекта рекламной кампании")

tab1, tab2, tab3, tab4 = st.tabs([
    "Обучение модели",
    "Метрики качества",
    "Прогноз одного клиента",
    "Массовый прогноз"
])

if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 't_test' not in st.session_state:
    st.session_state.t_test = None

with tab1:
    st.header("Загрузка данных и обучение")

    data_source = st.radio("Источник данных:", [
        "Hillstrom (встроенный датасет)",
        "Свой CSV-файл"
    ])

    if data_source == "Hillstrom (встроенный датасет)":
        from src.data_loader import load_hillstrom
        if st.button("Загрузить Hillstrom датасет"):
            with st.spinner("Загрузка..."):
                df = load_hillstrom(target_col='conversion')
                df = prepare_hillstrom(df)
                st.session_state.raw_df = df
                st.success(f"Загружено: {df.shape[0]} строк, {df.shape[1]} колонок")
    else:
        uploaded_file = st.file_uploader("Загрузите CSV-файл", type="csv")
        if uploaded_file is not None:
            df = load_csv(uploaded_file)
            st.session_state.raw_df = df
            st.write(f"Загружено строк: {df.shape[0]}, колонок: {df.shape[1]}")

    if 'raw_df' in st.session_state and st.session_state.raw_df is not None:
        df = st.session_state.raw_df
        st.dataframe(df.head())

        if st.button("Обучить модель", type="primary"):
            with st.spinner("Обучение..."):
                X, y, t = separate_columns(df)
                X = encode_categoricals(X)
                X_train, X_test, y_train, y_test, t_train, t_test = split_data(X, y, t)
                X_train, X_test, scaler = scale_features(X_train, X_test)

                model = UpliftModel()
                model.fit(X_train, y_train, t_train)
                uplift = model.predict_uplift(X_test)
                metrics = create_report(y_test, uplift, t_test)

                predictor = Predictor(
                    model=model,
                    scaler=scaler,
                    feature_names=X_train.columns.tolist()
                )

                st.session_state.predictor = predictor
                st.session_state.metrics = metrics
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.t_test = t_test

                st.success("Модель обучена!")
    else:
        st.info("Выберите источник данных и загрузите датасет")

with tab2:
    st.header("Метрики качества модели")
    if st.session_state.metrics is not None:
        metrics = st.session_state.metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Uplift@30%", f"{metrics['uplift_at_30']:.4f}")
        col2.metric("AUUC", f"{metrics['auuc']:.4f}")
        col3.metric("Qini Coefficient", f"{metrics['qini_coefficient']:.4f}")

        fig, ax = plt.subplots(figsize=(10, 6))
        plot_qini(
            st.session_state.y_test,
            st.session_state.predictor.model.predict_uplift(st.session_state.X_test),
            st.session_state.t_test,
            ax=ax
        )
        st.pyplot(fig)
    else:
        st.info("Сначала обучите модель на вкладке «Обучение модели»")

with tab3:
    st.header("Прогноз для одного клиента")
    if st.session_state.predictor is not None:
        with st.form("single_prediction"):
            col1, col2 = st.columns(2)
            with col1:
                recency = st.number_input("Месяцев с последней покупки", min_value=1, max_value=12, value=6)
                history = st.number_input("Сумма прошлых покупок ($)", min_value=0.0, value=200.0, step=10.0)
                mens = st.selectbox("Покупал мужские товары", [0, 1])
            with col2:
                womens = st.selectbox("Покупал женские товары", [0, 1])
                zip_code = st.selectbox("Регион", ["Urban", "Surburban", "Rural"])
                newbie = st.selectbox("Новый клиент", [0, 1])
                channel = st.selectbox("Канал", ["Web", "Phone", "Multichannel"])

            submitted = st.form_submit_button("Рассчитать uplift")
            if submitted:
                features = {
                    'recency': recency,
                    'history': history,
                    'mens': mens,
                    'womens': womens,
                    'zip_code': zip_code,
                    'newbie': newbie,
                    'channel': channel,
                }
                result = st.session_state.predictor.predict_single(features)
                st.success(f"""
                **Вероятность покупки без рекламы:** {result['prob_control']:.2%}
                **Вероятность покупки после рекламы:** {result['prob_treatment']:.2%}
                **Ожидаемый uplift:** +{result['uplift']:.2%}
                """)
    else:
        st.info("Сначала обучите модель на вкладке «Обучение модели»")

with tab4:
    st.header("Массовый прогноз")
    if st.session_state.predictor is not None:
        pred_file = st.file_uploader("Загрузите CSV с клиентами для прогноза", type="csv", key="pred")
        if pred_file is not None:
            df_pred = pd.read_csv(pred_file)
            st.write(f"Загружено клиентов: {df_pred.shape[0]}")
            if st.button("Выполнить прогноз", type="primary"):
                with st.spinner("Прогнозирование..."):
                    results = st.session_state.predictor.predict_batch(df_pred)
                    st.dataframe(results)
                    csv = results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "Скачать predictions.csv",
                        csv,
                        "predictions.csv",
                        "text/csv"
                    )
    else:
        st.info("Сначала обучите модель на вкладке «Обучение модели»")
