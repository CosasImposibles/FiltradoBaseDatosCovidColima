import re
import importlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import base64

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
from django.shortcuts import render
from sklearn.compose import ColumnTransformer
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score, silhouette_score
from sklearn.metrics import make_scorer
from sklearn.metrics import davies_bouldin_score, pairwise_distances
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE_CANDIDATES = [
    Path(r'D:\UNIVERSIDAD\9no Cuatrimestre\Extraccion de Conocimiento En Base de datos CADD\covid_colima\CovidColima.CovidDiccionarioClean.csv'),
    Path(__file__).resolve().parents[1] / 'estadisticas_covid.csv',
]

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / 'artifacts'
MORTALITY_ARTIFACT = ARTIFACTS_DIR / 'mortality_dashboard.joblib'
CASE_STUDY_ARTIFACT = ARTIFACTS_DIR / 'case_study_dashboard.joblib'


def _load_artifact(path):
    try:
        if path.exists():
            return joblib.load(path)
    except Exception:
        return None
    return None


def _save_artifact(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)


def get_dataset_file():
    for path in DATA_FILE_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        'No se encontró el archivo de datos. Coloca el CSV en: ' + ', '.join(str(p) for p in DATA_FILE_CANDIDATES)
    )


@lru_cache(maxsize=1)
def load_dataframe():
    csv_path = get_dataset_file()
    df = pd.read_csv(csv_path, low_memory=False)
    if 'EDAD' in df.columns:
        df['EDAD'] = pd.to_numeric(df['EDAD'], errors='coerce')
    return df


def parse_age_range(query_text):
    if not query_text:
        return None, None
    query_text = query_text.strip()
    match = re.search(r'(\d{1,3})\s*[-–]+\s*(\d{1,3})', query_text)
    if match:
        return int(match.group(1)), int(match.group(2))
    match = re.search(r'^(\d{1,3})\s*$', query_text)
    if match:
        age = int(match.group(1))
        return age, age
    return None, None


def apply_yes_no_filter(df, field_name, selected):
    if not selected or field_name not in df.columns:
        return df
    selected_norm = str(selected).strip().upper()
    values = normalize_string(df[field_name])
    if selected_norm == 'SI':
        if field_name == 'NACIONALIDAD':
            mask = ~values.isin(['NO ESPECIFICADO', '', 'NAN', 'NONE'])
        else:
            mask = values == 'SI'
    elif selected_norm == 'NO':
        mask = values == 'NO'
    elif selected_norm == 'NO ESPECIFICADO':
        mask = values.isin(['NO ESPECIFICADO', '', 'NAN', 'NONE'])
    else:
        return df
    return df[mask]


def detect_death_mask(df):
    for c in df.columns:
        uc = c.upper()
        if 'FALLEC' in uc or 'FECHA_DEF' in uc or uc == 'DEF' or 'MUER' in uc:
            death_col = c
            s = df[death_col]
            if 'FECHA' in death_col.upper() or 'FECHA_DEF' in death_col.upper():
                death_mask = s.notna() & (s.astype(str).str.strip().replace('0000-00-00', '') != '')
            else:
                s_str = s.astype(str).str.upper().str.strip()
                death_mask = s_str.isin(['SI', 'SÍ', 'YES', 'Y', 'TRUE', '1'])
            return death_col, death_mask
    return None, None


def _compute_mortality_model(df):
    death_col, death_mask = detect_death_mask(df)

    result = {
        'ready': False,
        'metrics_html': '<div>No se pudo entrenar el modelo de mortalidad.</div>',
        'confusion_b64': '',
        'feature_importance_html': '<div>No hay importancia de variables disponible.</div>',
        'report_html': '<div>No disponible</div>',
        'model': None,
    }

    if death_mask is None or len(df) == 0:
        return result

    y = death_mask.astype(int)
    if y.nunique() < 2 or y.sum() < 2 or (len(y) - y.sum()) < 2:
        result['metrics_html'] = '<div>No hay clases suficientes para entrenar un clasificador.</div>'
        return result

    feature_candidates = [
        'EDAD', 'SEXO', 'ORIGEN', 'SECTOR', 'ENTIDAD_RES', 'TIPO_PACIENTE',
        'NEUMONIA', 'DIABETES', 'EPOC', 'ASMA', 'INMUSUPR', 'HIPERTENSION',
        'OTRA_COM', 'CARDIOVASCULAR', 'OBESIDAD', 'RENAL_CRONICA', 'TABAQUISMO',
        'EMBARAZO', 'INDIGENA', 'HABLA_LENGUA_INDIG', 'MIGRANTE', 'NACIONALIDAD'
    ]
    available_features = [c for c in feature_candidates if c in df.columns]
    if not available_features:
        result['metrics_html'] = '<div>No hay variables utilizables para el modelo.</div>'
        return result

    X = df[available_features].copy()
    if 'EDAD' in X.columns:
        X['EDAD'] = pd.to_numeric(X['EDAD'], errors='coerce')

    categorical_features = [c for c in available_features if c != 'EDAD']
    numeric_features = ['EDAD'] if 'EDAD' in available_features else []

    for col in categorical_features:
        X[col] = X[col].astype(object)
        X[col] = X[col].where(X[col].notna(), pd.NA)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', encoder),
            ]), categorical_features),
        ],
        remainder='drop',
    )

    model = Pipeline([
        ('preprocess', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')),
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics_df = pd.DataFrame([
        {'Métrica': 'Accuracy', 'Valor': accuracy_score(y_test, y_pred)},
        {'Métrica': 'Precision', 'Valor': precision_score(y_test, y_pred, zero_division=0)},
        {'Métrica': 'Recall', 'Valor': recall_score(y_test, y_pred, zero_division=0)},
        {'Métrica': 'F1', 'Valor': f1_score(y_test, y_pred, zero_division=0)},
    ])
    try:
        metrics_df = pd.concat([
            metrics_df,
            pd.DataFrame([{'Métrica': 'ROC AUC', 'Valor': roc_auc_score(y_test, y_prob)}]),
        ], ignore_index=True)
    except Exception:
        pass

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={'index': 'Clase'})
    report_df = report_df[report_df['Clase'].isin(['0', '1', 'accuracy', 'macro avg', 'weighted avg'])].copy()
    if 'Clase' in report_df.columns:
        report_df['Clase'] = report_df['Clase'].replace({'0': 'No fallecido', '1': 'Fallecido'})

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Reds',
        cbar=False,
        xticklabels=['No fallecido', 'Fallecido'],
        yticklabels=['No fallecido', 'Fallecido'],
        ax=ax,
    )
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_title('Matriz de confusión')
    result['confusion_b64'] = fig_to_base64(fig)

    feature_names = model.named_steps['preprocess'].get_feature_names_out()
    coefs = model.named_steps['classifier'].coef_[0]
    importance_df = pd.DataFrame({
        'Variable': feature_names,
        'Coeficiente': coefs,
        'Impacto absoluto': np.abs(coefs),
    }).sort_values('Impacto absoluto', ascending=False)
    if not importance_df.empty:
        top_importance = importance_df.head(10).copy()
        top_importance['Dirección'] = np.where(top_importance['Coeficiente'] >= 0, 'Mayor riesgo', 'Menor riesgo')
        result['feature_importance_html'] = top_importance[['Variable', 'Coeficiente', 'Dirección']].to_html(index=False, classes='table', float_format='{:,.4f}'.format)

    result.update({
        'ready': True,
        'metrics_html': metrics_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
        'report_html': report_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
        'model': model,
        'available_features': available_features,
        'death_col': death_col,
    })
    return result


@lru_cache(maxsize=1)
def build_mortality_model_cached():
    artifact = _load_artifact(MORTALITY_ARTIFACT)
    if artifact is not None:
        return artifact
    return _compute_mortality_model(load_dataframe())


def _build_case_study_preprocessor(feature_columns):
    numeric_features = [
        c for c in feature_columns
        if c in {'EDAD', 'SEXO_BINARIO', 'TOTAL_COMORBILIDADES_RESPIRATORIAS'}
    ]
    categorical_features = [c for c in feature_columns if c != 'EDAD']
    categorical_features = [c for c in categorical_features if c not in numeric_features]

    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

    return ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', encoder),
            ]), categorical_features),
        ],
        remainder='drop',
    )


def _choose_operating_threshold(probabilities, y_true, min_recall=0.15):
    best_threshold = 0.50
    best_key = (-1.0, -1.0, -1.0)
    fallback_threshold = 0.35
    fallback_key = (-1.0, -1.0, -1.0)
    min_positive_predictions = max(1, int(len(y_true) * 0.001))

    for threshold in np.linspace(0.01, 0.99, 99):
        predicted = (probabilities >= threshold).astype(int)
        positive_predictions = int(predicted.sum())
        if positive_predictions == 0:
            continue

        precision = precision_score(y_true, predicted, zero_division=0)
        recall = recall_score(y_true, predicted, zero_division=0)
        f1 = f1_score(y_true, predicted, zero_division=0)

        if recall >= min_recall and positive_predictions >= min_positive_predictions:
            key = (f1, recall, precision)
            if key > best_key:
                best_key = key
                best_threshold = float(threshold)

        fallback_key_candidate = (f1, recall, precision)
        if fallback_key_candidate > fallback_key:
            fallback_key = fallback_key_candidate
            fallback_threshold = float(threshold)

    if best_key[0] >= 0:
        return best_threshold
    return fallback_threshold


def _prepare_case_study_frame(df, min_age=None, max_age=None):
    case_df = df.copy()
    if 'SEXO' in case_df.columns and 'SEXO_BINARIO' not in case_df.columns:
        sex_map = {
            'MUJER': 0,
            'FEMENINO': 0,
            'F': 0,
            '1': 0,
            'HOMBRE': 1,
            'MASCULINO': 1,
            'M': 1,
            '2': 1,
        }
        normalized_sex = case_df['SEXO'].astype(str).str.upper().str.strip()
        case_df['SEXO_BINARIO'] = normalized_sex.map(sex_map)

    respiratory_cols = [c for c in ['NEUMONIA', 'ASMA', 'EPOC'] if c in case_df.columns]
    if respiratory_cols and 'TOTAL_COMORBILIDADES_RESPIRATORIAS' not in case_df.columns:
        respiratory_total = np.zeros(len(case_df), dtype=float)
        for column in respiratory_cols:
            values = case_df[column].astype(str).str.upper().str.strip()
            respiratory_total += values.isin({'SI', 'SÍ', '1', 'TRUE', 'YES'}).astype(float)
        case_df['TOTAL_COMORBILIDADES_RESPIRATORIAS'] = respiratory_total

    death_col, death_mask = detect_death_mask(case_df)
    if death_col is not None and 'INTERPRETACION_DEFUNCION' not in case_df.columns:
        case_df['INTERPRETACION_DEFUNCION'] = np.where(death_mask, 'Fallecido', 'No fallecido')

    if death_col is not None and 'FECHA_DEFUNCION_INTERPRETADA' not in case_df.columns:
        raw_dates = case_df[death_col].astype(str).str.strip()
        parsed_dates = pd.to_datetime(raw_dates.replace({'0000-00-00': np.nan, '9999-99-99': np.nan}), errors='coerce')
        case_df['FECHA_DEFUNCION_INTERPRETADA'] = np.where(
            parsed_dates.notna(),
            parsed_dates.dt.strftime('%Y-%m-%d'),
            'No aplica',
        )

    if 'EDAD' in case_df.columns:
        case_df['EDAD'] = pd.to_numeric(case_df['EDAD'], errors='coerce')
        if min_age is not None:
            case_df = case_df[case_df['EDAD'] >= min_age]
        if max_age is not None:
            case_df = case_df[case_df['EDAD'] <= max_age]
    return case_df


def _build_factor_association_table(df, death_mask):
    candidate_cols = [
        'NEUMONIA', 'TIPO_PACIENTE', 'DIABETES', 'HIPERTENSION', 'OBESIDAD',
        'RENAL_CRONICA', 'EPOC', 'ASMA', 'INMUSUPR', 'CARDIOVASCULAR',
        'TABAQUISMO', 'EMBARAZO', 'INTUBADO', 'UCI'
    ]
    available_cols = [c for c in candidate_cols if c in df.columns]
    if not available_cols:
        return '<div>No hay variables clínicas suficientes para construir factores asociados.</div>'

    rows = []
    y = death_mask.astype(int)

    for col in available_cols:
        s = df[col].astype(str).str.upper().str.strip()
        yes_mask = s.isin(['SI', 'SÍ', '1', 'TRUE', 'YES', 'HOSPITALIZADO', 'UCI', 'INTUBADO'])
        no_mask = s.isin(['NO', '0', 'FALSE', 'AMBULATORIO'])

        yes_n = int(yes_mask.sum())
        no_n = int(no_mask.sum())
        if yes_n < 20 or no_n < 20:
            continue

        yes_death_rate = float(y[yes_mask].mean() * 100) if yes_n else np.nan
        no_death_rate = float(y[no_mask].mean() * 100) if no_n else np.nan
        rr = (yes_death_rate / no_death_rate) if (no_death_rate and no_death_rate > 0) else np.nan
        diff = yes_death_rate - no_death_rate if np.isfinite(yes_death_rate) and np.isfinite(no_death_rate) else np.nan

        rows.append({
            'Factor': col,
            'Casos SI': yes_n,
            'Mortalidad SI (%)': yes_death_rate,
            'Casos NO': no_n,
            'Mortalidad NO (%)': no_death_rate,
            'Riesgo relativo SI/NO': rr,
            'Diferencia absoluta (%)': diff,
        })

    if not rows:
        return '<div>No se pudieron estimar factores asociados por falta de observaciones SI/NO suficientes.</div>'

    factors_df = pd.DataFrame(rows).sort_values('Riesgo relativo SI/NO', ascending=False)
    return factors_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format)


def _safe_binary_classification_summary(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precisión': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
    }


def _build_basic_apriori_rules(case_df):
    item_builders = [
        ('NEUMONIA=SI', 'NEUMONIA', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('DIABETES=SI', 'DIABETES', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('HIPERTENSION=SI', 'HIPERTENSION', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('OBESIDAD=SI', 'OBESIDAD', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('RENAL_CRONICA=SI', 'RENAL_CRONICA', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('CARDIOVASCULAR=SI', 'CARDIOVASCULAR', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('TABAQUISMO=SI', 'TABAQUISMO', {'SI', 'SÍ', '1', 'TRUE', 'YES'}),
        ('TIPO_PACIENTE=HOSPITALIZADO', 'TIPO_PACIENTE', {'HOSPITALIZADO', '2'}),
        ('SEXO=HOMBRE', 'SEXO', {'HOMBRE', 'MASCULINO', 'M', '2'}),
    ]

    binary_columns = {}
    for item_name, column, positives in item_builders:
        if column not in case_df.columns:
            continue
        values = case_df[column].astype(str).str.upper().str.strip()
        mask = values.isin(positives)
        if int(mask.sum()) >= 5:
            binary_columns[item_name] = mask.to_numpy(dtype=bool)

    if len(binary_columns) < 2:
        return '<div>No hubo suficientes variables binarias frecuentes para generar reglas de asociación.</div>'

    transactions = pd.DataFrame(binary_columns)
    min_support = 0.02
    frequent_items = []
    supports = {}

    for column in transactions.columns:
        support = float(transactions[column].mean())
        if support >= min_support:
            frequent_items.append(column)
            supports[(column,)] = support

    rules = []
    for idx, antecedent in enumerate(frequent_items):
        left = transactions[antecedent]
        for consequent in frequent_items[idx + 1:]:
            right = transactions[consequent]
            pair_support = float((left & right).mean())
            if pair_support < min_support:
                continue

            left_support = supports[(antecedent,)]
            right_support = supports[(consequent,)]

            confidence_lr = pair_support / left_support if left_support else np.nan
            confidence_rl = pair_support / right_support if right_support else np.nan
            lift_lr = confidence_lr / right_support if right_support else np.nan
            lift_rl = confidence_rl / left_support if left_support else np.nan

            rules.append({
                'Algoritmo': 'Apriori',
                'Regla': f'{antecedent} -> {consequent}',
                'Support': pair_support,
                'Confidence': confidence_lr,
                'Lift': lift_lr,
            })
            rules.append({
                'Algoritmo': 'Apriori',
                'Regla': f'{consequent} -> {antecedent}',
                'Support': pair_support,
                'Confidence': confidence_rl,
                'Lift': lift_rl,
            })

    if not rules:
        return '<div>No se encontraron reglas con soporte suficiente para el conjunto general de pacientes.</div>'

    rules_df = pd.DataFrame(rules).sort_values(['Lift', 'Confidence', 'Support'], ascending=False).head(10)
    return rules_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format)


def _build_supervised_case_study(df):
    case_df = _prepare_case_study_frame(df)
    death_col, death_mask = detect_death_mask(case_df)
    result = {
        'ready': False,
        'summary_html': '<div>No hay suficientes datos para el caso de estudio en todas las edades.</div>',
        'best_model_html': '<div>No disponible.</div>',
        'supervised_html': '<div>No disponible.</div>',
        'factor_table_html': '<div>No disponible.</div>',
        'best_model_name': 'No disponible',
        'best_precision': 0.0,
        'best_recall': 0.0,
        'best_f1': 0.0,
        'best_threshold': 0.5,
        'best_confusion_b64': '',
    }

    if death_mask is None or len(case_df) < 50:
        return result

    y = death_mask.astype(int)
    if y.nunique() < 2 or y.sum() < 3 or (len(y) - y.sum()) < 3:
        return result

    feature_columns = [
        'EDAD', 'SEXO', 'SEXO_BINARIO', 'ORIGEN', 'SECTOR', 'ENTIDAD_RES', 'TIPO_PACIENTE',
        'NEUMONIA', 'DIABETES', 'EPOC', 'ASMA', 'INMUSUPR', 'HIPERTENSION',
        'OTRA_COM', 'CARDIOVASCULAR', 'OBESIDAD', 'RENAL_CRONICA', 'TABAQUISMO',
        'EMBARAZO', 'INDIGENA', 'HABLA_LENGUA_INDIG', 'MIGRANTE', 'NACIONALIDAD',
        'TOTAL_COMORBILIDADES_RESPIRATORIAS'
    ]
    feature_columns = [c for c in feature_columns if c in case_df.columns]
    X = case_df[feature_columns].copy()
    if 'EDAD' in X.columns:
        X['EDAD'] = pd.to_numeric(X['EDAD'], errors='coerce')
    for column in X.columns:
        if column != 'EDAD':
            X[column] = X[column].astype(object).where(X[column].notna(), pd.NA)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )

    preprocessor = _build_case_study_preprocessor(feature_columns)

    pos_train = int(y_train.sum())
    neg_train = int(len(y_train) - pos_train)
    imbalance_ratio = max(1, int(round(neg_train / max(1, pos_train))))
    class_weight_map = {0: 1, 1: min(300, max(20, imbalance_ratio))}

    smote_available = False
    resampler_name = 'Class Weight (sin remuestreo)'
    try:
        imblearn_over_sampling = importlib.import_module('imblearn.over_sampling')
        imblearn_pipeline = importlib.import_module('imblearn.pipeline')
        ADASYN = imblearn_over_sampling.ADASYN
        BorderlineSMOTE = imblearn_over_sampling.BorderlineSMOTE
        RandomOverSampler = imblearn_over_sampling.RandomOverSampler
        ImbPipeline = imblearn_pipeline.Pipeline
        smote_available = True
        if pos_train >= 10:
            resampler = BorderlineSMOTE(random_state=42, k_neighbors=min(5, max(1, pos_train - 1)))
            resampler_name = 'BorderlineSMOTE'
        elif pos_train >= 5:
            resampler = ADASYN(random_state=42, n_neighbors=min(3, max(1, pos_train - 1)))
            resampler_name = 'ADASYN'
        else:
            resampler = RandomOverSampler(random_state=42)
            resampler_name = 'RandomOverSampler'
    except Exception:
        ImbPipeline = None
        resampler = None

    supervised_models = {
        'Regresion Logistica Balanceada': {
            'estimator': LogisticRegression(max_iter=2000, class_weight=class_weight_map, solver='liblinear'),
            'params': {
                'classifier__C': [0.05, 0.1, 0.5, 1, 2, 5, 10],
            },
            'example': 'Linea base interpretable para comparar sensibilidad en clase minoritaria.',
        },
        'Random Forest Balanceado': {
            'estimator': RandomForestClassifier(
                random_state=42,
                class_weight=class_weight_map,
                n_jobs=-1,
            ),
            'params': {
                'classifier__n_estimators': [120, 180, 260, 340],
                'classifier__max_depth': [None, 8, 12, 16],
                'classifier__min_samples_leaf': [1, 2, 4, 6],
                'classifier__max_features': ['sqrt', 'log2'],
            },
            'example': 'Ensamble robusto para desbalance y relaciones no lineales complejas.',
        },
        'Extra Trees Balanceado': {
            'estimator': ExtraTreesClassifier(
                random_state=42,
                class_weight=class_weight_map,
                n_jobs=-1,
            ),
            'params': {
                'classifier__n_estimators': [120, 200, 280, 360],
                'classifier__max_depth': [None, 8, 12, 16],
                'classifier__min_samples_leaf': [1, 2, 4, 6],
                'classifier__max_features': ['sqrt', 'log2'],
            },
            'example': 'Bosques extremadamente aleatorios para acelerar entrenamiento y mantener robustez.',
        },
    }

    supervised_rows = []
    best_bundle = None

    for name, config in supervised_models.items():
        if smote_available:
            model = ImbPipeline([
                ('preprocess', preprocessor),
                ('scale', StandardScaler()),
                ('resample', resampler),
                ('classifier', config['estimator']),
            ])
        else:
            model = Pipeline([
                ('preprocess', preprocessor),
                ('scale', StandardScaler()),
                ('classifier', config['estimator']),
            ])

        cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        max_random_trials = min(6, len(ParameterGrid(config['params'])))
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=config['params'],
            n_iter=max_random_trials,
            scoring='average_precision',
            cv=cv_strategy,
            n_jobs=1,
            refit=True,
            random_state=42,
        )
        search.fit(X_train, y_train)

        tuned_model = search.best_estimator_

        val_prob = tuned_model.predict_proba(X_val)[:, 1]
        threshold = _choose_operating_threshold(val_prob, y_val)

        test_prob = tuned_model.predict_proba(X_test)[:, 1]
        y_pred = (test_prob >= threshold).astype(int)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        try:
            roc_auc = roc_auc_score(y_test, test_prob)
        except Exception:
            roc_auc = np.nan

        try:
            pr_auc = average_precision_score(y_test, test_prob)
        except Exception:
            pr_auc = np.nan

        supervised_rows.append({
            'Algoritmo': name,
            'Ejemplo': config['example'],
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precisión': precision,
            'Recall': recall,
            'F1': f1,
            'ROC AUC': roc_auc,
            'PR AUC': pr_auc,
            'Umbral': threshold,
            'Mejores hiperparámetros': str(search.best_params_),
        })

        if best_bundle is None or pr_auc > best_bundle['pr_auc'] or (pr_auc == best_bundle['pr_auc'] and f1 > best_bundle['f1']):
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues',
                cbar=False,
                xticklabels=['No fallecido', 'Fallecido'],
                yticklabels=['No fallecido', 'Fallecido'],
                ax=ax,
            )
            ax.set_xlabel('Predicción')
            ax.set_ylabel('Real')
            ax.set_title(f'Matriz de confusión - {name}')

            best_bundle = {
                'name': name,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'pr_auc': pr_auc,
                'threshold': threshold,
                'confusion_b64': fig_to_base64(fig),
            }

    supervised_df = pd.DataFrame(supervised_rows).sort_values(['PR AUC', 'F1', 'Recall'], ascending=False)
    if not supervised_df.empty:
        best_row = supervised_df.iloc[0]
        result.update({
            'ready': True,
            'summary_html': (
                f"<div><strong>Casos de todas las edades:</strong> {len(case_df):,} registros | "
                f"<strong>Fallecidos:</strong> {int(y.sum()):,} | "
                f"<strong>Tasa de mortalidad:</strong> {y.mean() * 100:.2f}% | "
                f"<strong>Prevalencia base de fallecidos:</strong> {y.mean() * 100:.2f}% | "
                f"<strong>Balanceo en entrenamiento:</strong> {resampler_name if smote_available else resampler_name}</div>"
            ),
            'best_model_html': supervised_df.iloc[[0]].to_html(index=False, classes='table', float_format='{:,.4f}'.format),
            'supervised_html': supervised_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
            'factor_table_html': _build_factor_association_table(case_df, death_mask),
            'best_model_name': str(best_row['Algoritmo']),
            'best_precision': float(best_row['Precisión']),
            'best_recall': float(best_row['Recall']),
            'best_f1': float(best_row['F1']),
            'best_threshold': float(best_bundle['threshold']) if best_bundle else 0.5,
            'best_confusion_b64': best_bundle['confusion_b64'] if best_bundle else '',
        })

    return result


def _build_unsupervised_case_study(df):
    case_df = _prepare_case_study_frame(df)
    death_col, death_mask = detect_death_mask(case_df)
    result = {
        'unsupervised_html': '<div>No disponible.</div>',
        'unsupervised_summary_html': '<div>No disponible.</div>',
    }

    if death_mask is None or len(case_df) < 50:
        return result

    feature_columns = [
        'EDAD', 'SEXO', 'SEXO_BINARIO', 'TIPO_PACIENTE', 'NEUMONIA', 'DIABETES', 'HIPERTENSION',
        'OBESIDAD', 'RENAL_CRONICA', 'TABAQUISMO', 'EMBARAZO', 'CARDIOVASCULAR',
        'TOTAL_COMORBILIDADES_RESPIRATORIAS'
    ]
    feature_columns = [c for c in feature_columns if c in case_df.columns]
    X = case_df[feature_columns].copy()
    if 'EDAD' in X.columns:
        X['EDAD'] = pd.to_numeric(X['EDAD'], errors='coerce')
    for column in X.columns:
        if column != 'EDAD':
            X[column] = X[column].astype(object).where(X[column].notna(), pd.NA)

    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), ['EDAD'] if 'EDAD' in X.columns else []),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', encoder),
            ]), [c for c in X.columns if c != 'EDAD']),
        ],
        remainder='drop',
    )

    encoded = preprocessor.fit_transform(X)
    if hasattr(encoded, 'toarray'):
        encoded = encoded.toarray()
    encoded = np.asarray(encoded)

    scaler = StandardScaler()
    encoded_scaled = scaler.fit_transform(encoded)
    y_unsup = death_mask.astype(int).to_numpy()

    # Metodo del codo para elegir k (agrupacion particional).
    k_values = list(range(2, 9))
    inertias = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(encoded_scaled)
        inertias.append(float(km.inertia_))

    if len(inertias) >= 3:
        first_diff = np.diff(inertias)
        second_diff = np.diff(first_diff)
        elbow_idx = int(np.argmax(np.abs(second_diff)) + 1)
        best_k = int(k_values[elbow_idx])
    else:
        best_k = 3

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(k_values, inertias, marker='o', color='#0f766e', linewidth=2)
    ax.axvline(best_k, color='#dc2626', linestyle='--', linewidth=1.8, label=f'k recomendado = {best_k}')
    ax.set_title('Metodo del Codo (K-Means)')
    ax.set_xlabel('Numero de clusters (k)')
    ax.set_ylabel('Inercia (SSE)')
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    elbow_b64 = fig_to_base64(fig)

    def _metric_sample(X_arr, labels_arr, max_samples=1200):
        n = len(labels_arr)
        if n <= max_samples:
            return X_arr, labels_arr
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=max_samples, replace=False)
        return X_arr[idx], labels_arr[idx]

    def _dunn_index(X_arr, labels_arr):
        unique_labels = np.unique(labels_arr)
        if len(unique_labels) < 2:
            return np.nan
        dist = pairwise_distances(X_arr, metric='euclidean')

        intra_max = 0.0
        inter_min = np.inf

        for i, label_i in enumerate(unique_labels):
            idx_i = np.where(labels_arr == label_i)[0]
            if len(idx_i) > 1:
                intra = dist[np.ix_(idx_i, idx_i)].max()
                intra_max = max(intra_max, float(intra))
            for label_j in unique_labels[i + 1:]:
                idx_j = np.where(labels_arr == label_j)[0]
                inter = dist[np.ix_(idx_i, idx_j)].min()
                inter_min = min(inter_min, float(inter))

        if intra_max == 0 or not np.isfinite(inter_min):
            return np.nan
        return inter_min / intra_max

    kmeans_for_pca = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    kmeans_labels_for_plot = kmeans_for_pca.fit_predict(encoded_scaled)

    # Reduccion de dimensionalidad lineal con PCA para visualizacion.
    pca = PCA(n_components=2)
    pca_points = pca.fit_transform(encoded_scaled)
    pca_variance = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    scatter = ax.scatter(
        pca_points[:, 0],
        pca_points[:, 1],
        c=kmeans_labels_for_plot,
        cmap='tab10',
        s=14,
        alpha=0.72,
        edgecolors='none',
    )
    ax.set_title('PCA 2D de perfiles clinicos (todas las edades)')
    ax.set_xlabel(f'PC1 ({pca_variance[0] * 100:.2f}% varianza)')
    ax.set_ylabel(f'PC2 ({pca_variance[1] * 100:.2f}% varianza)')
    ax.grid(alpha=0.2)
    legend = ax.legend(*scatter.legend_elements(), title='Cluster', loc='best', frameon=True)
    ax.add_artist(legend)
    pca_b64 = fig_to_base64(fig)

    pca_df = pd.DataFrame([
        {'Componente': 'PC1', 'Varianza explicada (%)': pca_variance[0] * 100},
        {'Componente': 'PC2', 'Varianza explicada (%)': pca_variance[1] * 100},
        {'Componente': 'PC1 + PC2', 'Varianza explicada (%)': (pca_variance[0] + pca_variance[1]) * 100},
    ])

    cluster_methods = [
        (
            'K-Means',
            KMeans(n_clusters=best_k, random_state=42, n_init=10),
            'Particional: asigna cada caso al centroide mas cercano y minimiza inercia.',
        ),
        (
            'Jerarquico Aglomerativo',
            AgglomerativeClustering(n_clusters=best_k),
            'Jerarquico: fusiona clusters por cercania y permite analizar estructura por niveles.',
        ),
        (
            'Gaussian Mixture',
            GaussianMixture(n_components=best_k, random_state=42),
            'Modelo probabilistico: asigna pertenencia suave de cada caso a los clusters.',
        ),
        (
            'BIRCH',
            Birch(n_clusters=best_k),
            'Escalable: resume datos en CF-trees para clustering rapido en volumen grande.',
        ),
    ]

    rows = []
    for name, model, example_text in cluster_methods:
        if name == 'Gaussian Mixture':
            labels = model.fit_predict(encoded_scaled)
        else:
            labels = model.fit_predict(encoded_scaled)

        unique_labels = np.unique(labels)
        if len(unique_labels) > 1:
            metric_X, metric_labels = _metric_sample(encoded_scaled, labels, max_samples=1200)
            silhouette = silhouette_score(metric_X, metric_labels)
            davies_bouldin = davies_bouldin_score(metric_X, metric_labels)
            dunn = _dunn_index(metric_X, metric_labels)
        else:
            silhouette = np.nan
            davies_bouldin = np.nan
            dunn = np.nan

        cluster_stats = []
        for cluster_id in sorted(unique_labels):
            cluster_mask = labels == cluster_id
            cluster_size = int(cluster_mask.sum())
            cluster_death_rate = float(death_mask.iloc[cluster_mask].mean() * 100) if cluster_size else 0.0
            cluster_stats.append(f'Cluster {cluster_id}: {cluster_size:,} casos, mortalidad {cluster_death_rate:.2f}%')

        rows.append({
            'Algoritmo': name,
            'Ejemplo': example_text,
            'Clusters': int(len(unique_labels)),
            'Silhouette': silhouette,
            'Davies-Bouldin': davies_bouldin,
            'Dunn': dunn,
            'Resumen': ' | '.join(cluster_stats),
        })

    clustering_df = pd.DataFrame(rows).sort_values(['Silhouette', 'Dunn'], ascending=[False, False])

    X_train_unsup, X_test_unsup, y_train_unsup, y_test_unsup = train_test_split(
        encoded_scaled,
        y_unsup,
        test_size=0.20,
        random_state=42,
        stratify=y_unsup,
    )

    clustering_eval_html = '<div>No disponible.</div>'
    try:
        kmeans_eval = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        train_clusters = kmeans_eval.fit_predict(X_train_unsup)
        cluster_risk = pd.DataFrame({
            'cluster': train_clusters,
            'target': y_train_unsup,
        }).groupby('cluster', as_index=False)['target'].mean()
        global_rate = float(np.mean(y_train_unsup))
        high_risk_clusters = set(cluster_risk.loc[cluster_risk['target'] >= global_rate, 'cluster'].tolist())
        if not high_risk_clusters:
            high_risk_clusters = {int(cluster_risk.sort_values('target', ascending=False).iloc[0]['cluster'])}

        test_clusters = kmeans_eval.predict(X_test_unsup)
        clustering_pred = np.array([1 if cluster in high_risk_clusters else 0 for cluster in test_clusters], dtype=int)
        clustering_metrics = _safe_binary_classification_summary(y_test_unsup, clustering_pred)
        clustering_eval_df = pd.DataFrame([{
            'Algoritmo': 'K-Means (proxy de riesgo por cluster)',
            **clustering_metrics,
            'Clusters de mayor riesgo': ', '.join(str(cluster) for cluster in sorted(high_risk_clusters)),
        }])
        clustering_eval_html = clustering_eval_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format)
    except Exception:
        pass

    anomaly_html = '<div>No disponible.</div>'
    try:
        contamination = float(np.clip(np.mean(y_train_unsup), 0.01, 0.25))
        isolation_forest = IsolationForest(
            n_estimators=250,
            contamination=contamination,
            random_state=42,
        )
        isolation_forest.fit(X_train_unsup)
        anomaly_pred = (isolation_forest.predict(X_test_unsup) == -1).astype(int)
        anomaly_metrics = _safe_binary_classification_summary(y_test_unsup, anomaly_pred)
        anomaly_df = pd.DataFrame([{
            'Algoritmo': 'Isolation Forest',
            'Contamination': contamination,
            **anomaly_metrics,
        }])
        anomaly_html = anomaly_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format)
    except Exception:
        pass

    rules_html = _build_basic_apriori_rules(case_df)

    result['unsupervised_html'] = (
        "<div><strong>Clustering:</strong></div>"
        + clustering_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format)
        + "<div style='margin-top:14px;'><strong>Evaluacion externa del clustering:</strong> se toma K-Means y se marcan como positivos los clusters con mortalidad superior a la tasa base del entrenamiento.</div>"
        + clustering_eval_html
        + "<div style='margin-top:14px;'><strong>Deteccion de anomalías:</strong></div>"
        + anomaly_html
        + "<div style='margin-top:14px;'><strong>Reglas de asociación:</strong></div>"
        + rules_html
    )
    result['unsupervised_summary_html'] = (
        f"<div><strong>Variables usadas:</strong> {', '.join(feature_columns)}<br>"
        f"<strong>Objetivo:</strong> agrupar pacientes por perfiles clinicos y explorar que grupos concentran mayor mortalidad.<br>"
        f"<strong>Metodo del codo:</strong> k recomendado = {best_k} (aplicado a K-Means, Jerarquico, GMM y BIRCH).<br>"
        f"<strong>Reduccion de dimensionalidad:</strong> PCA a 2 componentes para visualizar estructura latente.<br>"
        f"<strong>Deteccion de anomalías:</strong> Isolation Forest usando perfiles raros como aproximacion a casos atipicos.<br>"
        f"<strong>Reglas de asociación:</strong> Apriori basico sobre variables binarias frecuentes.<br>"
        f"<strong>Lectura de metricas:</strong> Silhouette y Dunn mas altos son mejores; Davies-Bouldin mas bajo es mejor. Accuracy, precision, recall, F1 y TP/TN/FP/FN se reportan de forma externa solo para K-Means proxy e Isolation Forest, contrastando contra la etiqueta real de mortalidad.</div>"
        f"<div style='margin-top:10px;'><img src='data:image/png;base64,{elbow_b64}' alt='Metodo del codo' style='max-width:100%;border-radius:10px;border:1px solid #dbe7f1;'></div>"
        f"<div style='margin-top:12px;'><img src='data:image/png;base64,{pca_b64}' alt='PCA 2D' style='max-width:100%;border-radius:10px;border:1px solid #dbe7f1;'></div>"
        f"<div style='margin-top:12px;'><strong>Reduccion de dimensionalidad (PCA):</strong>{pca_df.to_html(index=False, classes='table', float_format='{:,.2f}'.format)}</div>"
    )
    return result


def build_child_case_study(df):
    supervised = _build_supervised_case_study(df)
    unsupervised = _build_unsupervised_case_study(df)
    return {**supervised, **unsupervised}


@lru_cache(maxsize=1)
def build_child_case_study_cached():
    artifact = _load_artifact(CASE_STUDY_ARTIFACT)
    if artifact is not None:
        return artifact
    return {
        'summary_html': '<div>No se encontró el artefacto del caso de estudio. Ejecuta train_model.py para generarlo una vez.</div>',
        'best_model_html': '<div>No disponible.</div>',
        'supervised_html': '<div>No disponible.</div>',
        'factor_table_html': '<div>No disponible.</div>',
        'best_model_name': 'No disponible',
        'best_precision': 0.0,
        'best_recall': 0.0,
        'best_f1': 0.0,
        'best_threshold': 0.5,
        'best_confusion_b64': '',
        'unsupervised_summary_html': '<div>No disponible.</div>',
        'unsupervised_html': '<div>No disponible.</div>',
    }


def train_dashboard_artifacts():
    df = load_dataframe()
    mortality_result = _compute_mortality_model(df)
    case_study_result = build_child_case_study(df)

    _save_artifact(MORTALITY_ARTIFACT, mortality_result)
    _save_artifact(CASE_STUDY_ARTIFACT, case_study_result)

    build_mortality_model_cached.cache_clear()
    build_child_case_study_cached.cache_clear()

    return {
        'mortality_artifact': str(MORTALITY_ARTIFACT),
        'case_study_artifact': str(CASE_STUDY_ARTIFACT),
    }


def normalize_string(series):
    return series.astype(str).str.upper().str.strip()


def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return data


def apply_exact_filter(df, field_name, value):
    if value and field_name in df.columns:
        target = str(value).strip().upper()
        mask = normalize_string(df[field_name]) == target
        return df[mask]
    return df


def apply_filters(df, min_age, max_age, **yes_no_filters):
    filtered = df.copy()
    if 'EDAD' in filtered.columns and (min_age is not None or max_age is not None):
        if min_age is not None:
            filtered = filtered[filtered['EDAD'] >= min_age]
        if max_age is not None:
            filtered = filtered[filtered['EDAD'] <= max_age]

    for field_name, selected in yes_no_filters.items():
        filtered = apply_yes_no_filter(filtered, field_name.upper(), selected)

    return filtered


def build_stats(df):
    stats = {'Registros mostrados': int(len(df))}
    if 'EDAD' in df.columns:
        ages = df['EDAD'].dropna()
        if not ages.empty:
            stats.update({
                'Edad mínima': float(ages.min()),
                'Edad máxima': float(ages.max()),
                'Edad media': float(ages.mean()),
                'Edad mediana': float(ages.median()),
            })
    death_col, death_mask = detect_death_mask(df)
    if death_mask is not None:
        stats['Fallecidos'] = int(death_mask.sum())
        stats['Sobrevivientes'] = int(len(df) - death_mask.sum())
    return stats


def build_html_blocks(df):
    blocks = {}
    sns.set_theme(style='whitegrid')

    # numeric summary
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if numeric_cols:
        resumen = df[numeric_cols].describe().transpose()
        blocks['resumen_html'] = resumen.to_html(classes='table', float_format='{:,.2f}'.format)
    else:
        blocks['resumen_html'] = '<div>No hay columnas numéricas</div>'

    # age distribution table
    if 'EDAD' in df.columns:
        bins = [0, 10, 17, 29, 39, 49, 59, 69, 79, 200]
        labels = ['0-10', '11-17', '18-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80+']
        groups = pd.cut(df['EDAD'].dropna(), bins=bins, labels=labels, include_lowest=True, right=True)
        counts = groups.value_counts().reindex(labels).fillna(0).astype(int)
        blocks['age_counts_html'] = counts.to_frame('Casos').to_html(classes='table')

        # Age histogram
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df['EDAD'].dropna(), bins=30, kde=True, color='#2563eb', edgecolor='white', alpha=0.75, ax=ax)
        ax.set_title('Histograma de edad')
        ax.set_xlabel('Edad')
        ax.set_ylabel('Casos')
        blocks['plot_age_histogram'] = fig_to_base64(fig)

        # Age boxplot
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=df['EDAD'].dropna(), color='#10b981', fliersize=4, ax=ax)
        ax.set_title('Boxplot de edad')
        ax.set_xlabel('Edad')
        blocks['plot_age_boxplot'] = fig_to_base64(fig)

        # Age group distribution
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette('Blues_r', len(counts)))
        for i, v in enumerate(counts.values):
            ax.text(i, v + max(counts.values) * 0.01 if max(counts.values) > 0 else 0.5, f'{v:,}', ha='center', fontsize=8)
        ax.set_title('Distribución por grupo de edad')
        ax.set_xlabel('Grupo de edad')
        ax.set_ylabel('Casos')
        blocks['plot_age_groups'] = fig_to_base64(fig)

        # Age percentiles
        percs = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]
        quantiles = [p / 100 for p in percs]
        values = df['EDAD'].dropna().quantile(quantiles).tolist()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([str(p) for p in percs], values, color=sns.color_palette('coolwarm', len(values)))
        for i, v in enumerate(values):
            ax.text(i, v + max(values) * 0.01 if max(values) > 0 else 0.5, f'{int(v)}', ha='center', fontsize=8)
        ax.set_title('Percentiles de edad')
        ax.set_ylabel('Edad')
        ax.set_xlabel('Percentil')
        blocks['plot_age_percentiles'] = fig_to_base64(fig)
    else:
        blocks['age_counts_html'] = '<div>No hay columna EDAD</div>'
        blocks['plot_age_histogram'] = ''
        blocks['plot_age_boxplot'] = ''
        blocks['plot_age_groups'] = ''
        blocks['plot_age_percentiles'] = ''

    # death summary
    death_col, death_mask = detect_death_mask(df)
    if death_mask is not None:
        died = int(death_mask.sum())
        survived = int(len(df) - died)
        dd = pd.DataFrame({'Metric': ['Fallecidos', 'Sobrevivientes'], 'Casos': [died, survived]})
        blocks['death_html'] = dd.to_html(index=False, classes='table')

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(['Fallecidos', 'Sobrevivientes'], [died, survived], color=['#ef4444', '#14b8a6'])
        for i, v in enumerate([died, survived]):
            ax.text(i, v + max([died, survived]) * 0.02 if max([died, survived]) > 0 else 0.5, f'{v:,}', ha='center', fontsize=10)
        ax.set_title('Muertes vs sobrevivientes')
        ax.set_ylabel('Casos')
        blocks['plot_death'] = fig_to_base64(fig)
    else:
        blocks['death_html'] = '<div>No hay información de defunciones</div>'
        blocks['plot_death'] = ''

    # mortality model predictions
    model_result = build_mortality_model_cached()
    if model_result['ready'] and model_result['model'] is not None:
        model = model_result['model']
        feature_cols = model_result.get('available_features', [])
        model_df = df.copy()
        prediction_source = model_df[feature_cols].copy()
        if 'EDAD' in prediction_source.columns:
            prediction_source['EDAD'] = pd.to_numeric(prediction_source['EDAD'], errors='coerce')
        for col in prediction_source.columns:
            if col != 'EDAD':
                prediction_source[col] = prediction_source[col].astype(object)
        prediction_df = prediction_source.copy()
        prediction_df['prob_mortalidad'] = model.predict_proba(prediction_source)[:, 1]
        prediction_df['riesgo'] = np.where(prediction_df['prob_mortalidad'] >= 0.5, 'Alto', 'Bajo')
        top_risk = prediction_df.sort_values('prob_mortalidad', ascending=False).head(10).copy()
        keep_cols = [c for c in ['EDAD', 'SEXO', 'TIPO_PACIENTE', 'DIABETES', 'HIPERTENSION', 'OBESIDAD', 'NEUMONIA', 'prob_mortalidad', 'riesgo'] if c in top_risk.columns]
        blocks['model_metrics_html'] = model_result['metrics_html']
        blocks['model_report_html'] = model_result['report_html']
        blocks['model_confusion_b64'] = model_result['confusion_b64']
        blocks['feature_importance_html'] = model_result['feature_importance_html']
        blocks['high_risk_html'] = top_risk[keep_cols].to_html(index=False, classes='table', float_format='{:,.4f}'.format)
    else:
        blocks['model_metrics_html'] = '<div>No se pudo entrenar el modelo.</div>'
        blocks['model_report_html'] = '<div>No disponible</div>'
        blocks['model_confusion_b64'] = ''
        blocks['feature_importance_html'] = '<div>No disponible</div>'
        blocks['high_risk_html'] = '<div>No hay predicciones.</div>'

    # case study 0 to 16 years
    # Este bloque es costoso (entrenamiento + clustering); se calcula una vez y se reutiliza.
    child_study = build_child_case_study_cached()
    blocks['child_summary_html'] = child_study.get('summary_html', '<div>No disponible</div>')
    blocks['child_best_model_html'] = child_study.get('best_model_html', '<div>No disponible</div>')
    blocks['child_supervised_html'] = child_study.get('supervised_html', '<div>No disponible</div>')
    blocks['factor_table_html'] = child_study.get('factor_table_html', '<div>No disponible</div>')
    blocks['child_best_model_name'] = child_study.get('best_model_name', 'No disponible')
    blocks['child_best_precision'] = child_study.get('best_precision', 0.0)
    blocks['child_best_recall'] = child_study.get('best_recall', 0.0)
    blocks['child_best_f1'] = child_study.get('best_f1', 0.0)
    blocks['child_best_threshold'] = child_study.get('best_threshold', 0.5)
    blocks['child_best_confusion_b64'] = child_study.get('best_confusion_b64', '')
    blocks['child_unsupervised_summary_html'] = child_study.get('unsupervised_summary_html', '<div>No disponible</div>')
    blocks['child_unsupervised_html'] = child_study.get('unsupervised_html', '<div>No disponible</div>')

    # sample rows
    blocks['sample_html'] = df.head(10).to_html(classes='table', index=False)
    return blocks


def index(request):
    min_age = request.GET.get('min_age', '').strip()
    max_age = request.GET.get('max_age', '').strip()
    neumonia = request.GET.get('neumonia', '').strip()
    nacionalidad = request.GET.get('nacionalidad', '').strip()
    embarazo = request.GET.get('embarazo', '').strip()
    habla_lengua_indig = request.GET.get('habla_lengua_indig', '').strip()
    indigena = request.GET.get('indigena', '').strip()
    diabetes = request.GET.get('diabetes', '').strip()
    epoc = request.GET.get('epoc', '').strip()
    asma = request.GET.get('asma', '').strip()
    inmusupr = request.GET.get('inmusupr', '').strip()
    hipertension = request.GET.get('hipertension', '').strip()
    otra_com = request.GET.get('otra_com', '').strip()
    cardiovascular = request.GET.get('cardiovascular', '').strip()
    obesidad = request.GET.get('obesidad', '').strip()
    renal_cronica = request.GET.get('renal_cronica', '').strip()
    tabaquismo = request.GET.get('tabaquismo', '').strip()
    otro_caso = request.GET.get('otro_caso', '').strip()

    try:
        df = load_dataframe()
    except Exception as exc:
        return render(request, 'analysis/index.html', {
            'error_message': str(exc),
            'filters': {
                'min_age': min_age,
                'max_age': max_age,
                'neumonia': neumonia,
                'nacionalidad': nacionalidad,
                'embarazo': embarazo,
                'habla_lengua_indig': habla_lengua_indig,
                'indigena': indigena,
                'diabetes': diabetes,
                'epoc': epoc,
                'asma': asma,
                'inmusupr': inmusupr,
                'hipertension': hipertension,
                'otra_com': otra_com,
                'cardiovascular': cardiovascular,
                'obesidad': obesidad,
                'renal_cronica': renal_cronica,
                'tabaquismo': tabaquismo,
                'otro_caso': otro_caso,
            },
        })

    min_age_value = int(min_age) if min_age.isdigit() else None
    max_age_value = int(max_age) if max_age.isdigit() else None

    filtered_df = apply_filters(
        df,
        min_age_value,
        max_age_value,
        NEUMONIA=neumonia,
        NACIONALIDAD=nacionalidad,
        EMBARAZO=embarazo,
        HABLA_LENGUA_INDIG=habla_lengua_indig,
        INDIGENA=indigena,
        DIABETES=diabetes,
        EPOC=epoc,
        ASMA=asma,
        INMUSUPR=inmusupr,
        HIPERTENSION=hipertension,
        OTRA_COM=otra_com,
        CARDIOVASCULAR=cardiovascular,
        OBESIDAD=obesidad,
        RENAL_CRONICA=renal_cronica,
        TABAQUISMO=tabaquismo,
        OTRO_CASO=otro_caso,
    )
    stats = build_stats(filtered_df)
    blocks = build_html_blocks(filtered_df)

    return render(request, 'analysis/index.html', {
        'stats': stats,
        'blocks': blocks,
        'filters': {
            'min_age': min_age,
            'max_age': max_age,
            'neumonia': neumonia,
            'nacionalidad': nacionalidad,
            'embarazo': embarazo,
            'habla_lengua_indig': habla_lengua_indig,
            'indigena': indigena,
            'diabetes': diabetes,
            'epoc': epoc,
            'asma': asma,
            'inmusupr': inmusupr,
            'hipertension': hipertension,
            'otra_com': otra_com,
            'cardiovascular': cardiovascular,
            'obesidad': obesidad,
            'renal_cronica': renal_cronica,
            'tabaquismo': tabaquismo,
            'otro_caso': otro_caso,
        },
    })
    
