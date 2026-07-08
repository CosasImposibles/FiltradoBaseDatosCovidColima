import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import base64
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

# Ruta al CSV original (mantener la tuya)
df = pd.read_csv(r'D:\UNIVERSIDAD\9no Cuatrimestre\Extraccion de Conocimiento En Base de datos CADD\covid_colima\CovidColima.CovidDiccionarioClean.csv', low_memory=False)
OUTPUT_DIR = Path(__file__).resolve().parent

print("=" * 80)
print("PRIMERAS FILAS DEL DATASET")
print("=" * 80)
print(df.head())
print()

print("=" * 80)
print("INFORMACIÓN GENERAL")
print("=" * 80)
print(df.info())
print()

columnas_numericas = df.select_dtypes(include=[np.number]).columns
print(f"Columnas numéricas: {list(columnas_numericas)}")
print()

print("=" * 80)
print("ESTADÍSTICAS DESCRIPTIVAS COMPLETAS")
print("=" * 80)
estadisticas = df[columnas_numericas].describe()
print(estadisticas)
print()

# Resumen completo
print("=" * 80)
print("RESUMEN COMPLETO DE ESTADÍSTICAS")
print("=" * 80)
resumen = pd.DataFrame({
    'Máximo': df[columnas_numericas].max(),
    'Mínimo': df[columnas_numericas].min(),
    'Media': df[columnas_numericas].mean(),
    'Mediana': df[columnas_numericas].median(),
    'Desv. Estándar': df[columnas_numericas].std(),
    'Q1': df[columnas_numericas].quantile(0.25),
    'Q3': df[columnas_numericas].quantile(0.75),
    'IQR': df[columnas_numericas].quantile(0.75) - df[columnas_numericas].quantile(0.25),
})
print(resumen)
print()

# Guardar resultados
resumen.to_csv(OUTPUT_DIR / 'estadisticas_covid.csv')
print("✓ Estadísticas guardadas en 'estadisticas_covid.csv'")
print()
try:
    resumen.to_excel(OUTPUT_DIR / 'estadisticas_covid.xlsx')
    print("✓ Estadísticas guardadas en 'estadisticas_covid.xlsx' (RECOMENDADO)")
except Exception as e:
    print(f"⚠ No se pudo crear Excel: {e}")
print()

# Helper para convertir figuras a base64
def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return data

# --- Generar gráficas para la variable EDAD ---
if 'EDAD' in df.columns:
    ages = df['EDAD'].dropna()
else:
    ages = pd.Series(dtype=float)

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 120, 'axes.titleweight': 'bold', 'axes.labelsize': 11, 'axes.titlesize': 13, 'legend.fontsize': 10})

# Histograma + KDE
fig, ax = plt.subplots(figsize=(8,4.5))
if not ages.empty:
    sns.histplot(ages, bins=30, kde=True, color='#4c8bf5', edgecolor='white', alpha=0.75, ax=ax)
    mean_age = ages.mean()
    median_age = ages.median()
    mode_age = ages.mode().iloc[0] if not ages.mode().empty else np.nan
    ax.axvline(mean_age, color='#2a9d8f', linestyle='--', linewidth=2, label=f"Media={mean_age:.1f}")
    ax.axvline(median_age, color='#d62828', linestyle='-.', linewidth=2, label=f"Mediana={median_age:.0f}")
    if not np.isnan(mode_age):
        ax.axvline(mode_age, color='#f4a261', linestyle=':', linewidth=2, label=f"Moda={mode_age:.0f}")
    ax.legend(loc='upper right', frameon=True)
else:
    ax.text(0.5, 0.5, 'No hay datos de edad disponibles', ha='center', va='center', fontsize=12, color='#556')
ax.set_title('Distribución de Edad')
ax.set_xlabel('Edad (años)')
ax.set_ylabel('Frecuencia')
ax.grid(alpha=0.3, axis='y')
fig.tight_layout()
hist_b64 = fig_to_base64(fig)
plt.close(fig)

# Boxplot
fig, ax = plt.subplots(figsize=(6,4))
if not ages.empty:
    sns.boxplot(x=ages, color='#76c7c0', fliersize=4, width=0.5, ax=ax)
    ax.set_xlabel('Edad (años)')
    ax.set_title('Boxplot de Edad')
else:
    ax.text(0.5, 0.5, 'No hay datos de edad para mostrar', ha='center', va='center', fontsize=12, color='#556')
ax.set_yticks([])
ax.grid(axis='x', alpha=0.25)
fig.tight_layout()
box_b64 = fig_to_base64(fig)
plt.close(fig)

# Percentiles
percs = [10,20,30,40,50,60,70,80,90,95,99]
quantiles = [p/100 for p in percs]
vals = ages.quantile(quantiles) if not ages.empty else pd.Series([0]*len(percs), index=quantiles)
fig, ax = plt.subplots(figsize=(6,3.5))
sns.barplot(x=[str(p) for p in percs], y=vals.values, palette='crest', ax=ax)
for i, v in enumerate(vals):
    ax.text(i, v + max(vals)*0.01 if max(vals) > 0 else 0.5, f"{int(v)}" if not np.isnan(v) else "0", ha='center', fontsize=8)
ax.set_title('Percentiles de Edad')
ax.set_xlabel('Percentil')
ax.set_ylabel('Edad (años)')
ax.grid(axis='y', alpha=0.2)
fig.tight_layout()
perc_b64 = fig_to_base64(fig)
plt.close(fig)

# Diagrama de cuartiles (esquemático)
q1 = ages.quantile(0.25) if not ages.empty else 0
q2 = ages.quantile(0.5) if not ages.empty else 0
q3 = ages.quantile(0.75) if not ages.empty else 0
vmin = ages.min() if not ages.empty else 0
vmax = ages.max() if not ages.empty else 0
fig, ax = plt.subplots(figsize=(8,2.5))
ax.hlines(1, vmin, vmax, color='#e0e0e0', linewidth=16)
ax.hlines(1, q1, q3, color='#f4a261', linewidth=20)
ax.plot([vmin, q1, q2, q3, vmax], [1,1,1,1,1], 'o', color='#264653', markersize=7)
if not ages.empty:
    ax.text(q1, 1.12, f"Q1={int(q1)}", ha='center', color='#2a9d8f')
    ax.text(q2, 1.12, f"Q2/Med={int(q2)}", ha='center', color='#d62828')
    ax.text(q3, 1.12, f"Q3={int(q3)}", ha='center', color='#264653')
else:
    ax.text(0.5, 1.12, 'Sin datos de edad', ha='center', color='#556')
ax.set_yticks([])
ax.set_xlabel('Edad (años)')
ax.set_xlim(max(vmin - 2, 0), vmax + 2)
ax.set_title('Esquema de Cuartiles de Edad')
ax.grid(False)
fig.tight_layout()
quart_b64 = fig_to_base64(fig)
plt.close(fig)

# Distribución por grupo de edad
bins = [0,10,17,29,39,49,59,69,79,200]
labels = ['0-10','11-17','18-29','30-39','40-49','50-59','60-69','70-79','80+']
groups = pd.cut(ages, bins=bins, labels=labels, right=True, include_lowest=True)
counts = groups.value_counts().reindex(labels).fillna(0)
fig, ax = plt.subplots(figsize=(8,4))
sns.barplot(x=counts.index, y=counts.values, palette='Blues_r', ax=ax)
for i, v in enumerate(counts):
    ax.text(i, v + max(counts)*0.01 if max(counts) > 0 else 0.5, f"{int(v):,}", ha='center', fontsize=8)
ax.set_ylabel('Casos')
ax.set_xlabel('Grupo de Edad')
ax.set_title('Distribución por Grupo de Edad')
ax.grid(axis='y', alpha=0.2)
fig.tight_layout()
group_b64 = fig_to_base64(fig)
plt.close(fig)

# --- CÁLCULO DE MUERTES / SUPERVIVIENTES ---
def detect_death_mask(df):
    # Buscar columna relacionada con defunción
    death_col = None
    for c in df.columns:
        uc = c.upper()
        if 'FALLEC' in uc or 'FECHA_DEF' in uc or uc == 'DEF' or 'MUER' in uc:
            death_col = c
            break
    if death_col is None:
        return None, None

    s = df[death_col]
    if 'FECHA' in death_col.upper() or 'FECHA_DEF' in death_col.upper():
        death_mask = s.notna() & (s.astype(str).str.strip().replace('0000-00-00','') != '')
    else:
        s_str = s.astype(str).str.upper().str.strip()
        death_mask = s_str.isin(['SI', 'SÍ', 'YES', 'Y', 'TRUE', '1'])

    return death_col, death_mask


def build_mortality_model(df, death_mask):
    result = {
        'ready': False,
        'metrics_html': '<div>No se pudo entrenar el modelo de mortalidad.</div>',
        'confusion_b64': '',
        'feature_importance_html': '<div>No hay importancia de variables disponible.</div>',
        'high_risk_html': '<div>No hay predicciones disponibles.</div>',
        'predictions_df': pd.DataFrame(),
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
        X[col] = X[col].where(X[col].notna(), np.nan)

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
    fig.tight_layout()
    confusion_b64 = fig_to_base64(fig)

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
        feature_importance_html = top_importance[['Variable', 'Coeficiente', 'Dirección']].to_html(index=False, classes='table', float_format='{:,.4f}'.format)
    else:
        feature_importance_html = '<div>No se pudo calcular la importancia de variables.</div>'

    prediction_df = X.copy()
    prediction_df['prob_mortalidad'] = model.predict_proba(X)[:, 1]
    prediction_df['riesgo'] = np.where(prediction_df['prob_mortalidad'] >= 0.5, 'Alto', 'Bajo')
    if 'EDAD' in prediction_df.columns:
        prediction_df['EDAD'] = pd.to_numeric(prediction_df['EDAD'], errors='coerce')
    top_risk = prediction_df.sort_values('prob_mortalidad', ascending=False).head(10).copy()
    keep_cols = [c for c in ['EDAD', 'SEXO', 'TIPO_PACIENTE', 'DIABETES', 'HIPERTENSION', 'OBESIDAD', 'NEUMONIA', 'prob_mortalidad', 'riesgo'] if c in top_risk.columns]
    high_risk_html = top_risk[keep_cols].to_html(index=False, classes='table', float_format='{:,.4f}'.format)

    try:
        joblib.dump(model, OUTPUT_DIR / 'modelo_mortalidad_covid.joblib')
    except Exception:
        pass

    try:
        prediction_df.to_csv(OUTPUT_DIR / 'predicciones_mortalidad.csv', index=False)
    except Exception:
        pass

    result.update({
        'ready': True,
        'metrics_html': metrics_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
        'confusion_b64': confusion_b64,
        'feature_importance_html': feature_importance_html,
        'high_risk_html': high_risk_html,
        'predictions_df': prediction_df,
        'report_html': report_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
    })
    return result


def build_minor_supervised_models(df, death_mask):
    result = {
        'metrics_html': '<div>No se pudo entrenar modelos para el grupo 0-16.</div>',
        'summary_html': '<div>No hay resumen disponible.</div>',
        'best_model_name': 'N/A',
        'best_model_confusion_b64': '',
    }

    if death_mask is None or 'EDAD' not in df.columns or len(df) == 0:
        result['summary_html'] = '<div>No hay datos de edad o defunción para construir el caso 0-16.</div>'
        return result

    edad = pd.to_numeric(df['EDAD'], errors='coerce')
    mask_minor = edad.between(0, 16, inclusive='both')
    if int(mask_minor.sum()) < 40:
        result['summary_html'] = '<div>Hay pocos registros de 0 a 16 años para entrenar modelos de forma confiable.</div>'
        return result

    df_minor = df.loc[mask_minor].copy()
    y = death_mask.loc[mask_minor].astype(int)
    if y.nunique() < 2 or y.sum() < 5 or (len(y) - y.sum()) < 5:
        result['summary_html'] = '<div>No hay suficientes clases en 0-16 (fallecido/sobreviviente) para entrenar y evaluar.</div>'
        return result

    feature_candidates = [
        'EDAD', 'SEXO', 'ORIGEN', 'SECTOR', 'ENTIDAD_RES', 'TIPO_PACIENTE',
        'NEUMONIA', 'DIABETES', 'EPOC', 'ASMA', 'INMUSUPR', 'HIPERTENSION',
        'OTRA_COM', 'CARDIOVASCULAR', 'OBESIDAD', 'RENAL_CRONICA', 'TABAQUISMO',
        'EMBARAZO', 'INDIGENA', 'HABLA_LENGUA_INDIG', 'MIGRANTE', 'NACIONALIDAD'
    ]
    available_features = [c for c in feature_candidates if c in df_minor.columns]
    if not available_features:
        result['summary_html'] = '<div>No hay variables disponibles para construir el caso supervisado 0-16.</div>'
        return result

    X = df_minor[available_features].copy()
    if 'EDAD' in X.columns:
        X['EDAD'] = pd.to_numeric(X['EDAD'], errors='coerce')

    categorical_features = [c for c in available_features if c != 'EDAD']
    numeric_features = ['EDAD'] if 'EDAD' in available_features else []

    for col in categorical_features:
        X[col] = X[col].astype(object)
        X[col] = X[col].where(X[col].notna(), np.nan)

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

    model_configs = {
        'KNN': {
            'estimator': KNeighborsClassifier(),
            'params': {
                'classifier__n_neighbors': [3, 5, 7, 11],
                'classifier__weights': ['uniform', 'distance'],
                'classifier__metric': ['euclidean', 'manhattan'],
            },
        },
        'SVM': {
            'estimator': SVC(probability=True, class_weight='balanced', random_state=42),
            'params': {
                'classifier__C': [0.5, 1, 2],
                'classifier__kernel': ['linear', 'rbf'],
                'classifier__gamma': ['scale', 'auto'],
            },
        },
        'Red Neuronal': {
            'estimator': MLPClassifier(max_iter=800, random_state=42),
            'params': {
                'classifier__hidden_layer_sizes': [(32,), (64,), (64, 32)],
                'classifier__activation': ['relu', 'tanh'],
                'classifier__alpha': [0.0001, 0.001, 0.01],
            },
        },
    }

    model_rows = []
    best_model = None
    best_name = None
    best_f1 = -1

    for model_name, conf in model_configs.items():
        pipe = Pipeline([
            ('preprocess', preprocessor),
            ('classifier', conf['estimator']),
        ])

        search = GridSearchCV(
            estimator=pipe,
            param_grid=conf['params'],
            scoring='f1',
            cv=3,
            n_jobs=-1,
            refit=True,
        )

        search.fit(X_train, y_train)
        tuned_model = search.best_estimator_
        y_pred = tuned_model.predict(X_test)
        y_prob = tuned_model.predict_proba(X_test)[:, 1]

        row = {
            'Modelo': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1': f1_score(y_test, y_pred, zero_division=0),
            'ROC AUC': roc_auc_score(y_test, y_prob),
            'Mejores hiperparámetros': str(search.best_params_),
        }
        model_rows.append(row)

        if row['F1'] > best_f1:
            best_f1 = row['F1']
            best_model = tuned_model
            best_name = model_name

    if not model_rows or best_model is None:
        result['summary_html'] = '<div>No fue posible entrenar modelos para 0-16.</div>'
        return result

    metrics_df = pd.DataFrame(model_rows).sort_values('F1', ascending=False).reset_index(drop=True)

    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Oranges',
        cbar=False,
        xticklabels=['No fallecido', 'Fallecido'],
        yticklabels=['No fallecido', 'Fallecido'],
        ax=ax,
    )
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_title(f'Matriz de confusión ({best_name}) · 0-16 años')
    fig.tight_layout()
    confusion_b64 = fig_to_base64(fig)
    plt.close(fig)

    summary_df = pd.DataFrame([
        {'Indicador': 'Registros 0-16', 'Valor': int(mask_minor.sum())},
        {'Indicador': 'Fallecidos 0-16', 'Valor': int(y.sum())},
        {'Indicador': 'Sobrevivientes 0-16', 'Valor': int(len(y) - y.sum())},
        {'Indicador': 'Mejor modelo', 'Valor': best_name},
        {'Indicador': 'F1 mejor modelo', 'Valor': round(best_f1, 4)},
    ])

    result.update({
        'metrics_html': metrics_df.to_html(index=False, classes='table', float_format='{:,.4f}'.format),
        'summary_html': summary_df.to_html(index=False, classes='table'),
        'best_model_name': best_name,
        'best_model_confusion_b64': confusion_b64,
    })
    return result

death_col, death_mask = detect_death_mask(df)
if death_mask is None:
    died_count = 0
    surv_count = 0
    mortality_rate = 0.0
    status_series = pd.Series(['Desconocido'] * len(df), index=df.index)
else:
    died_count = int(death_mask.sum())
    surv_count = int(len(df) - died_count)
    mortality_rate = (died_count / len(df) * 100) if len(df) > 0 else 0.0
    status_series = pd.Series(np.where(death_mask, 'Fallecido', 'Sobreviviente'), index=df.index)

model_result = build_mortality_model(df, death_mask)
model_metrics_html = model_result['metrics_html']
confusion_b64 = model_result['confusion_b64']
feature_importance_html = model_result['feature_importance_html']
high_risk_html = model_result['high_risk_html']
model_report_html = model_result.get('report_html', '<div>No disponible</div>')

minor_result = build_minor_supervised_models(df, death_mask)
minor_metrics_html = minor_result['metrics_html']
minor_summary_html = minor_result['summary_html']
minor_confusion_b64 = minor_result['best_model_confusion_b64']
if not minor_confusion_b64:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.text(0.5, 0.5, 'No hay datos suficientes para matriz de confusión 0-16', ha='center', va='center', fontsize=11, color='#556')
    ax.set_axis_off()
    fig.tight_layout()
    minor_confusion_b64 = fig_to_base64(fig)
    plt.close(fig)

# Conteo de menores a 1 año
if 'EDAD' in df.columns:
    infants_mask = df['EDAD'].notna() & (df['EDAD'] < 1)
    infants_total = int(infants_mask.sum())
    if death_mask is None:
        infants_died = 0
        infants_surv = infants_total
    else:
        infants_died = int((infants_mask & death_mask).sum())
        infants_surv = int(infants_total - infants_died)
else:
    infants_total = infants_died = infants_surv = 0

# Gráfica: muertes vs sobrevivientes (barra)
fig, ax = plt.subplots(figsize=(6,4))
if death_mask is None:
    ax.text(0.5, 0.5, 'Sin información de defunciones', ha='center', va='center', fontsize=12, color='#556')
    counts = [0, 0]
else:
    counts = [died_count, surv_count]
    sns.barplot(x=['Fallecidos', 'Sobrevivientes'], y=counts, palette=['#d62828', '#2a9d8f'], ax=ax)
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts) * 0.02 if max(counts) > 0 else 0.1, f"{v:,}", ha='center', fontsize=10)
ax.set_title('Muertes vs Supervivientes')
ax.set_ylabel('Casos')
ax.grid(axis='y', alpha=0.2)
fig.tight_layout()
death_b64 = fig_to_base64(fig)
plt.close(fig)

# Boxplot: edad por estado (Fallecido / Sobreviviente)
box_by_status_b64 = ''
if 'EDAD' in df.columns and (status_series.notna().any()):
    df_box = pd.DataFrame({'EDAD': df['EDAD'], 'ESTADO': status_series})
    df_box = df_box[df_box['EDAD'].notna()]
    if not df_box.empty and df_box['ESTADO'].nunique() > 0:
        fig, ax = plt.subplots(figsize=(7,5))
        sns.boxplot(x='ESTADO', y='EDAD', data=df_box, palette={'Fallecido':'#ff6b6b','Sobreviviente':'#4c8bf5','Desconocido':'#cfcfcf'}, fliersize=4, width=0.6, ax=ax)
        ax.set_title('Edad por Estado de Resultado')
        ax.set_xlabel('Estado')
        ax.set_ylabel('Edad (años)')
        ax.grid(axis='y', alpha=0.15)
        fig.tight_layout()
        box_by_status_b64 = fig_to_base64(fig)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(7,5))
        ax.text(0.5, 0.5, 'No hay edades suficientes para boxplot', ha='center', va='center', fontsize=12, color='#556')
        ax.set_axis_off()
        fig.tight_layout()
        box_by_status_b64 = fig_to_base64(fig)
        plt.close(fig)
else:
    fig, ax = plt.subplots(figsize=(7,5))
    ax.text(0.5, 0.5, 'No hay datos de estado o edad disponibles', ha='center', va='center', fontsize=12, color='#556')
    ax.set_axis_off()
    fig.tight_layout()
    box_by_status_b64 = fig_to_base64(fig)
    plt.close(fig)
    

# Construir HTML con imágenes embebidas
html_content = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Análisis Estadístico COVID</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f0f4f8; padding: 24px; min-height: 100vh; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; padding: 26px; border-radius: 12px; box-shadow: 0 12px 36px rgba(20,30,60,0.08); }}
        h1 {{ color: #123; margin-bottom: 6px; text-align: center; font-size: 22px; }}
        .info {{ text-align: center; color: #556; margin-bottom: 18px; font-size: 14px; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr 420px; grid-auto-rows: minmax(220px, auto); gap: 20px; align-items: start; }}
        .plot {{ background: #ffffff; padding: 12px; border-radius: 8px; border: 1px solid #eef3f7; box-shadow: 0 6px 18px rgba(15,20,40,0.03); text-align: center; }}
        .table-wrap {{ background: #ffffff; padding: 12px; border-radius: 8px; border: 1px solid #eef3f7; box-shadow: 0 6px 18px rgba(15,20,40,0.03); max-height: 640px; overflow: auto; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 13px; }}
        th {{ position: sticky; top: 0; background-color: #0b6fbf; color: white; padding: 8px; text-align: left; font-weight: 600; }}
        td {{ padding: 8px; border-bottom: 1px solid #f0f2f5; }}
        .metric-name {{ font-weight: 600; color: #233; }}
        .number {{ text-align: right; font-family: 'Courier New', monospace; color: #233; }}
        .footer {{ text-align: center; margin-top: 16px; color: #889; font-size: 12px; border-top: 1px solid #f1f3f6; padding-top: 12px; }}
        img.plot-img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
        .plot-title {{ font-weight: 700; color: #234; margin-bottom: 8px; font-size: 14px; text-align: left; }}
        @media (max-width: 1000px) {{ .grid {{ grid-template-columns: 1fr; }} .table-wrap {{ order: -1; }} }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Análisis Estadístico COVID</h1>
        <div class="info">Total de registros: <strong>{len(df):,}</strong> | Generado: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        <div class="grid">
            <div class="plot">
                <div class="plot-title">Distribución de Edad (Histograma + KDE)</div>
                <img class="plot-img" src="data:image/png;base64,{hist_b64}" alt="Histograma">
            </div>
            <div class="plot">
                <div class="plot-title">Boxplot · EDAD</div>
                <img class="plot-img" src="data:image/png;base64,{box_b64}" alt="Boxplot">
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Resumen Estadístico</div>
                <table>
                    <thead>
                        <tr>
                            <th>Variable</th>
                            <th class="number">Máx</th>
                            <th class="number">Mín</th>
                            <th class="number">Media</th>
                            <th class="number">Med</th>
                            <th class="number">Desv</th>
                            <th class="number">Q1</th>
                            <th class="number">Q3</th>
                            <th class="number">IQR</th>
                        </tr>
                    </thead>
                    <tbody>
"""

for idx, row in resumen.iterrows():
    html_content += f"""
                        <tr>
                            <td class="metric-name">{idx}</td>
                            <td class="number">{row['Máximo']:.2f}</td>
                            <td class="number">{row['Mínimo']:.2f}</td>
                            <td class="number">{row['Media']:.2f}</td>
                            <td class="number">{row['Mediana']:.2f}</td>
                            <td class="number">{row['Desv. Estándar']:.2f}</td>
                            <td class="number">{row['Q1']:.2f}</td>
                            <td class="number">{row['Q3']:.2f}</td>
                            <td class="number">{row['IQR']:.2f}</td>
                        </tr>
"""

html_content += f"""
                    </tbody>
                </table>
            </div>
            <div class="plot">
                <div class="plot-title">Percentiles de Edad</div>
                <img class="plot-img" src="data:image/png;base64,{perc_b64}" alt="Percentiles">
            </div>
            <div class="plot">
                <div class="plot-title">Cuartiles de Edad (Esquemático)</div>
                <img class="plot-img" src="data:image/png;base64,{quart_b64}" alt="Cuartiles">
            </div>
            <div class="plot">
                <div class="plot-title">Distribución por Grupo de Edad</div>
                <img class="plot-img" src="data:image/png;base64,{group_b64}" alt="Distribución por Grupo">
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Muertes y Menores de 1 año</div>
                <table>
                    <tbody>
                        <tr><td class="metric-name">Total fallecidos</td><td class="number">{died_count:,}</td></tr>
                        <tr><td class="metric-name">Total sobrevivientes</td><td class="number">{surv_count:,}</td></tr>
                        <tr><td class="metric-name">Porcentaje de mortalidad</td><td class="number">{mortality_rate:.2f}%</td></tr>
                        <tr><td class="metric-name">Menores a 1 año (total)</td><td class="number">{infants_total:,}</td></tr>
                        <tr><td class="metric-name">Menores a 1 año (fallecidos)</td><td class="number">{infants_died:,}</td></tr>
                        <tr><td class="metric-name">Menores a 1 año (sobrevivientes)</td><td class="number">{infants_surv:,}</td></tr>
                    </tbody>
                </table>
            </div>
            <div class="plot">
                <div class="plot-title">Muertes vs Supervivientes</div>
                <img class="plot-img" src="data:image/png;base64,{death_b64}" alt="Muertes vs Supervivientes">
            </div>
            <div class="plot">
                <div class="plot-title">Diagrama de bigotes: Edad por Estado</div>
                <img class="plot-img" src="data:image/png;base64,{box_by_status_b64}" alt="Boxplot por Estado">
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Modelo predictivo de mortalidad</div>
                {model_metrics_html}
            </div>
            <div class="plot">
                <div class="plot-title">Matriz de confusión del modelo</div>
                <img class="plot-img" src="data:image/png;base64,{confusion_b64}" alt="Matriz de confusión">
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Reporte de clasificación</div>
                {model_report_html}
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Variables más influyentes</div>
                {feature_importance_html}
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Casos con mayor riesgo estimado</div>
                {high_risk_html}
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Caso de estudio 0-16 años · Resumen</div>
                {minor_summary_html}
            </div>
            <div class="table-wrap">
                <div style="margin-bottom:8px; font-weight:700; color:#234;">Comparación de algoritmos supervisados (KNN, SVM, Red Neuronal)</div>
                {minor_metrics_html}
            </div>
            <div class="plot">
                <div class="plot-title">Mejor modelo para 0-16 años · Matriz de confusión</div>
                <img class="plot-img" src="data:image/png;base64,{minor_confusion_b64}" alt="Matriz de confusión grupo 0 a 16 años">
            </div>
        </div>

        <div class="footer">Antar Haua</div>
    </div>
</body>
</html>
"""

with open(OUTPUT_DIR / 'estadisticas_covid.html', 'w', encoding='utf-8') as f:
    f.write(html_content)
with open(OUTPUT_DIR / 'estadisticas_covid.nuevo', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("✓ Reporte HTML guardado en 'estadisticas_covid.html' con gráficas embebidas")
print("✓ Reporte HTML guardado en 'estadisticas_covid.nuevo' con gráficas embebidas")
print()
print("=" * 80)
print("ARCHIVOS GENERADOS:")
print("=" * 80)
print("📄 estadisticas_covid.csv     - Formato CSV")
print("📊 estadisticas_covid.xlsx    - Formato Excel (recomendado)")
print("🌐 estadisticas_covid.html    - Reporte HTML con gráficas embebidas")
print("🌐 estadisticas_covid.nuevo   - Reporte HTML con extensión nuevo")
print("=" * 80)
#Fin del análisis estadístico y generación de reportes Antar.