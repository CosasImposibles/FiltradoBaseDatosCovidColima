import polars as pl
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns
import base64

# Ruta al CSV original (mantener la tuya)
CSV_PATH = r'D:\UNIVERSIDAD\9no Cuatrimestre\Extraccion de Conocimiento En Base de datos CADD\covid_colima\CovidColima.CovidDiccionarioClean.csv'

# Leer con polars
df = pl.read_csv(CSV_PATH, infer_schema_length=None)

print("=" * 80)
print("PRIMERAS FILAS DEL DATASET")
print("=" * 80)
print(df.head())
print()

print("=" * 80)
print("INFORMACIÓN GENERAL")
print("=" * 80)
print(f"Filas x Columnas: {df.shape}")
print("Esquema:")
print(df.schema)
print()

# Detectar columnas numéricas (basado en tipos de polars)
numeric_cols = [c for c, d in zip(df.columns, df.dtypes) if any(t in str(d).lower() for t in ('int', 'float', 'decimal'))]
print(f"Columnas numéricas: {list(numeric_cols)}")
print()

print("=" * 80)
print("ESTADÍSTICAS DESCRIPTIVAS COMPLETAS")
print("=" * 80)

# Calcular estadísticas con numpy (extrayendo listas desde polars)
max_list = []
min_list = []
mean_list = []
median_list = []
std_list = []
q1_list = []
q3_list = []
iqr_list = []

for c in numeric_cols:
    vals = [x for x in df[c].to_list() if x is not None and str(x).strip() != '']
    if len(vals) > 0:
        arr = np.array(vals, dtype=float)
        max_list.append(np.nanmax(arr))
        min_list.append(np.nanmin(arr))
        mean_list.append(np.nanmean(arr))
        median_list.append(np.nanmedian(arr))
        std_list.append(np.nanstd(arr, ddof=1))
        q1 = np.quantile(arr, 0.25)
        q3 = np.quantile(arr, 0.75)
        q1_list.append(q1)
        q3_list.append(q3)
        iqr_list.append(q3 - q1)
    else:
        max_list.append(np.nan)
        min_list.append(np.nan)
        mean_list.append(np.nan)
        median_list.append(np.nan)
        std_list.append(np.nan)
        q1_list.append(np.nan)
        q3_list.append(np.nan)
        iqr_list.append(np.nan)

# Mostrar resumen descriptivo tipo tabla
estadisticas = pl.DataFrame({
    'variable': numeric_cols,
    'max': max_list,
    'min': min_list,
    'mean': mean_list,
    'median': median_list,
    'std': std_list,
    'q1': q1_list,
    'q3': q3_list,
    'iqr': iqr_list,
})

print(estadisticas)
print()

# Construir resumen con nombres en español (idéntico al original en columnas)
resumen_dict = {
    'Variable': numeric_cols,
    'Máximo': max_list,
    'Mínimo': min_list,
    'Media': mean_list,
    'Mediana': median_list,
    'Desv. Estándar': std_list,
    'Q1': q1_list,
    'Q3': q3_list,
    'IQR': iqr_list,
}

resumen_pl = pl.DataFrame(resumen_dict)
print("=" * 80)
print("RESUMEN COMPLETO DE ESTADÍSTICAS")
print("=" * 80)
print(resumen_pl)
print()

# Guardar resultados en CSV usando polars
resumen_pl.write_csv('estadisticas_covid.csv')
print("✓ Estadísticas guardadas en 'estadisticas_covid.csv'")
print()

# Intentar exportar a Excel si pandas está disponible (comportamiento igual al original)
try:
    import pandas as pd
    resumen_df = pd.DataFrame(resumen_dict)
    resumen_df.to_excel('estadisticas_covid.xlsx', index=False)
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
    # usar una serie de numpy/pandas para plotting
    try:
        import pandas as pd
        ages = pd.Series(df['EDAD'].to_list()).dropna().astype(float)
    except Exception:
        vals = [x for x in df['EDAD'].to_list() if x is not None and str(x).strip() != '']
        ages = np.array(vals, dtype=float)
else:
    ages = np.array([], dtype=float)

sns.set_style('whitegrid')

# Histograma + KDE
fig, ax = plt.subplots(figsize=(6,4))
if getattr(ages, 'size', None) is None:
    # pandas Series
    empty_check = ages.empty
else:
    empty_check = (len(ages) == 0)

if not empty_check:
    if hasattr(ages, 'values'):
        plot_vals = ages.values
        mean_val = ages.mean()
        median_val = ages.median()
        try:
            mode = float(ages.mode().iloc[0]) if not ages.mode().empty else np.nan
        except Exception:
            mode = np.nan
    else:
        plot_vals = ages
        mean_val = float(np.nanmean(plot_vals))
        median_val = float(np.nanmedian(plot_vals))
        mode = np.nan

    sns.histplot(plot_vals, bins=60, kde=True, color='#4c8bf5', ax=ax)
    ax.axvline(mean_val, color='green', linestyle='--', label=f"Media={mean_val:.1f}")
    ax.axvline(median_val, color='red', linestyle='-.', label=f"Mediana={median_val:.0f}")
    ax.axvline(mode, color='orange', linestyle=':', label=f"Moda={mode:.0f}" if not np.isnan(mode) else f"Moda=N/A")
ax.set_xlabel('Edad (años)')
ax.set_ylabel('Frecuencia')
ax.legend(loc='upper right', fontsize='small')
hist_b64 = fig_to_base64(fig)
plt.close(fig)

# Boxplot
fig, ax = plt.subplots(figsize=(4,4))
if not empty_check:
    sns.boxplot(x=plot_vals, color='#76c7c0', ax=ax)
ax.set_yticks([])
ax.set_xlabel('Edad (años)')
box_b64 = fig_to_base64(fig)
plt.close(fig)

# Percentiles
percs = [10,20,30,40,50,60,70,80,90,95,99]
if not empty_check:
    vals = np.quantile(plot_vals, [p/100 for p in percs])
else:
    vals = np.array([0]*len(percs))
fig, ax = plt.subplots(figsize=(4,3.5))
ax.bar([str(p) for p in percs], vals, color='#ffa600')
ax.set_xlabel('Percentil')
ax.set_ylabel('Edad (años)')
ax.set_title('Percentiles de Edad')
for i,v in enumerate(vals):
    ax.text(i, v + 0.5, f"{int(v)}" if not np.isnan(v) else "0", ha='center', fontsize=8)
perc_b64 = fig_to_base64(fig)
plt.close(fig)

# Diagrama de cuartiles (esquemático)
q1 = float(np.quantile(plot_vals, 0.25)) if not empty_check else 0
q2 = float(np.quantile(plot_vals, 0.5)) if not empty_check else 0
q3 = float(np.quantile(plot_vals, 0.75)) if not empty_check else 0
vmin = float(np.min(plot_vals)) if not empty_check else 0
vmax = float(np.max(plot_vals)) if not empty_check else 0
fig, ax = plt.subplots(figsize=(6,2.5))
ax.hlines(1, vmin, vmax, color='#e0e0e0', linewidth=18)
ax.hlines(1, q1, q3, color='#f4a261', linewidth=22)
ax.plot([vmin, q1, q2, q3, vmax], [1,1,1,1,1], 'o', color='k')
ax.text(q1, 1.12, f"Q1={int(q1)}", ha='center', color='#2a9d8f')
ax.text(q2, 1.12, f"Q2/Med={int(q2)}", ha='center', color='#e76f51')
ax.text(q3, 1.12, f"Q3={int(q3)}", ha='center', color='#264653')
ax.set_yticks([])
ax.set_xlabel('Edad (años)')
ax.set_xlim(max(vmin-2,0), vmax+2)
quart_b64 = fig_to_base64(fig)
plt.close(fig)

# Distribución por grupo de edad
bins = [0,10,17,29,39,49,59,69,79,200]
labels = ['0-10','11-17','18-29','30-39','40-49','50-59','60-69','70-79','80+']
if not empty_check:
    try:
        import pandas as pd
        groups = pd.cut(pd.Series(plot_vals), bins=bins, labels=labels, right=True, include_lowest=True)
        counts = groups.value_counts().reindex(labels).fillna(0)
    except Exception:
        # fallback con numpy
        counts = np.zeros(len(labels), dtype=int)
        for v in plot_vals:
            for i in range(len(bins)-1):
                if bins[i] <= v <= bins[i+1]:
                    counts[i] += 1
                    break
else:
    counts = np.zeros(len(labels), dtype=int)

fig, ax = plt.subplots(figsize=(5,3.5))
ax.bar(labels, counts, color=plt.cm.Blues(np.linspace(0.4,1,len(labels))))
for i,v in enumerate(counts):
    ax.text(i, v + max(counts)*0.01 if max(counts)>0 else 0, f"{int(v):,}", ha='center', fontsize=8)
ax.set_ylabel('Casos')
ax.set_title('Distribución por Grupo de Edad')
group_b64 = fig_to_base64(fig)
plt.close(fig)

# --- CÁLCULO DE MUERTES / SUPERVIVIENTES ---
def detect_death_mask_pl(df_pl):
    death_col = None
    for c in df_pl.columns:
        uc = c.upper()
        if 'FALLEC' in uc or 'FECHA_DEF' in uc or uc == 'DEF' or 'MUER' in uc:
            death_col = c
            break
    if death_col is None:
        return None, None

    s = df_pl[death_col].to_list()
    # determinar si es fecha o booleano textual
    if 'FECHA' in death_col.upper() or 'FECHA_DEF' in death_col.upper():
        death_mask = [ (x is not None) and (str(x).strip() != '') and (str(x).strip() != '0000-00-00') for x in s ]
    else:
        death_mask = [ str(x).upper().strip() in ['SI','SÍ','YES','Y','TRUE','1'] if x is not None else False for x in s ]

    return death_col, np.array(death_mask, dtype=bool)

death_col, death_mask = detect_death_mask_pl(df)
if death_mask is None:
    died_count = 0
    surv_count = 0
    status_series = None
else:
    died_count = int(death_mask.sum())
    surv_count = int(len(death_mask) - died_count)
    # construir lista de estados
    status_series = ['Fallecido' if dm else 'Sobreviviente' for dm in death_mask]

# Conteo de menores a 1 año
if 'EDAD' in df.columns:
    edad_list = df['EDAD'].to_list()
    infants_mask = [ (x is not None) and (str(x).strip() != '') and (float(x) < 1) for x in edad_list if x is not None ]
    infants_total = int(sum(1 for x in edad_list if x is not None and str(x).strip() != '' and float(x) < 1))
    if death_mask is None:
        infants_died = 0
        infants_surv = infants_total
    else:
        infants_died = int(sum(1 for i,x in enumerate(edad_list) if x is not None and str(x).strip() != '' and float(x) < 1 and death_mask[i]))
        infants_surv = int(infants_total - infants_died)
else:
    infants_total = infants_died = infants_surv = 0

# Gráfica: muertes vs sobrevivientes (barra)
fig, ax = plt.subplots(figsize=(4,3))
if death_mask is None:
    ax.text(0.5,0.5,'Sin información de defunciones', ha='center')
    counts_dm = [0,0]
else:
    counts_dm = [died_count, surv_count]
    ax.bar(['Fallecidos','Sobrevivientes'], counts_dm, color=['#d9534f','#5cb85c'])
    for i,v in enumerate(counts_dm):
        ax.text(i, v + max(counts_dm)*0.01 if max(counts_dm)>0 else 0.1, f"{v:,}", ha='center')
ax.set_title('Muertes vs Supervivientes')
death_b64 = fig_to_base64(fig)
plt.close(fig)

# Boxplot: edad por estado (Fallecido / Sobreviviente)
box_by_status_b64 = ''
if 'EDAD' in df.columns and status_series is not None:
    # construir DataFrame pequeño para plotting con pandas si está disponible
    try:
        import pandas as pd
        df_box = pd.DataFrame({'EDAD': df['EDAD'].to_list(), 'ESTADO': status_series})
        df_box = df_box[df_box['EDAD'].notna()]
        if not df_box.empty and df_box['ESTADO'].nunique() > 0:
            fig, ax = plt.subplots(figsize=(6,4))
            sns.boxplot(x='ESTADO', y='EDAD', data=df_box, palette={'Fallecido':'#ff6b6b','Sobreviviente':'#4c8bf5','Desconocido':'#cfcfcf'}, ax=ax)
            ax.set_title('Diagrama de bigotes: Edad por Estado')
            box_by_status_b64 = fig_to_base64(fig)
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(6,4))
            ax.text(0.5,0.5,'No hay edades suficientes para boxplot', ha='center')
            box_by_status_b64 = fig_to_base64(fig)
            plt.close(fig)
    except Exception:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.text(0.5,0.5,'No se puede generar boxplot (falta pandas)', ha='center')
        box_by_status_b64 = fig_to_base64(fig)
        plt.close(fig)

# Construir HTML con imágenes embebidas (idéntico al original)
import datetime
now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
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
        <div class="info">Total de registros: <strong>{df.height:,}</strong> | Generado: {now_str}</div>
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

for i, var in enumerate(resumen_dict['Variable']):
    html_content += f"""
                        <tr>
                            <td class="metric-name">{var}</td>
                            <td class="number">{resumen_dict['Máximo'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Mínimo'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Media'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Mediana'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Desv. Estándar'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Q1'][i]:.2f}</td>
                            <td class="number">{resumen_dict['Q3'][i]:.2f}</td>
                            <td class="number">{resumen_dict['IQR'][i]:.2f}</td>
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
        </div>

        <div class="footer">Antar Haua</div>
    </div>
</body>
</html>
"""

with open('estadisticas_covid.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("✓ Reporte HTML guardado en 'estadisticas_covid.html' con gráficas embebidas")
print()
print("=" * 80)
print("ARCHIVOS GENERADOS:")
print("=" * 80)
print("📄 estadisticas_covid.csv     - Formato CSV")
print("📊 estadisticas_covid.xlsx    - Formato Excel (recomendado)")
print("🌐 estadisticas_covid.html    - Reporte HTML con gráficas embebidas")
print("=" * 80)
