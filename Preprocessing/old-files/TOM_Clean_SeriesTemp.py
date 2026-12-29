import pandas as pd
import numpy as np
from scipy.stats import median_abs_deviation, spearmanr
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import os

# ============================================================
# ----------- 1. FUNCIONES AUXILIARES ------------------------
# ============================================================

def porcentaje_missing(x):
    return x.isna().mean() * 100

def porcentaje_mad_outliers(x, threshold=4.0):
    x_clean = x.dropna()
    if len(x_clean) == 0:
        return np.nan
    med = np.median(x_clean)
    mad = median_abs_deviation(x_clean, scale="normal")
    if mad == 0:
        return 0.0
    modified_z = np.abs((x_clean - med) / mad)
    return (modified_z > threshold).mean() * 100


def coeficiente_variacion(x):
    mean = x.mean()
    std = x.std()
    if mean == 0 or np.isnan(mean):
        return np.nan
    return std / mean

# ============================================================
# ----------- 2. FILTRO HAMPEL -------------------------------
# ============================================================

def hampel_filter(series, window_size=6, n_sigmas=3.5):
    """
    Filtro Hampel mejorado:
    - Ventana centrada
    - MAD ajustado
    - Reemplaza valores atípicos por la mediana local
    """
    
    x = series.values
    n = len(x)

    new_x = x.copy()
    outliers = np.zeros(n)

    k = window_size
    t = n_sigmas

    for i in range(n):

        # Ventana centrada
        i0 = max(i - k, 0)
        i1 = min(i + k, n - 1)

        window = x[i0:i1+1]

        median = np.median(window)
        mad = np.median(np.abs(window - median))
        #mad_adj = 1.4826 * mad  # escala consistente con N(0,1)

        if mad == 0:
            continue

        if np.abs(x[i] - median) > t * mad:
            outliers[i] = 1
            new_x[i] = median

    # Regresa mismo formato que tu función original
    return pd.Series(new_x, index=series.index)

# ============================================================
# ----------- 3. APLICAR HAMPEL AUTO POR TIPO ----------------
# ============================================================

def aplicar_hampel_por_variable(df):

    df_corr = df.copy()
    series_numericas = df.select_dtypes(include=[np.number]).columns

    for var in series_numericas:

        s = df_corr[var]

        # Detectar tipo según nombre
        if "VWC" in var:
            df_corr[var] = hampel_filter(s, window_size=2, n_sigmas=4.5)

        elif "EC" in var:
            df_corr[var] = hampel_filter(s, window_size=20, n_sigmas=3.5)

        elif "Temp" in var or "temp" in var:
            df_corr[var] = hampel_filter(s, window_size=40, n_sigmas=3)

        else:
            # No corrección
            df_corr[var] = s

    return df_corr

# ============================================================
# ----------- 3.1 SMOOTHING (ROLLING MEDIAN) -----------------
# ============================================================

def smoothing_rolling(df, threshold=4.0):
    df_corr = df.copy()
    num_vars = df_corr.select_dtypes(include=[np.number]).columns

    for col in num_vars:
        x = df_corr[col]
        med = np.median(x.dropna())
        mad = median_abs_deviation(x.dropna(), scale="normal")

        if mad == 0:
            continue

        modified_z = np.abs((x - med) / mad)
        df_corr.loc[modified_z > threshold, col] = np.nan  # reemplazar atipicos por NaN
    
    return df_corr

# ============================================================
# ----------- 4. RESUMEN DE VARIABLES ------------------------
# ============================================================

def generar_tabla_resumen(df):
    resumen = []
    variables = df.select_dtypes(include=[np.number]).columns

    for var in variables:
        serie = df[var]

        resumen.append({
            "variable": var,
            "missing_%": porcentaje_missing(serie),
            "mad_outliers_%": porcentaje_mad_outliers(serie),
            "std": serie.std(),
            "varianza": serie.var(),
            "coef_var": coeficiente_variacion(serie),
        })

    return pd.DataFrame(resumen)


# ============================================================
# ----------- 5. CORRELACIONES POR ETAPA ---------------------
# ============================================================

def correlaciones_spearman_por_etapa(df):

    variables = df.select_dtypes(include=[np.number]).columns
    etapas = ["Vegetativa", "Floracion", "Cosecha"]

    resultado = []

    for etapa in etapas:

        df_et = df[df["Etapa"] == etapa]

        for i, v1 in enumerate(variables):
            for v2 in variables[i+1:]:

                par = df_et[[v1, v2]].dropna()

                if len(par) < 5:
                    continue

                if par[v1].nunique() < 2 or par[v2].nunique() < 2:
                    continue

                corr, p = spearmanr(par[v1], par[v2])

                if pd.isna(corr):
                    continue

                if abs(corr) >= 0.5:
                    resultado.append({
                        "etapa": etapa,
                        "variable_1": v1,
                        "variable_2": v2,
                        "correlacion_spearman": corr
                    })

    return pd.DataFrame(resultado)

# ============================================================
# ----------- 6. GRAFICOS AUTOMÁTICOS ------------------------
# ============================================================

def generar_graficos(df_original, df_corregido):

    os.makedirs("./Reportes/Graficos", exist_ok=True)

    variables = df_original.select_dtypes(include=[np.number]).columns

    for var in variables:

        fig, axs = plt.subplots(2, 2, figsize=(12, 10))

        # ---- Serie original
        axs[0,0].plot(df_original[var], label="Original")
        axs[0,0].set_title(f"{var} - Serie Original")

        # ---- Serie corregida
        axs[0,1].plot(df_corregido[var], label="Corregida")
        axs[0,1].set_title(f"{var} - Serie Corregida")

        # ---- Boxplot
        axs[1,0].boxplot([df_original[var].dropna(), df_corregido[var].dropna()],
                         labels=["Original", "Corregida"])
        axs[1,0].set_title("Boxplot")

        # ---- Histograma
        axs[1,1].hist(df_original[var].dropna(), alpha=0.5, label="Original")
        axs[1,1].hist(df_corregido[var].dropna(), alpha=0.5, label="Corregida")
        axs[1,1].set_title("Histogramas")
        axs[1,1].legend()

        plt.suptitle(f"Comparación {var}", fontsize=14)
        plt.tight_layout()
        #plt.savefig(f"./Reportes/Graficos/{var}_analisis.png")
        plt.show()

# ============================================================
# ----------- 7. PIPELINE COMPLETO ---------------------------
# ============================================================

def analizar_datos_tomate(df, nombre_salida="./Reportes/Analisis_Tomate_Fija.xlsx"):

    # -----------------------------------------
    # 1. INDEXAR POR FECHA
    # -----------------------------------------
    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
    df = df.set_index("Fecha").sort_index()

    # -----------------------------------------
    # 2. TABLA RESUMEN INICIAL
    # -----------------------------------------
    resumen_inicial = generar_tabla_resumen(df)

    # -----------------------------------------
    # 3. INTERPOLACIÓN TEMPORAL
    # -----------------------------------------
    df_interp = df.interpolate(method="time").ffill().bfill()

    # -----------------------------------------
    # 4. CORRECCIÓN DE ATÍPICOS (Hampel)
    # -----------------------------------------
    df_corr = aplicar_hampel_por_variable(df_interp)

    # -----------------------------------------
    # 4.5 SMOOTHING (Rolling Median)
    # -----------------------------------------
    df_corr = smoothing_rolling(df_corr, threshold=4)
    df_corr = df_corr.interpolate().ffill().bfill()

    df_corr.to_excel("./Reportes/SeriesTiempo_limpio.xlsx")

    # -----------------------------------------
    # 5. TABLA RESUMEN CORREGIDA
    # -----------------------------------------
    resumen_corregido = generar_tabla_resumen(df_corr)


    # -----------------------------------------
    # 6. CORRELACIONES ANTES Y DESPUÉS
    # -----------------------------------------
    corr_inicial = correlaciones_spearman_por_etapa(df.reset_index())
    corr_corregida = correlaciones_spearman_por_etapa(df_corr.reset_index())

    # -----------------------------------------
    # 7. GRAFICOS AUTOMÁTICOS
    # -----------------------------------------
    generar_graficos(df, df_corr)

    # -----------------------------------------
    # 8. EXPORTAR A EXCEL
    # -----------------------------------------
    os.makedirs("./Reportes", exist_ok=True)

    with pd.ExcelWriter(nombre_salida, engine="openpyxl") as writer:
        resumen_inicial.to_excel(writer, sheet_name="Resumen_inicial", index=False)
        resumen_corregido.to_excel(writer, sheet_name="Resumen_corregido", index=False)
        corr_inicial.to_excel(writer, sheet_name="Correlaciones_iniciales", index=False)
        corr_corregida.to_excel(writer, sheet_name="Correlaciones_corregidas", index=False)

    print(f"\nArchivo generado: {nombre_salida}")
    print("Graficos guardados en: ./Reportes/Graficos/\n")

    return resumen_inicial, resumen_corregido, corr_inicial, corr_corregida


# ============================================================
# ---------------------- EJECUCIÓN ----------------------------
# ============================================================

df = pd.read_excel("./Datos/DatosTomate.xlsx", sheet_name=2)

cols = ['VWC-20','Etapa','Fecha','VWC-41','WC-66','Temp(C)-20','Temp(C)-41','EC(dS/m)-20','EC(dS/m)-41'
        'EC(dS/m)-66']

df = df.loc[:, df.columns.intersection(cols)]
df.head()
analizar_datos_tomate(df)


