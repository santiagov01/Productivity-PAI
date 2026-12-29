# Librerias
import pandas as pd

# =============================================================================
# CONFIGURACION
# =============================================================================
# Aquí se tomaria la info de PAI 
import os

carpeta = "./CropXTomate"

fecha_pai_inicio = "2026-01-01"
fecha_pai_fin = "2026-06-26"

fecha_cropx_inicio = "2026-01-01"
fecha_cropx_fin = "2026-06-20"

#Añadir las fechas de sistema. (todas)

fincas = [
    "La_Orquidea",
    "Venecia",
    "Ciudadela_San_Jose",
    "Puerto_Arturo",
    "Jair_Arias",
]

for finca in fincas:

    archivo_general = os.path.join(
        carpeta,
        f"telemetria_fija_{finca}_{fecha_pai_inicio}_to_{fecha_pai_fin}.xlsx"
    )

    archivo_cropx = os.path.join(
        carpeta,
        f"cropx_{finca}_Tomate_{fecha_cropx_inicio}_to_{fecha_cropx_fin}.xlsx"
    )

    archivo_salida = os.path.join(
        carpeta,
        f"{finca}_Sincronizado.xlsx"
    )

    archivo_metricas_sincro = os.path.join(
        carpeta,
        f"{finca}_Calidad_Sincronizado.xlsx"
    )

# =============================================================================
# CARGA DE DATOS
# =============================================================================

df_general = pd.read_excel(archivo_general)
df_cropx = pd.read_excel(
    archivo_cropx,
    skiprows=7
)

# =============================================================================
# NORMALIZACION DE FECHAS
# =============================================================================

df_general["Time"] = pd.to_datetime(
    df_general["timestamp"],
    errors="coerce"
)

df_cropx["Time"] = pd.to_datetime(
    df_cropx["Date"],
    errors="coerce"
)

# =============================================================================
# REDONDEO TEMPORAL
# =============================================================================

# Dataset general
df_general["Time"] = df_general["Time"].dt.round("30min")

# Descomentar si CropX no esta exactamente en intervalos
# de 00 y 30 minutos
df_cropx["Time"] = df_cropx["Time"].dt.round("30min")

# =============================================================================
# REPORTE DE FECHAS INVALIDAS
# =============================================================================

fechas_invalidas_general = df_general["Time"].isna().sum()
fechas_invalidas_cropx = df_cropx["Time"].isna().sum()

# =============================================================================
# REPORTE DE DUPLICADOS
# =============================================================================

duplicados_general = df_general["Time"].duplicated().sum()
duplicados_cropx = df_cropx["Time"].duplicated().sum()

duplicados_general_df = (
    df_general[
        df_general["Time"].duplicated(keep=False)
    ]
    .sort_values("Time")
)

duplicados_cropx_df = (
    df_cropx[
        df_cropx["Time"].duplicated(keep=False)
    ]
    .sort_values("Time")
)

# =============================================================================
# REPORTE DE NULOS
# =============================================================================

nulos_general = (
    df_general
    .isna()
    .sum()
    .sort_values(ascending=False)
)

nulos_cropx = (
    df_cropx
    .isna()
    .sum()
    .sort_values(ascending=False)
)

# =============================================================================
# AGRUPAR DUPLICADOS TEMPORALES
# =============================================================================

df_general_avg = (
    df_general
    .groupby("Time")
    .mean(numeric_only=True)
    .reset_index()
)

df_cropx_avg = (
    df_cropx
    .groupby("Time")
    .mean(numeric_only=True)
    .reset_index()
)

# =============================================================================
# SINCRONIZACION
# =============================================================================

df_final = (
    pd.merge(
        df_general_avg,
        df_cropx_avg,
        on="Time",
        how="outer",
        indicator=True
    )
    .sort_values("Time")
    .reset_index(drop=True)
)

# =============================================================================
# ESTADISTICAS DE SINCRONIZACION
# =============================================================================

sync_stats = df_final["_merge"].value_counts()

both = sync_stats.get("both", 0)
left_only = sync_stats.get("left_only", 0)
right_only = sync_stats.get("right_only", 0)

cobertura_general = (
    round(
        100 * both / (both + left_only),
        2
    )
    if (both + left_only) > 0
    else 0
)

cobertura_cropx = (
    round(
        100 * both / (both + right_only),
        2
    )
    if (both + right_only) > 0
    else 0
)

# =============================================================================
# REPORTE DE CALIDAD
# =============================================================================

reporte_calidad = pd.DataFrame([
    {
        "Metrica": "Registros originales",
        "General": len(df_general),
        "CropX": len(df_cropx)
    },
    {
        "Metrica": "Fechas invalidas",
        "General": fechas_invalidas_general,
        "CropX": fechas_invalidas_cropx
    },
    {
        "Metrica": "Duplicados temporales",
        "General": duplicados_general,
        "CropX": duplicados_cropx
    },
    {
        "Metrica": "Timestamps unicos",
        "General": df_general["Time"].nunique(),
        "CropX": df_cropx["Time"].nunique()
    },
    {
        "Metrica": "Nulos totales",
        "General": df_general.isna().sum().sum(),
        "CropX": df_cropx.isna().sum().sum()
    },
    {
        "Metrica": "Variables con nulos",
        "General": (
            df_general.isna().sum() > 0
        ).sum(),
        "CropX": (
            df_cropx.isna().sum() > 0
        ).sum()
    }
])

# =============================================================================
# REPORTE DE SINCRONIZACION
# =============================================================================

reporte_sync = pd.DataFrame({
    "Metrica": [
        "Registros sincronizados",
        "Solo General",
        "Solo CropX",
        "Cobertura General (%)",
        "Cobertura CropX (%)"
    ],
    "Valor": [
        both,
        left_only,
        right_only,
        cobertura_general,
        cobertura_cropx
    ]
})

# =============================================================================
# ANALISIS DE CONTINUIDAD TEMPORAL
# =============================================================================

inicio = min(
    df_general_avg["Time"].min(),
    df_cropx_avg["Time"].min()
)

fin = max(
    df_general_avg["Time"].max(),
    df_cropx_avg["Time"].max()
)

rango_completo = pd.date_range(
    start=inicio,
    end=fin,
    freq="30min"
)

faltantes_general = sorted(
    set(rango_completo)
    - set(df_general_avg["Time"])
)

faltantes_cropx = sorted(
    set(rango_completo)
    - set(df_cropx_avg["Time"])
)

reporte_continuidad = pd.DataFrame({
    "Dataset": [
        "General",
        "CropX"
    ],
    "Intervalos_faltantes": [
        len(faltantes_general),
        len(faltantes_cropx)
    ]
})
# =============================================================================
# EXPORTAR RESULTADOS
# =============================================================================
df_final_export = df_final

with pd.ExcelWriter(
    archivo_salida,
    engine="openpyxl"
) as writer:

    # Dataset sincronizado
    df_final_export.to_excel(
        writer,
        sheet_name="Dataset_Final",
        index=False
    )

with pd.ExcelWriter(
    archivo_metricas_sincro,
    engine="openpyxl"
) as writer:

    # Reportes
    reporte_calidad.to_excel(
        writer,
        sheet_name="Calidad_Datos",
        index=False
    )

    reporte_sync.to_excel(
        writer,
        sheet_name="Sincronizacion",
        index=False
    )

    reporte_continuidad.to_excel(
        writer,
        sheet_name="Continuidad",
        index=False
    )

    # Nulos
    nulos_general.to_frame(
        "Cantidad_Nulos"
    ).to_excel(
        writer,
        sheet_name="Nulos_General"
    )

    nulos_cropx.to_frame(
        "Cantidad_Nulos"
    ).to_excel(
        writer,
        sheet_name="Nulos_CropX"
    )

    # Duplicados
    duplicados_general_df.to_excel(
        writer,
        sheet_name="Duplicados_General",
        index=False
    )

    duplicados_cropx_df.to_excel(
        writer,
        sheet_name="Duplicados_CropX",
        index=False
    )

