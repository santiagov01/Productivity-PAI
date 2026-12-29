# Librerias
import json
import os

import numpy as np
import pandas as pd
from config import *

# =============================================================================
# CONFIGURACION
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"
carpeta_parametros = DIR_DATOS / "params_soil"    # PMP y CC: {finca}_moisture.json, relativa a donde se ejecuta el script

sufijo_entrada = "Sincronizado_Predicciones"     # {finca}_{sufijo}.xlsx
# sufijo_entrada = "3Sincronizado"               # dataset sin predicciones
hoja = "Dataset_Final"

INTERVALO_HORAS = 0.5            # un registro cada 30 min
UMBRAL_SOL = 120                 # W/m2 para contar hora de sol (CONFIRMAR)
UMBRAL_ACUMULADA = 200           # W/m2 desde los que se acumula radiacion
RADIACION_MAXIMA = VALID_RANGES["radiation"][1]  # lecturas mayores no entran a los calculos del dia
MIN_COMPLETITUD_DIA = 50         # % de registros del dia para calcular variables diarias (0 = siempre)

# Capa en el JSON de parametros -> columna del dataset
COLUMNAS_HUMEDAD = {"top": "top_moisture_20cm", "medium": "medium_moisture_40cm", "bottom": "bottom_moisture_60cm"}


# =============================================================================
# FUNCIONES
# =============================================================================
def cargar_parametros_finca(nombre_finca, base_dir="./data"):
    """Lee el PMP y la CC de cada capa de una finca.

    Args:
        nombre_finca (str): Nombre de la finca.
        base_dir (str): Carpeta con los archivos {finca}_moisture.json.

    Returns:
        list: Contenido del JSON; se usa como parametros[0]["moisture"][capa]["PMP"].
    """
    ruta = os.path.join(base_dir, f"{nombre_finca}_moisture.json")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existen parametros para la finca {nombre_finca} en {os.path.abspath(ruta)}")

    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp_for_variable(variable, serie):
    """Limita o anula los valores imposibles de una variable y redondea a 3 decimales.

    Args:
        variable (str): Nombre de la columna; de el sale la regla que se aplica.
        serie (pd.Series): Valores de la variable.

    Returns:
        pd.Series: Humedad limitada a 0-110; en las demas, lo imposible queda en NaN.
    """
    nombre = variable.lower()
    v = pd.to_numeric(serie, errors="coerce").replace([np.inf, -np.inf], np.nan)

    if "moisture" in nombre or "humidity" in nombre:
        v = v.clip(0, 110)
    elif nombre.startswith("ph") or "_ph_" in nombre:
        v = v.where(v.between(0, 14))
    elif "temp" in nombre:
        v = v.where(v.between(-50, 80))
    elif any(t in nombre for t in ("radiation", "conductivity", "ecpw", "nitrogen", "phosphorus", "potassium")):
        v = v.where(v >= 0)
    return v.round(3)


def transformar_moisture(serie, capa, parametros_finca):
    """Normaliza la humedad de una capa: 0 % en PMP y 100 % en CC.

    Args:
        serie (pd.Series): Humedad de la capa.
        capa (str): "top", "medium" o "bottom".
        parametros_finca (list): Salida de cargar_parametros_finca; vacia si la finca no tiene archivo.

    Returns:
        pd.Series: Humedad normalizada entre 0 y 100; NaN si faltan parametros o CC <= PMP.
    """
    sin_normalizar = pd.Series(np.nan, index=serie.index)
    if not parametros_finca or capa not in parametros_finca[0]["moisture"]:
        return sin_normalizar

    pmp = float(parametros_finca[0]["moisture"][capa]["PMP"])
    cc = float(parametros_finca[0]["moisture"][capa]["CC"])
    if cc <= pmp:
        return sin_normalizar
    return ((serie - pmp) / (cc - pmp) * 100).clip(0, 100)


def calcular_variables_diarias(df):
    """Radiacion maxima y acumulada, horas de sol y delta termico de cada dia.

    Args:
        df (pd.DataFrame): Dataset con Time, radiation y air_temperature.

    Returns:
        pd.DataFrame: Indexado por dia, con el % de registros usados de cada sensor.
    """
    dia = df["Time"].dt.normalize().rename("Dia")
    rad = df["radiation"].where(df["radiation"] <= RADIACION_MAXIMA)
    g_rad, g_aire = rad.groupby(dia), df["air_temperature"].groupby(dia)

    pct_rad = 100 * g_rad.count() * INTERVALO_HORAS / 24
    pct_aire = 100 * g_aire.count() * INTERVALO_HORAS / 24
    con_rad = (pct_rad > 0) & (pct_rad >= MIN_COMPLETITUD_DIA)
    con_aire = (pct_aire > 0) & (pct_aire >= MIN_COMPLETITUD_DIA)

    return pd.DataFrame({
        "Maxradiation": g_rad.max().where(con_rad),
        "HoraSol": ((rad >= UMBRAL_SOL).groupby(dia).sum() * INTERVALO_HORAS).where(con_rad),
        "Acumradiation": (rad.where(rad >= UMBRAL_ACUMULADA).groupby(dia).sum() * INTERVALO_HORAS).where(con_rad),
        "deltaTemp": (g_aire.max() - g_aire.min()).where(con_aire),
        "% registros radiacion": pct_rad.round(1),
        "% registros temperatura": pct_aire.round(1),
    })


# =============================================================================
# EJECUCION
# =============================================================================
preprocesados = {}

for finca in FINCAS_POR_NOMBRE:

    archivo_entrada = carpeta / f"{finca}_{sufijo_entrada}.xlsx"
    archivo_salida = carpeta / f"{finca}_Sincronizado_Preprocesado.xlsx"
    archivo_reporte = carpeta / f"{finca}_Reporte_Preprocesado.xlsx"

    if not archivo_entrada.exists():
        print(f"{finca}: falta {archivo_entrada.name} -> se omite")
        continue

    df = pd.read_excel(archivo_entrada, sheet_name=hoja)
    df["Time"] = pd.to_datetime(df["Time"])

    # =========================================================================
    # 1. LIMITES POR VARIABLE (clamp)
    # =========================================================================
    reporte_limites = []
    for variable in df.columns.drop(["Time", "lat", "lon", "Fuente"], errors="ignore"):
        original = df[variable]
        df[variable] = clamp_for_variable(variable, original)
        reporte_limites.append({
            "Variable": variable,
            "Registros con valor": original.notna().sum(),
            "Llevados al limite": ((df[variable] - original).abs() > 0.001).sum(),
            "Anulados": (original.notna() & df[variable].isna()).sum(),
            "Minimo original": original.min(),
            "Maximo original": original.max(),
        })
    reporte_limites = pd.DataFrame(reporte_limites)

    # =========================================================================
    # 2. HUMEDAD NORMALIZADA POR CAPA Y TOTAL
    # =========================================================================
    try:
        parametros_finca = cargar_parametros_finca(finca, carpeta_parametros)
    except FileNotFoundError as error:
        print(f"{finca}: {error}")
        parametros_finca = []

    columnas_norm = []
    for capa, columna in COLUMNAS_HUMEDAD.items():
        df[f"{columna}_norm"] = transformar_moisture(df[columna], capa, parametros_finca)
        columnas_norm.append(f"{columna}_norm")

    # Promedio de las capas con dato; solo si las tres tienen PMP y CC validos, para no sesgar el total
    parametros = parametros_finca[0]["moisture"] if parametros_finca else {}
    pendientes = [capa for capa in COLUMNAS_HUMEDAD
                  if capa not in parametros or float(parametros[capa]["CC"]) <= float(parametros[capa]["PMP"])]
    df["moisture_total"] = np.nan if pendientes else df[columnas_norm].mean(axis=1)
    if pendientes:
        print(f"{finca}: sin PMP y CC validos en {', '.join(pendientes)} -> moisture_total queda vacia")

    # =========================================================================
    # 3. VARIABLES DIARIAS (el valor del dia se repite en sus 48 registros)
    # =========================================================================
    diarias = calcular_variables_diarias(df)
    nuevas_diarias = ["Maxradiation", "HoraSol", "Acumradiation", "deltaTemp"]
    df[nuevas_diarias] = diarias[nuevas_diarias].reindex(df["Time"].dt.normalize()).to_numpy()

    nuevas = columnas_norm + ["moisture_total"] + nuevas_diarias
    df[nuevas] = df[nuevas].round(3)

    # =========================================================================
    # REPORTE Y EXPORTACION
    # =========================================================================
    resumen = df[nuevas].agg(["count", "min", "mean", "max"]).T
    resumen.insert(1, "porcentaje", 100 * resumen["count"] / len(df))
    resumen = resumen.round(3).rename_axis("Variable").reset_index()
    resumen.columns = ["Variable", "Registros con valor", "Porcentaje (%)", "Minimo", "Promedio", "Maximo"]

    reporte_parametros = pd.DataFrame([{"Capa": capa, "PMP": parametros.get(capa, {}).get("PMP"),
                                        "CC": parametros.get(capa, {}).get("CC")} for capa in COLUMNAS_HUMEDAD])
    alta = (df["radiation"] > RADIACION_MAXIMA).sum()
    reporte_uso = pd.DataFrame({
        "Parametro": ["Archivo de entrada", "UMBRAL_SOL", "UMBRAL_ACUMULADA", "RADIACION_MAXIMA",
                      "MIN_COMPLETITUD_DIA", "Lecturas de radiacion sobre el maximo"],
        "Valor": [archivo_entrada.name, UMBRAL_SOL, UMBRAL_ACUMULADA, RADIACION_MAXIMA, MIN_COMPLETITUD_DIA, alta]})

    df.to_excel(archivo_salida, sheet_name=hoja, index=False)
    with pd.ExcelWriter(archivo_reporte, engine="openpyxl") as writer:
        resumen.to_excel(writer, sheet_name="Variables_nuevas", index=False)
        diarias.round(3).reset_index().to_excel(writer, sheet_name="Variables_diarias", index=False)
        reporte_limites.to_excel(writer, sheet_name="Limites", index=False)
        reporte_parametros.to_excel(writer, sheet_name="PMP_CC", index=False)
        reporte_uso.to_excel(writer, sheet_name="Parametros", index=False)

    preprocesados[finca] = df
    print(f"{finca}: {len(df)} registros | {len(nuevas)} variables nuevas | limitados "
          f"{reporte_limites['Llevados al limite'].sum()} | anulados {reporte_limites['Anulados'].sum()} "
          f"| radiacion sobre el maximo {alta}")