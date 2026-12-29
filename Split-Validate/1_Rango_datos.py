# =============================================================================
# 1. RANGO DE DATOS Y VARIABLES
# =============================================================================
# Lee el sincronizado preprocesado de cada finca, quita NPK y las columnas que
# no se analizan, y deja solo el rango elegido en RANGO_DATOS:
#     "cultivo":      inicio de Vegetativa -> fin de Cosecha
#     "pre_cultivo":  primer dato          -> fin de Cosecha
#
# Si los datos terminan antes que la Cosecha, el rango termina el ultimo dia
# completo con datos: asi el test no queda con dias vacios.
#
# Entrada: {finca}_Sincronizado_Preprocesado.xlsx (uno por finca)
# Salida:  Resultados/1_datos_{rango}.pkl y Resultados/1_Resumen_rango_{rango}.xlsx

import pandas as pd

from config import (COL_TIEMPO, COLUMNAS_EXCLUIR, DIR_SALIDA, FINCAS, FINCAS_DESCARTADAS, FRECUENCIA,
                    HOJA_SINCRONIZADO, PATRONES_EXCLUIR, PATRONES_NPK, RANGO_DATOS, VARIABLES_DIARIAS,
                    VARIABLES_MAPPING)
from utilidades import guardar_excel

VARIABLES = list(VARIABLES_MAPPING)


# =========================================================
# FUNCIONES
# =========================================================
def cargar_finca(finca):
    """Carga una finca y deja solo las variables que se analizan.

    Args:
        finca (Finca): Finca definida en config.py.

    Returns:
        pd.DataFrame: Indexado por Time, con VARIABLES y VARIABLES_DIARIAS.
    """
    df = pd.read_excel(finca.ruta_datos, sheet_name=HOJA_SINCRONIZADO).rename(columns={COL_TIEMPO: "Time"})
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce").dt.round(FRECUENCIA)

    npk = [c for c in df.columns if any(p in c for p in PATRONES_NPK)]
    print(f"{finca.nombre}: {f'se quitan {len(npk)} columnas de NPK' if npk else 'NPK ya estaba excluido'}")

    excluir = [c for c in df.columns if c in COLUMNAS_EXCLUIR or any(p in c for p in PATRONES_EXCLUIR)]
    df = df.dropna(subset=["Time"]).drop(columns=excluir).drop_duplicates(subset="Time").set_index("Time").sort_index()

    sin_mapear = [c for c in df.columns if c not in VARIABLES + VARIABLES_DIARIAS]
    if sin_mapear:
        raise KeyError(f"{finca.nombre}: agregue a VARIABLES_MAPPING o excluya en config.py: {sin_mapear}")
    return df.reindex(columns=VARIABLES + VARIABLES_DIARIAS).apply(pd.to_numeric, errors="coerce")


def recortar_rango(df, finca):
    """Deja el rango elegido en malla completa de 30 min, en dias enteros.

    Args:
        df (pd.DataFrame): Datos de la finca indexados por Time.
        finca (Finca): Finca definida en config.py.

    Returns:
        tuple: (pd.DataFrame recortado, dict con las fechas usadas).
    """
    inicio, fin_cosecha = map(pd.Timestamp, finca.ciclo_productivo)
    con_dato = df.index[df[VARIABLES].notna().any(axis=1)]
    if RANGO_DATOS == "pre_cultivo":
        inicio = min(inicio, con_dato.min().normalize())
    ultimo_completo = (con_dato.max() + pd.Timedelta(FRECUENCIA)).normalize() - pd.Timedelta("1D")
    ultimo_dia = min(fin_cosecha, ultimo_completo)
    if ultimo_dia < inicio:
        raise ValueError(f"{finca.nombre}: no hay datos dentro del rango '{RANGO_DATOS}'.")
    if ultimo_dia < fin_cosecha:
        print(f"   AVISO: la Cosecha termina el {fin_cosecha:%Y-%m-%d}, pero los datos llegan hasta "
              f"el {ultimo_dia:%Y-%m-%d}. Se usa esa fecha.")

    malla = pd.date_range(inicio, ultimo_dia + pd.Timedelta("1D"), freq=FRECUENCIA, inclusive="left", name="Time")
    fechas = {"Inicio": inicio, "Ultimo dia": ultimo_dia, "Fin de Cosecha": fin_cosecha,
              "Dias": (ultimo_dia - inicio).days + 1, "Dias de Cosecha sin datos": (fin_cosecha - ultimo_dia).days}
    return df.reindex(malla), fechas


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    if RANGO_DATOS not in ("cultivo", "pre_cultivo"):
        raise ValueError("RANGO_DATOS debe ser 'cultivo' o 'pre_cultivo'.")

    for nombre, motivo in FINCAS_DESCARTADAS.items():
        print(f"{nombre}: DESCARTADA por {motivo}")

    datos, resumen, por_variable = [], [], {}
    for finca in FINCAS:
        if not finca.ruta_datos.exists():
            print(f"{finca.nombre}: NO SE INCLUYE, falta {finca.ruta_datos.name}")
            continue

        df, fechas = recortar_rango(cargar_finca(finca), finca)
        por_variable[finca.nombre] = (100 * df.notna().mean()).round(1)
        resumen.append({"Finca": finca.nombre, **fechas, "Registros": len(df)})
        datos.append(df.reset_index().assign(finca=finca.nombre))

    if not datos:
        raise FileNotFoundError("No se encontro ningun archivo de datos. Revise DIR_DATOS en config.py.")
    datos = pd.concat(datos, ignore_index=True)[["finca", "Time"] + VARIABLES + VARIABLES_DIARIAS]
    resumen = pd.DataFrame(resumen)

    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    datos.to_pickle(DIR_SALIDA / f"1_datos_{RANGO_DATOS}.pkl")
    guardar_excel(DIR_SALIDA / f"1_Resumen_rango_{RANGO_DATOS}.xlsx",
                  {"Rango": resumen,
                   "% datos por variable": pd.DataFrame(por_variable).rename_axis("Variable").reset_index()})

    print(f"\nRango: {RANGO_DATOS}")
    print(resumen.to_string(index=False))
