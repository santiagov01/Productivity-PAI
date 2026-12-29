# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
# Lee el Excel sincronizado (7in1 + CropX) de cada finca, quita NPK y las
# columnas que no son mediciones, y completa la malla de 30 min.
#
# Entrada: {finca}_3Sincronizado.xlsx (uno por finca)
# Salida:  Resultados/1_datos.pkl y Resultados/1_Resumen_carga.xlsx

import pandas as pd

from config import (COL_TIEMPO, COLUMNAS_EXCLUIR, DIR_SALIDA, FINCAS, FRECUENCIA, HOJA_SINCRONIZADO,
                    PATRONES_EXCLUIR, VARIABLES_MAPPING)
from utilidades import guardar_excel


# =========================================================
# FUNCIONES
# =========================================================
def cargar_finca(finca):
    """Carga el sincronizado de una finca y completa la malla de tiempo.

    Args:
        finca (Finca): Finca definida en config.py.

    Returns:
        pd.DataFrame: Columnas finca, Time y variables, sin duplicados ni saltos de tiempo.
    """
    df = pd.read_excel(finca.ruta_sincronizado, sheet_name=HOJA_SINCRONIZADO)
    if COL_TIEMPO not in df.columns:
        raise ValueError(f"La columna '{COL_TIEMPO}' no existe en {finca.ruta_sincronizado.name}.")

    df = df.rename(columns={COL_TIEMPO: "Time"})
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce").dt.round(FRECUENCIA)
    excluir = [c for c in df.columns if c in COLUMNAS_EXCLUIR or any(p in c for p in PATRONES_EXCLUIR)]
    df = df.dropna(subset=["Time"]).drop(columns=excluir).drop_duplicates(subset="Time").set_index("Time").sort_index()

    sin_mapear = [c for c in df.columns if c not in VARIABLES_MAPPING]
    if sin_mapear:
        raise KeyError(f"{finca.nombre}: agregue a VARIABLES_MAPPING o excluya en config.py: {sin_mapear}")

    malla = pd.date_range(df.index.min(), df.index.max(), freq=FRECUENCIA, name="Time")
    df = df.apply(pd.to_numeric, errors="coerce").reindex(malla).reset_index()
    df.insert(0, "finca", finca.nombre)
    return df


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)

    datos = pd.concat([cargar_finca(finca) for finca in FINCAS], ignore_index=True)
    variables = [c for c in datos.columns if c not in ("finca", "Time")]

    resumen = datos.groupby("finca", sort=False)["Time"].agg(Inicio="min", Fin="max", Registros="size")
    por_variable = (100 * datos[variables].notna().groupby(datos["finca"], sort=False).mean()).round(1).T
    resumen["% con datos"] = por_variable.mean().round(1)

    datos.to_pickle(DIR_SALIDA / "1_datos.pkl")
    guardar_excel(DIR_SALIDA / "1_Resumen_carga.xlsx",
                  {"Resumen": resumen.reset_index(),
                   "% datos por variable": por_variable.rename_axis("Variable").reset_index()})

    print(resumen.to_string())
    print(f"\n{len(variables)} variables | guardado en {DIR_SALIDA / '1_datos.pkl'}")
