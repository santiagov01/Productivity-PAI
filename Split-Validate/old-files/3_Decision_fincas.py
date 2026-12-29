# =============================================================================
# 3. DECISION DE FINCA A PARTIR DE TRAIN
# =============================================================================
# Completitud de cada base (7in1 y CropX) leyendo solo los archivos de train:
#     las dos bases bajo el umbral -> se descarta la finca
#     una sola base bajo el umbral -> se descarta esa base y la finca sigue
#
# En "por_finca" cada finca se evalua con una ronda en la que es train.
# El script 4 aplica esta decision; los archivos train, validacion y test
# originales no se modifican.
#
# Entrada: tipo_division.csv y train.xlsx de la carpeta de la division
# Salida:  Decision_fincas.xlsx en la misma carpeta

import numpy as np
import pandas as pd

from config import DIR_DIVISION, HORAS_REGISTRO, PREFIJOS_BASE, TIPO_DIVISION, UMBRAL_COMPLETITUD
from utilidades import guardar_excel, leer_conjunto, leer_tipo_division


# =========================================================
# FUNCIONES
# =========================================================
def completitud_train(tipo_division):
    """Completitud de cada variable en el train de cada finca.

    Args:
        tipo_division (pd.DataFrame): Tabla de la division.

    Returns:
        pd.DataFrame: Columnas finca, base, variable, Completitud %.
    """
    tramos = tipo_division[tipo_division["conjunto"] == "train"].drop_duplicates(subset="finca")
    filas = []
    for ronda, tramos_ronda in tramos.groupby("ronda", sort=False):
        train = leer_conjunto(ronda, "train")
        for t in tramos_ronda.itertuples():
            d = train[train["finca"] == t.finca]
            esperados = (t.fin - t.inicio).days * 24 / HORAS_REGISTRO
            for base, prefijos in PREFIJOS_BASE.items():
                filas += [(t.finca, base, v, 100 * d[v].notna().sum() / esperados)
                          for v in d if v.startswith(prefijos)]
    return pd.DataFrame(filas, columns=["finca", "base", "variable", "Completitud %"])


def decidir(por_variable):
    """Decision por finca segun la completitud de sus bases.

    Args:
        por_variable (pd.DataFrame): Salida de completitud_train.

    Returns:
        pd.DataFrame: Una fila por finca con el % de cada base, las bases descartadas y la decision.
    """
    tabla = por_variable.pivot_table(index="finca", columns="base", values="Completitud %", aggfunc="mean", sort=False)
    falla = tabla < UMBRAL_COMPLETITUD
    tabla["Bases descartadas"] = [", ".join(falla.columns[f]) for f in falla.to_numpy()]
    tabla["Decision"] = np.select([falla.all(axis=1), falla.any(axis=1)],
                                  ["Descartar finca", "Conservar sin la base descartada"], default="Conservar")
    return tabla.round(1).reset_index()


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    tipo_division = leer_tipo_division()
    por_variable = completitud_train(tipo_division)
    decision = decidir(por_variable)
    guardar_excel(DIR_DIVISION / "Decision_fincas.xlsx",
                  {"Decision": decision, "Completitud por variable": por_variable.round(1)})

    # ----- Rondas que siguen: se eliminan las que evaluan una finca descartada
    fuera = decision.loc[decision["Decision"] == "Descartar finca", "finca"]
    evalua_fuera = tipo_division["finca"].isin(fuera) & (tipo_division["conjunto"] != "train")
    rondas = tipo_division["ronda"].nunique()
    if TIPO_DIVISION == "por_finca":
        rondas -= tipo_division.loc[evalua_fuera, "ronda"].nunique()

    print(f"tipo_division: {TIPO_DIVISION} | umbral: {UMBRAL_COMPLETITUD} % en train")
    print(decision.to_string(index=False))
    print(f"\nFincas que siguen: {len(decision) - len(fuera)} | rondas: {rondas}")
