# =============================================================================
# 2. DIVISION TRAIN / VALIDACION / TEST
# =============================================================================
# TIPO_DIVISION = "temporal":   en cada finca, train -> validacion -> test en el tiempo.
# TIPO_DIVISION = "por_finca":  cada finca es test una vez y la validacion se turna
#                               entre las restantes (5 fincas = 20 rondas).
#
# Los cortes caen a medianoche: ningun dia ni ventana queda partido entre dos
# conjuntos. Los tramos son [inicio, fin): el fin no se incluye.
#
# Entrada: Resultados/1_datos.pkl
# Salida:  una carpeta por forma de division, con un archivo por conjunto:
#          Resultados/temporal_solo_ciclo_56-14-30/{train, validacion, test}.xlsx
#          Resultados/por_finca_solo_ciclo/ronda_01/{train, validacion, test}.xlsx
#          mas tipo_division.csv y Resumen_division.xlsx

import pandas as pd

from config import (CONJUNTOS, DIR_DIVISION, DIR_SALIDA, FINCAS_POR_NOMBRE, HORAS_REGISTRO, INCLUIR_INFO_ANTERIOR,
                    PORCENTAJES, PREFIJOS_BASE, TIPO_DIVISION)
from utilidades import carpeta_ronda, guardar_conjuntos, guardar_excel

COLUMNAS_DIVISION = ["ronda", "finca", "conjunto", "inicio", "fin"]


# =========================================================
# FUNCIONES
# =========================================================
def periodo_finca(nombre, tiempos):
    """Periodo de una finca que entra a la division.

    Args:
        nombre (str): Nombre de la finca.
        tiempos (pd.Series): Fechas de los registros de la finca.

    Returns:
        tuple: (pd.Timestamp inicio, pd.Timestamp fin), fin no incluido.
    """
    inicio, fin = map(pd.Timestamp, FINCAS_POR_NOMBRE[nombre].ciclo_productivo)
    if INCLUIR_INFO_ANTERIOR:
        inicio = min(inicio, tiempos.min().normalize())
    return inicio, fin + pd.Timedelta("1D")


def division_temporal(periodos):
    """Divide el periodo de cada finca segun PORCENTAJES.

    Args:
        periodos (dict): {finca: (inicio, fin)}.

    Returns:
        pd.DataFrame: Columnas ronda, finca, conjunto, inicio, fin.
    """
    if sum(PORCENTAJES) != 100 or min(PORCENTAJES) <= 0:
        raise ValueError(f"PORCENTAJES {PORCENTAJES}: los tres deben ser mayores que 0 y sumar 100.")

    p_train, p_val, _ = PORCENTAJES
    filas = []
    for finca, (inicio, fin) in periodos.items():
        corte_1 = (inicio + p_train / 100 * (fin - inicio)).round("D")
        corte_2 = (inicio + (p_train + p_val) / 100 * (fin - inicio)).round("D")
        filas += [("ronda_01", finca, "train", inicio, corte_1),
                  ("ronda_01", finca, "validacion", corte_1, corte_2),
                  ("ronda_01", finca, "test", corte_2, fin)]
    return pd.DataFrame(filas, columns=COLUMNAS_DIVISION)


def division_por_finca(periodos):
    """Leave-one-finca-out: una finca de test, una de validacion y el resto en train.

    Args:
        periodos (dict): {finca: (inicio, fin)}.

    Returns:
        pd.DataFrame: Columnas ronda, finca, conjunto, inicio, fin.
    """
    parejas = [(test, val) for test in periodos for val in periodos if val != test]
    filas = []
    for i, (test, val) in enumerate(parejas, start=1):
        for finca, (inicio, fin) in periodos.items():
            conjunto = {test: "test", val: "validacion"}.get(finca, "train")
            filas.append((f"ronda_{i:02d}", finca, conjunto, inicio, fin))
    return pd.DataFrame(filas, columns=COLUMNAS_DIVISION)


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    datos = pd.read_pickle(DIR_SALIDA / "1_datos.pkl")
    periodos = {finca: periodo_finca(finca, d["Time"]) for finca, d in datos.groupby("finca", sort=False)}

    divisiones = {"temporal": division_temporal, "por_finca": division_por_finca}
    if TIPO_DIVISION not in divisiones:
        raise ValueError(f"TIPO_DIVISION debe ser uno de {list(divisiones)}.")
    tipo_division = divisiones[TIPO_DIVISION](periodos)

    # ----- Un archivo por conjunto en cada ronda, y resumen con el % de datos de cada base
    resumen = []
    for ronda, tramos in tipo_division.groupby("ronda", sort=False):
        partes = {c: [] for c in CONJUNTOS}
        for t in tramos.itertuples():
            d = datos[(datos["finca"] == t.finca) & (datos["Time"] >= t.inicio) & (datos["Time"] < t.fin)]
            partes[t.conjunto].append(d)

            dias = (t.fin - t.inicio).days
            fila = {"tipo_division": TIPO_DIVISION, **{c: getattr(t, c) for c in COLUMNAS_DIVISION},
                    "Dias": dias, "Registros": len(d)}
            for base, prefijos in PREFIJOS_BASE.items():
                columnas = [c for c in d if c.startswith(prefijos)]
                esperados = dias * 24 / HORAS_REGISTRO * len(columnas)
                fila[f"% datos {base}"] = round(100 * d[columnas].notna().to_numpy().sum() / esperados, 1)
            resumen.append(fila)
        guardar_conjuntos({c: pd.concat(p, ignore_index=True) for c, p in partes.items()}, carpeta_ronda(ronda))

    resumen = pd.DataFrame(resumen)
    tipo_division.to_csv(DIR_DIVISION / "tipo_division.csv", index=False)
    guardar_excel(DIR_DIVISION / "Resumen_division.xlsx", {"Resumen": resumen})

    print(f"tipo_division: {TIPO_DIVISION} | informacion anterior: {INCLUIR_INFO_ANTERIOR} "
          f"| rondas: {tipo_division['ronda'].nunique()}")
    print(resumen[resumen["ronda"] == "ronda_01"].drop(columns=["tipo_division", "ronda"]).to_string(index=False))
    print(f"\nArchivos en {DIR_DIVISION}")
