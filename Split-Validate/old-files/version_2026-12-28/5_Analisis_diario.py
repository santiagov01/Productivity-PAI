# =============================================================================
# 5. ANALISIS DIARIO
# =============================================================================
# Con los datos ya interpolados, una fila por finca y dia. Una variable se calcula
# solo si ese dia tiene al menos una ventana aceptada; si no, queda vacia.
#     {variable}_mean, _max, _min   estadisticos del dia
#     {variable}_#HFOP              horas fuera de optimo
#     {variable}_#VFOP              ventanas con todos sus registros fuera de optimo
#     {variable}_PDiffA             promedio de la diferencia absoluta con el limite
#                                   violado, solo en los registros fuera de optimo (0 = ninguno)
# Las variables sin rango optimo en config.py llevan solo los estadisticos.
#
# Entrada: {3h, 6h, 8h, 12h}/{conjunto}_interpolado.xlsx y Analisis_ventanas_{N}h.xlsx
# Salida:  en cada carpeta, Analisis_diario_{N}h.xlsx (hojas Analisis_diario y Ventanas_por_dia)

import pandas as pd

from config import (CONJUNTOS, HORAS_REGISTRO, RANGOS_OPTIMOS, RANGOS_OPTIMOS_DIARIOS, TIPO_DIVISION,
                    VARIABLES_DIARIAS, VARIABLES_MAPPING, VENTANAS_HORAS)
from utilidades import carpeta_ronda, guardar_excel, leer_datos, rondas_elegidas

DIA = ["Finca", "Conjunto", "Fecha"]


# =========================================================
# FUNCIONES
# =========================================================
def distancia_optimo(x, rango):
    """Distancia de cada valor al limite del rango optimo que incumple.

    Args:
        x (pd.Series): Valores.
        rango (tuple): (minimo, maximo) optimos.

    Returns:
        pd.Series: 0 dentro del rango; NaN donde no hay dato.
    """
    minimo, maximo = rango
    return (minimo - x).clip(lower=0) + (x - maximo).clip(lower=0)


def analizar_dias(datos, variable):
    """Estadisticos diarios de una variable y, si tiene rango optimo, que tanto se sale de el.

    Args:
        datos (pd.DataFrame): Datos interpolados con Finca, Conjunto, Fecha y Ventana.
        variable (str): Variable a analizar.

    Returns:
        pd.DataFrame: Una fila por finca, conjunto y dia; NaN si el dia no tiene ventanas aceptadas.
    """
    g = datos.groupby(DIA, sort=False)[variable]
    tabla = pd.DataFrame({f"{variable}_mean": g.mean(), f"{variable}_max": g.max(), f"{variable}_min": g.min()})

    rango = RANGOS_OPTIMOS.get(VARIABLES_MAPPING[variable])
    if rango is None:
        return tabla

    distancia = distancia_optimo(datos[variable], rango)
    t = datos[DIA + ["Ventana"]].assign(con_dato=distancia.notna(), fuera=distancia > 0,
                                        distancia=distancia.where(distancia > 0))
    por_ventana = t.groupby(DIA + ["Ventana"], sort=False)[["con_dato", "fuera"]].sum()
    completa = (por_ventana["fuera"] > 0) & (por_ventana["fuera"] == por_ventana["con_dato"])

    dia = t.groupby(DIA, sort=False)
    con_ventana = dia["con_dato"].sum() > 0
    tabla[f"{variable}_#HFOP"] = (dia["fuera"].sum() * HORAS_REGISTRO).where(con_ventana)
    tabla[f"{variable}_#VFOP"] = completa.groupby(level=DIA, sort=False).sum().where(con_ventana)
    tabla[f"{variable}_PDiffA"] = dia["distancia"].mean().fillna(0).where(con_ventana)
    return tabla


def contar_ventanas(ventanas, horas):
    """Ventanas aceptadas y descartadas de cada variable en cada dia.

    Args:
        ventanas (pd.DataFrame): Hoja Ventanas del script 4.
        horas (int): Tamano de la ventana.

    Returns:
        pd.DataFrame: Una fila por finca, conjunto, dia y variable.
    """
    v = ventanas.assign(aceptada=ventanas["Decision ventana"] != "Descartar",
                        constante=ventanas["Motivo"] == "Sin variabilidad")
    tabla = v.groupby(DIA + ["Variable"], sort=False).agg(**{
        "Ventanas": ("aceptada", "size"), "Ventanas aceptadas": ("aceptada", "sum"),
        "Ventanas sin variabilidad": ("constante", "sum")}).reset_index()
    tabla["Horas sin variabilidad"] = tabla["Ventanas sin variabilidad"] * horas
    tabla["Dia analizado"] = (tabla["Ventanas aceptadas"] >= 1).map({True: "Si", False: "No"})
    return tabla


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    for ronda in rondas_elegidas():
        print(f"tipo_division: {TIPO_DIVISION} | {ronda}")

        for horas in VENTANAS_HORAS:
            carpeta = carpeta_ronda(ronda) / f"{horas}h"
            datos = pd.concat([leer_datos(carpeta / f"{c}_interpolado.xlsx").assign(Conjunto=c) for c in CONJUNTOS],
                              ignore_index=True).rename(columns={"finca": "Finca"})
            ventanas = pd.read_excel(carpeta / f"Analisis_ventanas_{horas}h.xlsx", sheet_name="Ventanas")

            # ----- Variables analizadas por ventanas
            tablas = [analizar_dias(datos, v) for v in VARIABLES_MAPPING if datos[v].notna().any()]

            # ----- Variables que ya vienen por dia
            diarias = datos.groupby(DIA, sort=False)[VARIABLES_DIARIAS].first()
            for v in VARIABLES_DIARIAS:
                diarias[f"{v}_PDiffA"] = distancia_optimo(diarias[v], RANGOS_OPTIMOS_DIARIOS[v])

            diario = pd.concat(tablas + [diarias], axis=1).round(3).reset_index()
            por_dia = contar_ventanas(ventanas, horas)
            guardar_excel(carpeta / f"Analisis_diario_{horas}h.xlsx",
                          {"Analisis_diario": diario, "Ventanas_por_dia": por_dia})

            analizados = 100 * (por_dia["Dia analizado"] == "Si").mean()
            print(f"   {horas}h: {len(diario)} dias x {diario.shape[1] - len(DIA)} columnas "
                  f"| dias-variable con al menos una ventana: {analizados:.1f} %")
