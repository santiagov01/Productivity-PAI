# =============================================================================
# 6. ANALISIS DE CORRELACION (SOLO TRAIN)
# =============================================================================
# Spearman sobre los datos interpolados de train, entre:
#     Profundidad 7in1 / CropX   la misma variable del mismo sensor a distinta profundidad
#     7in1 vs CropX              la misma variable y profundidad en los dos sensores
#
#     Global:  un valor por par con todo el train. Refleja sobre todo la tendencia lenta.
#     Diario:  un valor por par y dia. Refleja si las dos series se mueven igual en el dia.
#
# Cada par se calcula por finca y con todas las fincas juntas ("Todas"). "Todas" sube si las
# fincas tienen niveles distintos, aunque dentro de cada una no haya relacion: lea primero
# el valor de cada finca.
#
# Entrada: {N}h/train_interpolado.xlsx, con N = VENTANA_ANALISIS
# Salida:  {N}h/Correlacion/Correlacion_train_{N}h.xlsx y graficas en PNG y SVG

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

from config import (MIN_REGISTROS_SPEARMAN, PREFIJOS_BASE, TIPO_DIVISION, UMBRAL_SPEARMAN, VARIABLES_MAPPING,
                    VENTANA_ANALISIS)
from utilidades import carpeta_ronda, guardar_excel, guardar_figura, leer_datos, profundidad, rondas_elegidas

PAR = ["Analisis", "Tipo", "Variable A", "Variable B"]


# =========================================================
# FUNCIONES
# =========================================================
def pares_correlacion():
    """Pares a comparar: profundidades del mismo sensor y 7in1 vs CropX a la misma profundidad.

    Returns:
        pd.DataFrame: Columnas Analisis, Tipo, Variable A, Variable B.
    """
    variables = pd.DataFrame([(v, tipo, base, profundidad(v)) for base, prefijos in PREFIJOS_BASE.items()
                              for v, tipo in VARIABLES_MAPPING.items() if v.startswith(prefijos)],
                             columns=["variable", "tipo", "base", "profundidad"])
    pares = []
    for (base, tipo), g in variables.groupby(["base", "tipo"], sort=False):
        pares += [(f"Profundidad {base}", tipo, a, b)
                  for a, b in combinations(g.sort_values("profundidad")["variable"], 2)]

    fija, cropx = (variables[variables["base"] == base] for base in ("7in1", "CropX"))
    cruce = fija.merge(cropx, on=["tipo", "profundidad"], suffixes=(" A", " B"))
    pares += [("7in1 vs CropX", f["tipo"], f["variable A"], f["variable B"]) for _, f in cruce.iterrows()]
    return pd.DataFrame(pares, columns=PAR)


def spearman(datos, a, b, minimo):
    """Spearman entre dos variables con los registros en que ambas tienen dato.

    Args:
        datos (pd.DataFrame): Datos con las dos variables.
        a (str): Primera variable.
        b (str): Segunda variable.
        minimo (int): Registros minimos para calcularlo.

    Returns:
        tuple: (int registros, float rho); rho es NaN si faltan registros o una serie no varia.
    """
    p = datos[[a, b]].dropna()
    if len(p) < minimo or p.nunique().min() < 2:
        return len(p), np.nan
    return len(p), spearmanr(p[a], p[b]).statistic


def correlacion_global(train, pares):
    """Spearman de cada par con todo el train, por finca y con todas juntas.

    Args:
        train (pd.DataFrame): Datos interpolados de train.
        pares (pd.DataFrame): Salida de pares_correlacion.

    Returns:
        pd.DataFrame: Una fila por par y finca.
    """
    grupos = {**dict(list(train.groupby("finca", sort=False))), "Todas": train}
    filas = []
    for par in pares.to_dict("records"):
        for finca, d in grupos.items():
            n, rho = spearman(d, par["Variable A"], par["Variable B"], MIN_REGISTROS_SPEARMAN)
            filas.append({"Finca": finca, **par, "Registros": n, "Spearman global": rho})
    tabla = pd.DataFrame(filas)
    tabla["Resultado"] = np.select([tabla["Spearman global"].isna(), tabla["Spearman global"] > UMBRAL_SPEARMAN],
                                   ["Sin datos", "Redundante"], default="No redundante")
    return tabla


def correlacion_diaria(train, pares):
    """Spearman de cada par en cada dia y finca.

    Args:
        train (pd.DataFrame): Datos interpolados de train.
        pares (pd.DataFrame): Salida de pares_correlacion.

    Returns:
        pd.DataFrame: Una fila por finca, dia y par con Spearman valido.
    """
    filas = []
    for (finca, fecha), d in train.groupby(["finca", "Fecha"], sort=False):
        for par in pares.to_dict("records"):
            n, rho = spearman(d, par["Variable A"], par["Variable B"], MIN_REGISTROS_SPEARMAN)
            filas.append({"Finca": finca, "Fecha": fecha, **par, "Registros": n, "Spearman diario": rho})
    return pd.DataFrame(filas).dropna(subset=["Spearman diario"]).reset_index(drop=True)


def resumir_diaria(diaria):
    """Resume el Spearman diario de cada par, por finca y con todas juntas.

    Args:
        diaria (pd.DataFrame): Salida de correlacion_diaria.

    Returns:
        pd.DataFrame: Dias, mediana, minimo, maximo y % de dias sobre el umbral.
    """
    t = pd.concat([diaria, diaria.assign(Finca="Todas")], ignore_index=True)
    return t.groupby(["Finca"] + PAR, sort=False)["Spearman diario"].agg(**{
        "Dias": "size", "Mediana": "median", "Minimo": "min", "Maximo": "max",
        "% dias sobre umbral": lambda s: 100 * (s > UMBRAL_SPEARMAN).mean()}).reset_index()


# =========================================================
# GRAFICAS
# =========================================================
def etiqueta_par(tabla):
    """Nombre corto de cada par para las graficas.

    Args:
        tabla (pd.DataFrame): Tabla con Variable A y Variable B.

    Returns:
        pd.Series: Texto "A - B".
    """
    return tabla["Variable A"] + " - " + tabla["Variable B"]


def graficar_resumen(tabla, valor, titulo, orden, ruta):
    """Mapa de calor de pares por finca; las casillas sin dato quedan en gris.

    Args:
        tabla (pd.DataFrame): Tabla con Finca, Variable A, Variable B y el valor.
        valor (str): Columna que da el color.
        titulo (str): Titulo de la grafica.
        orden (list): Orden de los pares.
        ruta (Path): Archivo de salida sin extension.

    Returns:
        None
    """
    t = tabla.assign(Par=etiqueta_par(tabla))
    matriz = t.pivot(index="Par", columns="Finca", values=valor).reindex(index=orden, columns=t["Finca"].unique())
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(matriz) + 1.6))
    ax.set_facecolor("#e6e6e6")
    sns.heatmap(matriz, vmin=-1, vmax=1, cmap="RdBu_r", annot=True, fmt=".2f", annot_kws={"size": 8},
                linewidths=1, linecolor="white", cbar_kws={"label": "Spearman"}, ax=ax)
    ax.set(xlabel="", ylabel="", title=titulo)
    ax.tick_params(labelsize=8)
    guardar_figura(fig, ruta)


def graficar_dias(diaria, finca, orden, ruta):
    """Mapa de calor de pares por dia de una finca; los dias sin dato quedan en gris.

    Args:
        diaria (pd.DataFrame): Salida de correlacion_diaria.
        finca (str): Finca a graficar.
        orden (list): Orden de los pares.
        ruta (Path): Archivo de salida sin extension.

    Returns:
        None
    """
    d = diaria[diaria["Finca"] == finca]
    dias = pd.date_range(d["Fecha"].min(), d["Fecha"].max())
    matriz = d.assign(Par=etiqueta_par(d)).pivot(index="Par", columns="Fecha",
                                                 values="Spearman diario").reindex(index=orden, columns=dias)
    matriz.columns = dias.strftime("%d-%m")
    fig, ax = plt.subplots(figsize=(14, 0.3 * len(matriz) + 1.8))
    ax.set_facecolor("#e6e6e6")
    sns.heatmap(matriz, vmin=-1, vmax=1, cmap="RdBu_r", xticklabels=max(1, len(dias) // 15),
                cbar_kws={"label": "Spearman"}, ax=ax)
    ax.set(xlabel="", ylabel="", title=f"{finca.replace('_', ' ')}: Spearman diario (train). Gris = sin dato")
    ax.tick_params(labelsize=8)
    guardar_figura(fig, ruta)


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    pares = pares_correlacion()
    orden = etiqueta_par(pares).tolist()
    for ronda in rondas_elegidas():
        carpeta = carpeta_ronda(ronda) / f"{VENTANA_ANALISIS}h"
        salida = carpeta / "Correlacion"
        train = leer_datos(carpeta / "train_interpolado.xlsx")
        print(f"tipo_division: {TIPO_DIVISION} | {ronda} | ventana de {VENTANA_ANALISIS} h | "
              f"{len(train)} registros de train")

        por_global, por_dia = correlacion_global(train, pares), correlacion_diaria(train, pares)
        resumen = resumir_diaria(por_dia)
        hojas = {"Spearman_global": por_global, "Resumen_diario": resumen, "Spearman_diario": por_dia}
        guardar_excel(salida / f"Correlacion_train_{VENTANA_ANALISIS}h.xlsx",
                      {h: t.round({c: 3 for c in t.select_dtypes("float")}) for h, t in hojas.items()})

        graficar_resumen(por_global, "Spearman global", "Spearman global (train)", orden,
                         salida / "Spearman_global")
        graficar_resumen(resumen, "Mediana", "Mediana del Spearman diario (train)", orden,
                         salida / "Spearman_diario_mediana")
        for finca in por_dia["Finca"].unique():
            graficar_dias(por_dia, finca, orden, salida / f"Spearman_diario_{finca}")

        conteo = por_global[por_global["Resultado"] == "Redundante"].groupby("Finca", sort=False).size().to_dict()
        print(f"   {len(pares)} pares | redundantes por finca: {conteo}\n   Archivos en {salida}")
