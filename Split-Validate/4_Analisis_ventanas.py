# =============================================================================
# 4. ANALISIS DE CADA VENTANA E INTERPOLACION
# =============================================================================
# Cada variable se revisa en cada ventana, en este orden:
#     1. Completitud              > 50 % de registros con dato
#     2. Variabilidad             varianza distinta de 0
#     3. Alarma: outlier fisico   < 50 % de los registros con dato
#     4. Alarma: spike aislado    < 50 % de los registros con dato
# Si falla un criterio, la ventana se descarta. Si los cumple todos, los datos
# vacios, los spikes y los outliers fisicos se reemplazan por interpolacion lineal.
#
# Las otras alarmas (historica, cambio brusco, MAD y multivariable) van en su propia
# hoja y son solo informativas: no cambian la decision.
#
# Entrada: {3h, 6h, 8h, 12h}/{train, validacion, test}.xlsx
# Salida:  en cada carpeta, Analisis_ventanas_{N}h.xlsx (hojas Ventanas, Resumen y
#          Otras_alarmas) y {train, validacion, test}_interpolado.xlsx

import numpy as np
import pandas as pd

from config import (CONJUNTOS, CONSTANTE_VALIDA, MAX_OUTLIERS, MAX_SPIKES, MIN_COMPLETITUD, OTRAS_ALARMAS,
                    TIPO_DIVISION, UMBRAL_ROJO, VARIABLES_MAPPING, VENTANAS_HORAS)
from utilidades import carpeta_ronda, guardar_excel, leer_datos, rondas_elegidas
from Val_Clean_v2 import detectar_alarmas, otras_alarmas

CLAVES = ["Finca", "Conjunto", "Variable", "Ventana"]
MOTIVOS = ["Falta de datos", "Sin variabilidad", "Outlier fisico", "Spike"]


# =========================================================
# FUNCIONES
# =========================================================
def analizar_ventanas(x, ventana, tipo):
    """Evalua los cuatro criterios de una variable en cada ventana y decide.

    Args:
        x (pd.Series): Serie de una variable en una finca y un conjunto.
        ventana (pd.Series): Ventana de cada registro.
        tipo (str): Tipo de variable.

    Returns:
        tuple: (pd.DataFrame con una fila por ventana, pd.Series sin spikes ni outliers fisicos).
    """
    outlier, spike = detectar_alarmas(x, tipo)
    valido = x.mask(outlier | spike)
    con_dato = x.groupby(ventana).count()
    g = valido.groupby(ventana)
    minimo, maximo = g.min(), g.max()

    tabla = pd.DataFrame({
        "Completitud (%)": 100 * con_dato / x.groupby(ventana).size(),
        "Variabilidad (varianza)": g.var().mask(minimo == maximo, 0),
        "Alarma 1: Spike (%)": 100 * spike.groupby(ventana).sum() / con_dato.replace(0, np.nan),
        "Alarma 2: Outlier fisico (%)": 100 * outlier.groupby(ventana).sum() / con_dato.replace(0, np.nan),
    })
    constante = (minimo == maximo) & ~minimo.isin(CONSTANTE_VALIDA.get(tipo, ()))
    fallas = [tabla["Completitud (%)"] <= MIN_COMPLETITUD, constante,
              tabla["Alarma 2: Outlier fisico (%)"] >= MAX_OUTLIERS, tabla["Alarma 1: Spike (%)"] >= MAX_SPIKES]
    tabla["Motivo"] = np.select(fallas, MOTIVOS, default="")
    return tabla, valido


def interpolar(valido, ventana, descartada):
    """Interpolacion lineal en las ventanas aceptadas; las descartadas quedan vacias.

    Un hueco al borde de una ventana usa el dato de la ventana vecina solo si tambien fue aceptada.

    Args:
        valido (pd.Series): Serie sin spikes ni outliers fisicos.
        ventana (pd.Series): Ventana de cada registro.
        descartada (pd.Series): Booleano por ventana.

    Returns:
        pd.Series: Serie interpolada.
    """
    fuera = ventana.map(descartada).astype(bool)
    bloque = (fuera != fuera.shift()).cumsum()                 # ventanas seguidas con la misma decision
    return valido.mask(fuera).groupby(bloque).transform(lambda s: s.interpolate(limit_area="inside"))


def analizar_finca(df, variables):
    """Analiza e interpola todas las variables de una finca en un conjunto.

    Args:
        df (pd.DataFrame): Datos de una finca y un conjunto, ordenados por Time.
        variables (list): Variables con datos en la finca.

    Returns:
        tuple: (pd.DataFrame de ventanas, pd.DataFrame con las variables interpoladas).
    """
    df = df.copy()
    ventanas = []
    for variable in variables:
        tabla, valido = analizar_ventanas(df[variable], df["Ventana"], VARIABLES_MAPPING[variable])
        descartada = tabla["Motivo"] != ""
        df[variable] = interpolar(valido, df["Ventana"], descartada)

        vacio = valido.isna() & ~df["Ventana"].map(descartada).astype(bool)
        tabla["Registros interpolados"] = (vacio & df[variable].notna()).groupby(df["Ventana"]).sum()
        tabla["Registros sin interpolar"] = (vacio & df[variable].isna()).groupby(df["Ventana"]).sum()
        tabla["Decision ventana"] = np.select([descartada, tabla["Registros interpolados"] > 0],
                                              ["Descartar", "Interpolar"], default="Conservar")
        ventanas.append(tabla.reset_index().assign(Variable=variable))
    return pd.concat(ventanas, ignore_index=True), df


def contar_otras_alarmas(alarmas, datos, ventanas):
    """Registros con cada alarma informativa en cada ventana.

    Args:
        alarmas (dict): Salida de otras_alarmas.
        datos (pd.DataFrame): Datos con finca, Conjunto y Ventana.
        ventanas (pd.DataFrame): Tabla de ventanas, para agregar la decision.

    Returns:
        pd.DataFrame: Solo las ventanas con al menos una alarma.
    """
    grupo = [datos["finca"].rename("Finca"), datos["Conjunto"], datos["Ventana"]]
    conteo = pd.concat({a: marcas.groupby(grupo, sort=False).sum().rename_axis(columns="Variable").stack()
                        for a, marcas in alarmas.items()}, axis=1)
    conteo = conteo[conteo.sum(axis=1) > 0].astype(int).reset_index()
    conteo["Alarmas"] = [", ".join(a for a, n in zip(OTRAS_ALARMAS, fila) if n)
                         for fila in conteo[OTRAS_ALARMAS].to_numpy()]
    conteo = conteo.merge(ventanas[CLAVES + ["Fecha", "N ventana", "Decision ventana"]], on=CLAVES)
    return conteo[["Finca", "Conjunto", "Fecha", "Variable", "N ventana", "Ventana"] + OTRAS_ALARMAS
                  + ["Alarmas", "Decision ventana"]].rename(columns={a: f"{a} (registros)" for a in OTRAS_ALARMAS})


def resumir(ventanas):
    """Cuenta decisiones y motivos por finca, conjunto y variable.

    Args:
        ventanas (pd.DataFrame): Tabla de ventanas.

    Returns:
        pd.DataFrame: Una fila por finca, conjunto y variable.
    """
    grupo = ["Finca", "Conjunto", "Variable"]
    marcas = pd.concat([ventanas[grupo], pd.get_dummies(ventanas["Decision ventana"]).reindex(
        columns=["Conservar", "Interpolar", "Descartar"], fill_value=False), pd.get_dummies(
        ventanas["Motivo"]).reindex(columns=MOTIVOS, fill_value=False)], axis=1)
    resumen = marcas.groupby(grupo, sort=False).sum()
    resumen.insert(0, "Ventanas", ventanas.groupby(grupo, sort=False).size())
    resumen.insert(4, "% descartadas", (100 * resumen["Descartar"] / resumen["Ventanas"]).round(1))
    return resumen.reset_index()


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    for ronda in rondas_elegidas():
        print(f"tipo_division: {TIPO_DIVISION} | {ronda}")
        alarmas = None

        for horas in VENTANAS_HORAS:
            carpeta = carpeta_ronda(ronda) / f"{horas}h"
            datos = pd.concat([leer_datos(carpeta / f"{c}.xlsx").assign(Conjunto=c) for c in CONJUNTOS],
                              ignore_index=True)
            if alarmas is None:                                # no dependen del tamano de la ventana
                alarmas = otras_alarmas(datos)

            ventanas, interpolados = [], []
            for finca, d_finca in datos.groupby("finca", sort=False):
                variables = [v for v in VARIABLES_MAPPING if d_finca[v].notna().any()]
                sin_datos = [v for v in VARIABLES_MAPPING if v not in variables]
                if sin_datos and horas == VENTANAS_HORAS[0]:
                    print(f"   {finca}: sin ningun dato en {', '.join(sin_datos)}")

                for conjunto, d in d_finca.groupby("Conjunto", sort=False):
                    tabla, interpolado = analizar_finca(d, variables)
                    ventanas.append(tabla.assign(Finca=finca, Conjunto=conjunto))
                    interpolados.append(interpolado)

            ventanas = pd.concat(ventanas, ignore_index=True)
            ventanas["Fecha"] = ventanas["Ventana"].dt.normalize()
            ventanas["N ventana"] = ventanas["Ventana"].dt.hour // horas + 1
            ventanas = ventanas[["Finca", "Conjunto", "Fecha", "Variable", "N ventana", "Ventana", "Completitud (%)",
                                 "Variabilidad (varianza)", "Alarma 1: Spike (%)", "Alarma 2: Outlier fisico (%)",
                                 "Decision ventana", "Motivo", "Registros interpolados", "Registros sin interpolar"]]
            otras = contar_otras_alarmas(alarmas, datos, ventanas)
            guardar_excel(carpeta / f"Analisis_ventanas_{horas}h.xlsx",
                          {"Ventanas": ventanas.round({c: 2 for c in ventanas if c.endswith("(%)")}),
                           "Resumen": resumir(ventanas), "Otras_alarmas": otras},
                          resaltar={"Resumen": ("% descartadas", UMBRAL_ROJO)})

            interpolados = pd.concat(interpolados, ignore_index=True)
            interpolados[list(VARIABLES_MAPPING)] = interpolados[list(VARIABLES_MAPPING)].round(3)
            for conjunto in CONJUNTOS:
                d = interpolados[interpolados["Conjunto"] == conjunto].drop(columns="Conjunto")
                guardar_excel(carpeta / f"{conjunto}_interpolado.xlsx", {conjunto: d})

            conteo = ventanas["Decision ventana"].value_counts(normalize=True).mul(100).round(1).to_dict()
            print(f"   {horas}h: {len(ventanas)} ventanas | % {conteo} | con otras alarmas: {len(otras)}")
