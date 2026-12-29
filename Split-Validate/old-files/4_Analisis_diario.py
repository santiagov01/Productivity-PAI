# =============================================================================
# 4. ANALISIS DIARIO POR VENTANAS
# =============================================================================
# Cada variable se revisa en ventanas de 3, 6, 8 o 12 h:
#     1. Presencia de datos        > 50 %, si no: descartar
#     2. Variabilidad (CV y std)   sin variacion: descartar
#     3. Anomalias                 spike y fisica se corrigen (interpolacion lineal);
#                                  historica, cambio brusco, MAD y multivariable se informan
#     4. Spearman                  profundidades (train y validacion), 7in1 vs CropX (solo train)
#     5. Rango optimo              horas fuera, ventanas completas fuera y desviacion
#
# Lo que se aprende de los datos (P1-P99 e Isolation Forest) sale solo de train.
#
# Entrada: train, validacion y test.xlsx, tipo_division.csv y Decision_fincas.xlsx
# Salida:  en la carpeta de la ronda, Analisis_{ventana}h/:
#          Informe_{finca}.xlsx y {train, validacion, test}_limpio.xlsx

from itertools import combinations

import numpy as np
import pandas as pd

from config import (CONJUNTOS, DIR_DIVISION, EQUIVALENCIA_CROPX, FLAGS, FRECUENCIA, HORAS_REGISTRO, MAX_ANOMALIAS,
                    MAX_CORTE_RACHA, MENSAJES_ADVERTENCIA, MIN_PRESENCIA, MIN_PUNTOS_SPEARMAN, PERCENTILES,
                    PREFIJOS_BASE, RANGOS_OPTIMOS, RANGOS_OPTIMOS_DIARIOS, RONDA, TIPO_DIVISION, UMBRAL_SOL,
                    UMBRAL_SPEARMAN, VARIABLES_MAPPING, VENTANA_HORAS)
from utilidades import carpeta_ronda, guardar_conjuntos, guardar_excel, leer_conjunto, leer_tipo_division
from Val_Clean_v2 import ajustar_multivariable, anomalia_multivariable, anomalias_corregibles, marcar_anomalias

ANOMALIAS = list(FLAGS.values())


# =========================================================
# 1, 2 Y 3. INFORME Y LIMPIEZA POR VENTANA
# =========================================================
def analizar_variable(x, base, marcas, claves, tipo):
    """Completitud, variabilidad, anomalias y decision de cada ventana de una variable.

    Args:
        x (pd.Series): Serie original.
        base (pd.Series): Serie sin fisicas ni spikes.
        marcas (pd.DataFrame): Una columna booleana por anomalia.
        claves (pd.DataFrame): Columnas Conjunto y Ventana de cada registro.
        tipo (str): Tipo de variable.

    Returns:
        tuple: (pd.DataFrame informe por ventana, pd.Series serie limpia).
    """
    grupo = [claves["Conjunto"], claves["Ventana"]]
    g = base.groupby(grupo, sort=False)
    inf = pd.DataFrame({"Registros esperados": x.groupby(grupo, sort=False).size(),
                        "Registros presentes": x.groupby(grupo, sort=False).count(),
                        "Registros reales": g.count(),
                        "Media": g.mean(), "Std": g.std(), "Minimo": g.min(), "Maximo": g.max()})
    inf[[f"n {a}" for a in ANOMALIAS]] = marcas.groupby(grupo, sort=False).sum().to_numpy()

    presentes = inf["Registros presentes"].replace(0, np.nan)
    inf["Completitud %"] = 100 * inf["Registros presentes"] / inf["Registros esperados"]
    inf["% real"] = 100 * inf["Registros reales"] / inf["Registros esperados"]
    inf["% Fisica"] = (100 * inf["n Fisica"] / presentes).fillna(0)
    inf["% Spike"] = (100 * inf["n Spike"] / presentes).fillna(0)
    inf["CV %"] = 100 * inf["Std"] / inf["Media"].abs().replace(0, np.nan)

    # ----- Decision: primer criterio que falla
    constante = inf["Registros reales"].ge(2) & (inf["Maximo"] == inf["Minimo"])
    if tipo == "radiation":
        constante &= inf["Maximo"] > 0                     # radiacion 0 de noche es normal, no una falla
    inf.loc[inf["Maximo"] == inf["Minimo"], ["Std", "CV %"]] = 0
    condiciones = [inf["Completitud %"] <= MIN_PRESENCIA, inf["% Fisica"] >= MAX_ANOMALIAS,
                   inf["% Spike"] >= MAX_ANOMALIAS, inf["% real"] <= MIN_PRESENCIA, constante]
    motivos = ["Falta de datos", "Anomalia fisica", "Spikes", "Mas datos sinteticos que reales", "Sin variabilidad"]
    inf["Motivo descarte"] = np.select(condiciones, motivos, default="")
    descartada = inf["Motivo descarte"] != ""

    # ----- Correccion: interpolacion lineal dentro de cada conjunto y de ventanas aceptadas
    fuera = pd.MultiIndex.from_frame(claves[["Conjunto", "Ventana"]]).isin(inf.index[descartada])
    valida = base.mask(fuera)
    vacio = valida.isna()
    hueco = vacio.groupby((vacio != vacio.shift()).cumsum()).transform("size")
    limpia = valida.groupby(claves["Conjunto"], sort=False).transform(
        lambda s: s.interpolate(method="linear", limit_area="inside"))
    limpia = limpia.where(~vacio | (hueco <= VENTANA_HORAS / HORAS_REGISTRO / 2)).mask(fuera)

    imputados = (limpia.notna() & vacio).groupby(grupo, sort=False).sum()
    inf["Registros imputados"] = imputados
    inf["Registros sin imputar"] = np.where(descartada, 0, inf["Registros esperados"]
                                            - inf["Registros reales"] - imputados)
    inf["Decision"] = np.select([descartada, imputados > 0, inf["Registros sin imputar"] > 0],
                                ["Descartar", "Imputar", "Conservar con huecos"], default="Conservar")

    # ----- Alarma (4 causas); el resto de anomalias solo se informa
    causas = {"Falta de datos": inf["Completitud %"] <= MIN_PRESENCIA, "Sin variabilidad": constante,
              "Pico aislado": inf["n Spike"] > 0, "Anomalia fisica": inf["n Fisica"] > 0}
    inf["Alarma"] = [", ".join(c for c, si in zip(causas, fila) if si)
                     for fila in np.column_stack(list(causas.values()))]
    otras = [a for a in ANOMALIAS if a not in ("Fisica", "Spike")]
    inf["Otras anomalias"] = [", ".join(a for a, n in zip(otras, fila) if n > 0)
                              for fila in inf[[f"n {a}" for a in otras]].to_numpy()]
    return inf, limpia


# =========================================================
# 5. RANGO OPTIMO
# =========================================================
def rango_optimo(limpia, claves, tipo, ventanas):
    """Horas fuera de optimo, ventanas completas fuera (acumuladas) y desviacion.

    Las ventanas descartadas no suman ni cortan la racha, salvo que el tramo sin
    evaluar supere MAX_CORTE_RACHA horas.

    Args:
        limpia (pd.Series): Serie limpia.
        claves (pd.DataFrame): Columnas Conjunto y Ventana.
        tipo (str): Tipo de variable.
        ventanas (pd.MultiIndex): Ventanas del informe.

    Returns:
        pd.DataFrame: Columnas de rango optimo, alineadas con el informe.
    """
    columnas = ["Optimo min", "Optimo max", "Horas fuera optimo", "Desviacion optimo", "Ventana fuera optimo",
                "Ventanas fuera acumuladas", "Advertencia"]
    if tipo not in RANGOS_OPTIMOS:
        return pd.DataFrame(index=ventanas, columns=columnas)

    minimo, maximo = RANGOS_OPTIMOS[tipo]
    grupo = [claves["Conjunto"], claves["Ventana"]]
    exceso = (minimo - limpia).clip(lower=0) + (limpia - maximo).clip(lower=0)      # distancia al limite violado
    fuera = exceso > 0
    n = limpia.groupby(grupo, sort=False).count()
    n_fuera = fuera.groupby(grupo, sort=False).sum()
    n_bajo = (limpia < minimo).groupby(grupo, sort=False).sum()

    r = pd.DataFrame({"Optimo min": minimo, "Optimo max": maximo,
                      "Horas fuera optimo": (n_fuera * HORAS_REGISTRO).where(n > 0),
                      "Desviacion optimo": exceso.where(fuera).groupby(grupo, sort=False).mean()}, index=ventanas)
    completa = (n > 0) & (n_fuera == n)
    r["Ventana fuera optimo"] = np.where(n == 0, "Sin evaluar", np.where(completa, "Si", "No"))

    # ----- Racha de ventanas completas fuera de optimo
    evaluadas = r.index[n > 0]
    e = pd.DataFrame({"conjunto": evaluadas.get_level_values(0), "t": evaluadas.get_level_values(1),
                      "si": completa[n > 0].to_numpy()}, index=evaluadas)
    salto = e.groupby("conjunto", sort=False)["t"].diff() > pd.Timedelta(hours=MAX_CORTE_RACHA + VENTANA_HORAS)
    corte = (~e["si"] | salto | (e["conjunto"] != e["conjunto"].shift())).cumsum()
    r["Ventanas fuera acumuladas"] = e["si"].astype(int).groupby(corte).cumsum().reindex(ventanas)

    sentido = np.where(n_bajo == n_fuera, "low", np.where(n_bajo == 0, "high", ""))
    r["Advertencia"] = [MENSAJES_ADVERTENCIA.get(f"{tipo}_{s}", "Alterna entre bajo y alto.") if c else ""
                        for s, c in zip(sentido, completa)]
    return r[columnas]


def indicadores_diarios(limpias, claves, tiempo):
    """Indicadores que config.py define por dia: radiacion maxima y acumulada, horas de sol y delta termico.

    Solo se calculan en dias con al menos el 90 % de los registros limpios.

    Args:
        limpias (pd.DataFrame): Series limpias de la finca.
        claves (pd.DataFrame): Columna Conjunto.
        tiempo (pd.Series): Fecha de cada registro.

    Returns:
        pd.DataFrame: Conjunto, Fecha, Indicador, Valor, limites y estado.
    """
    grupo = [claves["Conjunto"], tiempo.dt.normalize().rename("Fecha")]
    minimo = 0.9 * 24 / HORAS_REGISTRO
    rad, aire = limpias["radiation"], limpias["air_temperature"]
    dia = tiempo.dt.hour.between(6, 17)
    g_rad = rad.groupby(grupo, sort=False)
    ok_rad = g_rad.count() >= minimo
    ok_aire = aire.groupby(grupo, sort=False).count() >= minimo

    tabla = pd.DataFrame({
        "Maxradiation": g_rad.max().where(ok_rad),
        "Acumradiation": (g_rad.sum() * HORAS_REGISTRO).where(ok_rad),
        "HoraSol": ((rad >= UMBRAL_SOL).groupby(grupo, sort=False).sum() * HORAS_REGISTRO).where(ok_rad),
        "deltaTemp": (aire.where(dia).groupby(grupo, sort=False).mean()
                      - aire.where(~dia).groupby(grupo, sort=False).mean()).where(ok_aire)})
    largo = tabla.rename_axis(columns="Indicador").stack().dropna().rename("Valor").reset_index()
    largo["Optimo min"] = largo["Indicador"].map(lambda i: RANGOS_OPTIMOS_DIARIOS[i][0])
    largo["Optimo max"] = largo["Indicador"].map(lambda i: RANGOS_OPTIMOS_DIARIOS[i][1])
    largo["Estado"] = np.select([largo["Valor"] < largo["Optimo min"], largo["Valor"] > largo["Optimo max"]],
                                ["Bajo", "Alto"], default="Optimo")
    return largo


# =========================================================
# 4. SPEARMAN
# =========================================================
def pares_spearman(cat):
    """Pares a comparar y conjuntos en los que se evalua cada uno.

    Args:
        cat (pd.DataFrame): Catalogo de variables.

    Returns:
        list: Tuplas (analisis, tipo, variable A, variable B, conjuntos).
    """
    pares = []
    suelo = cat[cat["base"] != "Ambiente"]
    for (base, tipo), g in suelo.groupby(["base", "tipo"], sort=False):
        for a, b in combinations(g.sort_values("profundidad").index, 2):
            pares.append((f"Profundidad {base}", tipo, a, b, ("train", "validacion")))
    for a, fila in suelo[suelo["base"] == "7in1"].iterrows():
        igual = suelo[(suelo["base"] == "CropX") & (suelo["tipo"] == fila["tipo"])
                      & (suelo["profundidad"] == EQUIVALENCIA_CROPX[fila["profundidad"]])]
        pares += [("7in1 vs CropX", fila["tipo"], a, b, ("train",)) for b in igual.index]
    return pares


def analizar_spearman(reales, claves, cat):
    """Spearman por ventana y global de cada par, con datos reales (sin imputar).

    Args:
        reales (pd.DataFrame): Series sin anomalias corregibles, sin ventanas descartadas ni imputados.
        claves (pd.DataFrame): Columnas Conjunto y Ventana.
        cat (pd.DataFrame): Catalogo de variables.

    Returns:
        tuple: (pd.DataFrame global por par y conjunto, pd.DataFrame por ventana).
    """
    globales, por_ventana = [], []
    for analisis, tipo, a, b, conjuntos in pares_spearman(cat):
        for conjunto in conjuntos:
            en = claves["Conjunto"] == conjunto
            p = reales.loc[en, [a, b]].set_axis(["A", "B"], axis=1).dropna()
            info = {"Conjunto": conjunto, "Analisis": analisis, "Tipo": tipo, "Variable A": a, "Variable B": b}
            rho = p["A"].corr(p["B"], method="spearman") if len(p) >= 48 and p.nunique().min() > 1 else np.nan

            # ----- Por ventana: Pearson de los rangos
            v = claves.loc[p.index, "Ventana"]
            r = p.groupby(v).rank()
            d = r - r.groupby(v).transform("mean")
            s = pd.DataFrame({"ab": d["A"] * d["B"], "aa": d["A"] ** 2, "bb": d["B"] ** 2}).groupby(v).sum()
            n = p.groupby(v).size()
            norma = np.sqrt(s["aa"] * s["bb"]).replace(0, np.nan)
            w = pd.DataFrame({"Pares": n, "Spearman": s["ab"] / norma})
            w = w[w["Pares"] >= MIN_PUNTOS_SPEARMAN].dropna().reset_index()
            w["Supera umbral"] = np.where(w["Spearman"] > UMBRAL_SPEARMAN, "Si", "No")
            por_ventana.append(w.assign(**info))

            globales.append({**info, "Pares": len(p), "Spearman global": rho, "Ventanas evaluadas": len(w),
                             "% ventanas sobre umbral": 100 * (w["Spearman"] > UMBRAL_SPEARMAN).mean(),
                             "Resultado": "Sin datos" if pd.isna(rho) else
                                          "Redundante" if rho > UMBRAL_SPEARMAN else "No redundante"})
    ventanas = pd.concat(por_ventana, ignore_index=True)
    return pd.DataFrame(globales), ventanas[["Conjunto", "Analisis", "Tipo", "Variable A", "Variable B",
                                             "Ventana", "Pares", "Spearman", "Supera umbral"]]


# =========================================================
# RESUMENES
# =========================================================
def resumir(informe, por):
    """Cuenta ventanas y horas de cada situacion.

    Args:
        informe (pd.DataFrame): Informe por ventana.
        por (list): Columnas de agrupacion.

    Returns:
        pd.DataFrame: Una fila por grupo.
    """
    sin_variar = informe["Alarma"].str.contains("Sin variabilidad")
    t = informe.assign(
        descartada=informe["Decision"] == "Descartar", imputada=informe["Decision"] == "Imputar",
        sin_datos=informe["Alarma"].str.contains("Falta de datos"), sin_variar=sin_variar,
        horas_sin_variar=np.where(sin_variar, informe["Registros esperados"] * HORAS_REGISTRO, 0),
        optimo=informe["Ventana fuera optimo"] == "Si")
    return t.groupby(por, sort=False).agg(**{
        "Ventanas": ("Ventana", "size"), "Ventanas descartadas": ("descartada", "sum"),
        "Ventanas imputadas": ("imputada", "sum"), "Ventanas sin datos": ("sin_datos", "sum"),
        "Ventanas sin variabilidad": ("sin_variar", "sum"), "Horas sin variabilidad": ("horas_sin_variar", "sum"),
        "Registros imputados": ("Registros imputados", "sum"),
        **{f"n {a}": (f"n {a}", "sum") for a in ANOMALIAS},
        "Horas fuera optimo": ("Horas fuera optimo", "sum"), "Ventanas fuera optimo": ("optimo", "sum"),
        "Racha maxima fuera optimo": ("Ventanas fuera acumuladas", "max")}).reset_index()


# =========================================================
# CARGA DE LA RONDA
# =========================================================
def cargar_ronda(ronda):
    """Lee train, validacion y test de una ronda y aplica la decision del script 3.

    Args:
        ronda (str): Nombre de la ronda.

    Returns:
        tuple: (pd.DataFrame datos, pd.DataFrame tipo_division de la ronda sin fincas descartadas).
    """
    ruta_decision = DIR_DIVISION / "Decision_fincas.xlsx"
    if not ruta_decision.exists():
        raise FileNotFoundError(f"No existe {ruta_decision}. Ejecute 3_Decision_fincas.py con esta configuracion.")
    decision = pd.read_excel(ruta_decision, sheet_name="Decision").set_index("finca")
    fuera = decision.index[decision["Decision"] == "Descartar finca"]

    tipo_division = leer_tipo_division()
    tipo_division = tipo_division[tipo_division["ronda"] == ronda]
    if tipo_division.empty:
        raise ValueError(f"La ronda '{ronda}' no existe en tipo_division.csv.")
    evaluadas = tipo_division.loc[tipo_division["conjunto"] != "train", "finca"]
    if TIPO_DIVISION == "por_finca" and evaluadas.isin(fuera).any():
        raise ValueError(f"{ronda} evalua una finca descartada ({', '.join(fuera)}). Elija otra RONDA.")

    datos = pd.concat([leer_conjunto(ronda, c) for c in CONJUNTOS], ignore_index=True)
    for finca, bases in decision["Bases descartadas"].dropna().items():
        for base in bases.split(", "):
            columnas = [c for c in datos if c.startswith(PREFIJOS_BASE[base])]
            datos.loc[datos["finca"] == finca, columnas] = np.nan
    return datos[~datos["finca"].isin(fuera)], tipo_division[~tipo_division["finca"].isin(fuera)]


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    if VENTANA_HORAS not in (3, 6, 8, 12):
        raise ValueError("VENTANA_HORAS debe ser 3, 6, 8 o 12.")

    ronda = RONDA if TIPO_DIVISION == "por_finca" else "ronda_01"
    dir_analisis = carpeta_ronda(ronda) / f"Analisis_{VENTANA_HORAS}h"
    datos, tipo_division = cargar_ronda(ronda)
    cat = pd.DataFrame.from_dict(VARIABLES_MAPPING, orient="index", columns=["base", "tipo", "profundidad"])
    print(f"tipo_division: {TIPO_DIVISION} | {ronda} | ventana de {VENTANA_HORAS} h")

    # ----- Datos de cada finca: malla completa del periodo, conjunto y ventana de cada registro
    fincas = {}
    for finca, tramos in tipo_division.groupby("finca", sort=False):
        malla = pd.date_range(tramos["inicio"].min(), tramos["fin"].max(), freq=FRECUENCIA,
                              inclusive="left", name="Time")
        d = datos[datos["finca"] == finca].set_index("Time").reindex(malla).reset_index()
        claves = pd.DataFrame({"Conjunto": "", "Ventana": d["Time"].dt.floor(f"{VENTANA_HORAS}h")})
        for _, t in tramos.iterrows():
            claves.loc[(d["Time"] >= t["inicio"]) & (d["Time"] < t["fin"]), "Conjunto"] = t["conjunto"]

        variables = [v for v in cat.index if d[v].notna().any()]
        corregibles = {v: anomalias_corregibles(d[v], cat.loc[v, "tipo"]) for v in variables}
        base = pd.DataFrame({v: d[v].mask(corregibles[v][0] | corregibles[v][1]) for v in variables})
        fincas[finca] = {"d": d, "claves": claves, "variables": variables, "corregibles": corregibles, "base": base}

    # ----- Ajuste con train: propio de cada finca o, si no tiene train, con el de las demas
    trains = {f: r["base"][r["claves"]["Conjunto"] == "train"] for f, r in fincas.items()}
    trains = {f: t for f, t in trains.items() if len(t)}
    trains["todas"] = pd.concat(trains.values(), ignore_index=True)
    bases = {b: cat.index[cat["base"] == b] for b in ("7in1", "CropX")}
    ajustes = {f: {"percentiles": t.quantile(list(PERCENTILES)),
                   **{b: ajustar_multivariable(t[t.columns.intersection(cols)]) for b, cols in bases.items()}}
               for f, t in trains.items() if f == "todas" or f in fincas}

    # ----- Analisis de cada finca
    limpios = []
    for finca, r in fincas.items():
        d, claves, base = r["d"], r["claves"], r["base"]
        ajuste = ajustes.get(finca, ajustes["todas"])
        multi = {b: anomalia_multivariable(base.reindex(columns=cat.index), ajuste[b]) for b in bases}

        informes, limpias = [], {}
        for v in r["variables"]:
            tipo, b = cat.loc[v, "tipo"], cat.loc[v, "base"]
            fisica, spike = r["corregibles"][v]
            percentiles = ajuste["percentiles"][v] if v in ajuste["percentiles"] else (np.nan, np.nan)
            marcas = marcar_anomalias(base[v], fisica, spike, tipo, percentiles, multi.get(b, False))

            inf, limpias[v] = analizar_variable(d[v], base[v], marcas, claves, tipo)
            inf = inf.join(rango_optimo(limpias[v], claves, tipo, inf.index)).reset_index()
            inf.insert(0, "Finca", finca)
            inf.insert(2, "Variable", v)
            informes.append(inf)

        informe = pd.concat([i.astype({"Horas fuera optimo": float, "Desviacion optimo": float,
                                       "Ventanas fuera acumuladas": float, "Optimo min": float, "Optimo max": float})
                             for i in informes], ignore_index=True)
        informe.insert(3, "Fecha", informe["Ventana"].dt.normalize())
        limpias = pd.DataFrame(limpias)
        reales = limpias.where(base[limpias.columns].notna())
        rho_global, rho_ventana = analizar_spearman(reales.reindex(columns=cat.index), claves, cat)

        id_ventana = ["Finca", "Conjunto", "Variable", "Ventana"]
        alarmas = informe.loc[informe["Alarma"] != "", id_ventana + ["Alarma", "Decision", "Motivo descarte",
                              "Completitud %", "CV %", "n Fisica", "n Spike"]]
        hojas = {"Resumen": resumir(informe, ["Finca", "Conjunto", "Variable"]),
                 "Informe_ventanas": informe, "Alarmas": alarmas,
                 "Resumen_24h": resumir(informe, ["Finca", "Conjunto", "Variable", "Fecha"]),
                 "Spearman_global": rho_global, "Spearman_ventana": rho_ventana}
        if {"radiation", "air_temperature"} <= set(limpias):
            hojas["Indicadores_diarios"] = indicadores_diarios(limpias, claves, d["Time"])
        guardar_excel(dir_analisis / f"Informe_{finca}.xlsx",
                      {h: t.round({c: 3 for c in t.select_dtypes("number")}) for h, t in hojas.items()})

        limpias.insert(0, "finca", finca)
        limpias.insert(1, "conjunto", claves["Conjunto"])
        limpias.insert(2, "Time", d["Time"])
        limpios.append(limpias)

        conteo = informe["Decision"].value_counts(normalize=True).mul(100).round(1).to_dict()
        print(f"{finca:<19} {len(informe):>6} ventanas | {conteo} | con alarma: {len(alarmas)}")

    # ----- Datos limpios, un archivo por conjunto
    limpios = pd.concat(limpios, ignore_index=True)
    limpios = limpios[["finca", "conjunto", "Time"] + [v for v in cat.index if v in limpios]]
    guardar_conjuntos({c: limpios[limpios["conjunto"] == c].drop(columns="conjunto") for c in CONJUNTOS},
                      dir_analisis, "_limpio")
    print(f"\nArchivos en {dir_analisis}")
