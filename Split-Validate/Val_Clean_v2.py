# =============================================================================
# ALARMAS POR REGISTRO
# =============================================================================
# Mismos criterios de Val_Clean.py, aplicados a la serie completa.
#     detectar_alarmas  outlier fisico y spike aislado: deciden si la ventana se descarta
#     otras_alarmas     historica, cambio brusco, MAD y multivariable: solo informativas

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import (CONTAMINACION, MAX_CHANGE, OTRAS_ALARMAS, PERCENTILES, PREFIJOS_BASE, UMBRAL_MAD, VALID_RANGES,
                    VARIABLES_MAPPING, VENTANA_MAD)


def detectar_alarmas(x, tipo):
    """Marca los registros fuera del rango fisico y los spikes aislados.

    Un spike sube o baja mas de MAX_CHANGE y vuelve en el registro siguiente. Un registro
    fuera del rango fisico cuenta solo como outlier fisico.

    Args:
        x (pd.Series): Serie de una variable en malla de 30 min.
        tipo (str): Tipo de variable.

    Returns:
        tuple: (pd.Series outlier_fisico, pd.Series spike), booleanas.
    """
    minimo, maximo = VALID_RANGES.get(tipo, (-np.inf, np.inf))
    outlier_fisico = (x < minimo) | (x > maximo)

    umbral = MAX_CHANGE.get(tipo, np.inf)
    previo, siguiente = x.shift(1), x.shift(-1)
    spike = ((x - previo).abs() > umbral) & ((siguiente - x).abs() > umbral) & ((siguiente - previo).abs() <= umbral)
    return outlier_fisico, spike & ~outlier_fisico


def outliers_mad(x):
    """Outlier MAD usando solo los 48 valores validos anteriores.

    Args:
        x (pd.Series): Serie sin outliers fisicos ni spikes.

    Returns:
        np.ndarray: Booleano por registro.
    """
    salida = np.zeros(len(x), dtype=bool)
    posiciones = np.flatnonzero(x.notna())
    v = x.to_numpy()[posiciones]
    if len(v) <= VENTANA_MAD:
        return salida

    historia = np.lib.stride_tricks.sliding_window_view(v, VENTANA_MAD)[:-1]
    mediana = np.median(historia, axis=1)
    mad = np.median(np.abs(historia - mediana[:, None]), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = 0.6745 * np.abs(v[VENTANA_MAD:] - mediana) / mad
    salida[posiciones[VENTANA_MAD:]] = (mad > 0) & (z > UMBRAL_MAD)
    return salida


def ajustar_multivariable(train):
    """Isolation Forest de una base, ajustado con train.

    Args:
        train (pd.DataFrame): Variables de la base sin outliers fisicos ni spikes.

    Returns:
        tuple | None: (modelo, medianas) o None si no hay datos suficientes.
    """
    train = train.dropna(axis=1, how="all")
    train = train[train.notna().mean(axis=1) > 0.5]
    if len(train) < 100 or train.shape[1] < 2:
        return None
    medianas = train.median()
    modelo = IsolationForest(n_estimators=200, contamination=CONTAMINACION, random_state=42, n_jobs=-1)
    return modelo.fit(train.fillna(medianas)), medianas


def anomalia_multivariable(datos, ajuste):
    """Aplica el Isolation Forest a los registros con mas de la mitad de sus variables.

    Args:
        datos (pd.DataFrame): Variables sin outliers fisicos ni spikes.
        ajuste (tuple | None): Salida de ajustar_multivariable.

    Returns:
        np.ndarray: Booleano por registro.
    """
    salida = np.zeros(len(datos), dtype=bool)
    if ajuste is None:
        return salida
    modelo, medianas = ajuste
    x = datos[medianas.index]
    evaluar = (x.notna().mean(axis=1) > 0.5).to_numpy()
    if evaluar.any():
        salida[evaluar] = modelo.predict(x[evaluar].fillna(medianas)) == -1
    return salida


def otras_alarmas(datos):
    """Marca las cuatro alarmas informativas de cada registro y cada variable.

    Los percentiles y el Isolation Forest de una finca salen de su propio train; si la finca
    no tiene train (division por_finca), salen del train de las demas.

    Args:
        datos (pd.DataFrame): train, validacion y test con finca, Conjunto, Time y variables.

    Returns:
        dict: {alarma: pd.DataFrame booleano con el indice de datos y una columna por variable}.
    """
    datos = datos.sort_values(["finca", "Time"])
    limpio = pd.DataFrame(index=datos.index)
    cambio = pd.DataFrame(index=datos.index)
    mad = pd.DataFrame(index=datos.index)
    for v, tipo in VARIABLES_MAPPING.items():
        series = []
        for _, x in datos.groupby("finca", sort=False)[v]:
            outlier, spike = detectar_alarmas(x, tipo)
            series.append(x.mask(outlier | spike))
        limpio[v] = pd.concat(series)
        cambio[v] = pd.concat([x.diff().abs() > MAX_CHANGE.get(tipo, np.inf) for x in series])
        mad[v] = pd.concat([pd.Series(outliers_mad(x), index=x.index) for x in series])

    es_train = datos["Conjunto"] == "train"
    historica = pd.DataFrame(False, index=datos.index, columns=limpio.columns)
    multivariable = historica.copy()
    for finca, indice in datos.groupby("finca", sort=False).groups.items():
        propio = es_train & (datos["finca"] == finca)
        train, x = limpio[propio if propio.any() else es_train], limpio.loc[indice]
        p_inf, p_sup = train.quantile(PERCENTILES[0]), train.quantile(PERCENTILES[1])
        historica.loc[indice] = (x < p_inf) | (x > p_sup)

        for prefijos in PREFIJOS_BASE.values():
            columnas = [v for v in limpio if v.startswith(prefijos)]
            marca = anomalia_multivariable(x[columnas], ajustar_multivariable(train[columnas]))
            multivariable.loc[indice, columnas] = x[columnas].notna().mul(marca, axis=0)

    return dict(zip(OTRAS_ALARMAS, (historica, cambio, mad, multivariable)))
