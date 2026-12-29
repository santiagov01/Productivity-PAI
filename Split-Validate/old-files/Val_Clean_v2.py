# =============================================================================
# DETECCION DE ANOMALIAS POR REGISTRO
# =============================================================================
# Mismos criterios de Val_Clean.py, aplicados a la serie completa y no solo al
# ultimo registro. Primero se separan fisicas y spikes; las demas pruebas se
# calculan sin ellos, asi un spike no se cuenta tambien como cambio brusco.
# P1-P99 y el Isolation Forest se ajustan solo con train.

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import CONTAMINACION, FLAGS, MAX_CHANGE, UMBRAL_MAD, VALID_RANGES, VENTANA_MAD


def anomalias_corregibles(x, tipo):
    """Anomalia fisica (fuera del rango del sensor) y spike aislado.

    Args:
        x (pd.Series): Serie de una variable en malla de 30 min.
        tipo (str): Tipo de variable.

    Returns:
        tuple: (np.ndarray fisica, np.ndarray spike), booleanos.
    """
    minimo, maximo = VALID_RANGES.get(tipo, (-np.inf, np.inf))
    fisica = (x < minimo) | (x > maximo)

    umbral = MAX_CHANGE.get(tipo, np.inf)
    previo, siguiente = x.shift(1), x.shift(-1)
    spike = ((x - previo).abs() > umbral) & ((siguiente - x).abs() > umbral) & ((siguiente - previo).abs() <= umbral)
    return fisica.to_numpy(), (spike & ~fisica).to_numpy()


def outliers_mad(x):
    """Outlier MAD usando solo los 48 valores validos anteriores.

    Args:
        x (pd.Series): Serie sin fisicas ni spikes.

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
        train (pd.DataFrame): Variables de la base sin fisicas ni spikes.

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
        datos (pd.DataFrame): Variables sin fisicas ni spikes.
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


def marcar_anomalias(base, fisica, spike, tipo, percentiles, multivariable):
    """Reune las seis pruebas de una variable, una columna por anomalia.

    Args:
        base (pd.Series): Serie sin fisicas ni spikes.
        fisica (np.ndarray): Marca de anomalia fisica.
        spike (np.ndarray): Marca de spike.
        tipo (str): Tipo de variable.
        percentiles (tuple): (P1, P99) de train.
        multivariable (np.ndarray | bool): Marca del Isolation Forest de su base.

    Returns:
        pd.DataFrame: Columnas booleanas con los nombres de FLAGS.
    """
    p_inf, p_sup = percentiles
    return pd.DataFrame({"Fisica": fisica, "Historica": (base < p_inf) | (base > p_sup), "Spike": spike,
                         "Cambio brusco": base.diff().abs() > MAX_CHANGE.get(tipo, np.inf),
                         "MAD": outliers_mad(base), "Multivariable": multivariable & base.notna()},
                        index=base.index)[list(FLAGS.values())]
