# =============================================================================
# ALARMAS POR REGISTRO: OUTLIER FISICO Y SPIKE AISLADO
# =============================================================================
# Mismos criterios de Val_Clean.py, aplicados a la serie completa.

import numpy as np

from config import MAX_CHANGE, VALID_RANGES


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
