# =============================================================================
# LECTURA Y ESCRITURA COMPARTIDA POR LOS SCRIPTS
# =============================================================================
import re

import matplotlib.pyplot as plt
import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import PatternFill

from config import DIR_DIVISION, EQUIVALENCIA_PROFUNDIDAD, FRECUENCIA, RONDA, TIPO_DIVISION


def carpeta_ronda(ronda):
    """Carpeta con los archivos train, validacion y test de una ronda.

    Args:
        ronda (str): Nombre de la ronda, p. ej. "ronda_01".

    Returns:
        Path: DIR_DIVISION en "temporal" (una sola ronda) o DIR_DIVISION/ronda en "por_finca".
    """
    return DIR_DIVISION if TIPO_DIVISION == "temporal" else DIR_DIVISION / ronda


def rondas_elegidas():
    """Rondas que procesan los scripts 3 a 5, segun RONDA.

    Returns:
        list: ["ronda_01"] en "temporal"; en "por_finca", la ronda elegida o todas.
    """
    ruta = DIR_DIVISION / "tipo_division.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecute 2_Division_datos.py con esta configuracion.")

    rondas = pd.read_csv(ruta)["ronda"].unique().tolist()
    if TIPO_DIVISION == "temporal" or RONDA == "todas":
        return rondas
    if RONDA not in rondas:
        raise ValueError(f"RONDA '{RONDA}' no existe. Opciones: {rondas} o 'todas'.")
    return [RONDA]


def leer_datos(ruta):
    """Lee un Excel de datos y deja la hora exacta en la malla de 30 min.

    Args:
        ruta (Path): Archivo de entrada.

    Returns:
        pd.DataFrame: Datos con la columna Time como fecha.
    """
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecute los scripts anteriores con esta configuracion.")
    df = pd.read_excel(ruta)
    df["Time"] = pd.to_datetime(df["Time"]).dt.round(FRECUENCIA)
    return df


def guardar_excel(ruta, hojas, resaltar=None):
    """Guarda una o varias tablas en un Excel con filtros y encabezado fijo.

    Args:
        ruta (Path): Archivo de salida.
        hojas (dict): {nombre de hoja: pd.DataFrame}.
        resaltar (dict | None): {nombre de hoja: (columna, umbral)}; pinta de rojo los valores mayores al umbral.

    Returns:
        None
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    rojo = PatternFill("solid", bgColor="FF7C80")
    with pd.ExcelWriter(ruta, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm") as writer:
        for nombre, tabla in hojas.items():
            tabla.to_excel(writer, sheet_name=nombre, index=False)
            ws = writer.sheets[nombre]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for celda in ws[1]:
                ws.column_dimensions[celda.column_letter].width = max(17, min(len(str(celda.value)) + 3, 32))
                if resaltar and nombre in resaltar and celda.value == resaltar[nombre][0] and len(tabla):
                    rango = f"{celda.column_letter}2:{celda.column_letter}{len(tabla) + 1}"
                    regla = CellIsRule(operator="greaterThan", formula=[str(resaltar[nombre][1])], fill=rojo)
                    ws.conditional_formatting.add(rango, regla)


def guardar_figura(fig, ruta):
    """Guarda una figura en PNG y SVG y la cierra.

    Args:
        fig (matplotlib.figure.Figure): Figura.
        ruta (Path): Archivo de salida sin extension.

    Returns:
        None
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(ruta.with_name(f"{ruta.name}.{extension}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def profundidad(variable):
    """Profundidad de una variable, con CropX llevada a la de la 7in1 (41 -> 40 y 66 -> 60).

    Args:
        variable (str): Nombre de la variable, p. ej. "cx_Moisture 41" o "top_ph_20cm_mean".

    Returns:
        int | None: 20, 40 o 60; None si la variable no tiene profundidad.
    """
    numero = re.search(r"\d+", variable)
    if numero is None:
        return None
    return EQUIVALENCIA_PROFUNDIDAD.get(int(numero.group()), int(numero.group()))
