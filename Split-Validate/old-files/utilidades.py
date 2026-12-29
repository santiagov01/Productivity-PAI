# =============================================================================
# LECTURA Y ESCRITURA COMPARTIDA POR LOS SCRIPTS
# =============================================================================
import pandas as pd

from config import CONJUNTOS, DIR_DIVISION, FRECUENCIA, TIPO_DIVISION


def carpeta_ronda(ronda):
    """Carpeta con los archivos train, validacion y test de una ronda.

    Args:
        ronda (str): Nombre de la ronda, p. ej. "ronda_01".

    Returns:
        Path: DIR_DIVISION en "temporal" (una sola ronda) o DIR_DIVISION/ronda en "por_finca".
    """
    return DIR_DIVISION if TIPO_DIVISION == "temporal" else DIR_DIVISION / ronda


def leer_conjunto(ronda, conjunto):
    """Lee el archivo de un conjunto.

    Args:
        ronda (str): Nombre de la ronda.
        conjunto (str): "train", "validacion" o "test".

    Returns:
        pd.DataFrame: Columnas finca, Time y variables.
    """
    df = pd.read_excel(carpeta_ronda(ronda) / f"{conjunto}.xlsx")
    df["Time"] = pd.to_datetime(df["Time"]).dt.round(FRECUENCIA)
    return df


def leer_tipo_division():
    """Lee la tabla de la division: ronda, finca, conjunto, inicio y fin.

    Returns:
        pd.DataFrame: Tabla creada por el script 2.
    """
    ruta = DIR_DIVISION / "tipo_division.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecute 2_Division_datos.py con esta configuracion.")
    return pd.read_csv(ruta, parse_dates=["inicio", "fin"])


def guardar_excel(ruta, hojas):
    """Guarda una o varias tablas en un Excel con filtros y encabezado fijo.

    Args:
        ruta (Path): Archivo de salida.
        hojas (dict): {nombre de hoja: pd.DataFrame}.

    Returns:
        None
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(ruta, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm") as writer:
        for nombre, tabla in hojas.items():
            tabla.to_excel(writer, sheet_name=nombre, index=False)
            ws = writer.sheets[nombre]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for celda in ws[1]:
                ws.column_dimensions[celda.column_letter].width = max(17, min(len(str(celda.value)) + 3, 28))


def guardar_conjuntos(datos, carpeta, sufijo=""):
    """Guarda train, validacion y test en archivos separados.

    Args:
        datos (dict): {conjunto: pd.DataFrame}.
        carpeta (Path): Carpeta de salida.
        sufijo (str): Texto que se agrega al nombre, p. ej. "_limpio".

    Returns:
        None
    """
    for conjunto in CONJUNTOS:
        guardar_excel(carpeta / f"{conjunto}{sufijo}.xlsx", {conjunto: datos[conjunto]})
