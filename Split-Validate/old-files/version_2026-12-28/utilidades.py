# =============================================================================
# LECTURA Y ESCRITURA COMPARTIDA POR LOS SCRIPTS
# =============================================================================
import pandas as pd

from config import DIR_DIVISION, FRECUENCIA, RONDA, TIPO_DIVISION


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
                ws.column_dimensions[celda.column_letter].width = max(17, min(len(str(celda.value)) + 3, 32))
