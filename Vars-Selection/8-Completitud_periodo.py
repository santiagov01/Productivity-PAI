# Librerias
import os
import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter
from config import *

# =============================================================================
# PARAMETROS AJUSTABLES
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"                     # donde estan los {finca}_3Sincronizado.xlsx
carpeta_salida = carpeta / "Completitud"
archivo_salida = carpeta_salida / "Completitud_periodo_reporte.xlsx"

fincas = FINCAS_POR_NOMBRE

FECHA_INICIO = "2025-10-21"     # primer dia del periodo de reporte (incluido)
FECHA_FIN = "2026-10-21"        # ultimo dia del periodo de reporte (incluido completo)
FRECUENCIA = "30min"            # malla del sincronizado -> 48 registros por dia
MIN_REGISTROS_DIA = 1           # registros minimos para contar un dia como "reportado"

# Sensor de cada columna segun su prefijo; las demas son de la telemetria fija (7in1 + ambiente)
PREFIJOS_SENSOR = {"cx_": "CropX", "sis_": "Sistema"}
SENSOR_SIN_PREFIJO = "Fija"
VARIABLES_EXCLUIR = list(var_nosel) + ["Fuente"]          # coordenadas y columnas que no son mediciones
SUFIJOS_EXCLUIR = ("_pred",)                              # estimaciones, no mediciones
INICIOS_EXCLUIR = ("conductivity_est",)


# =============================================================================
# FUNCIONES
# =============================================================================
def sensor_de(col):
    """Sensor al que pertenece una columna del sincronizado.

    Args:
        col (str): Nombre de la columna.

    Returns:
        str: "CropX", "Sistema" o "Fija".
    """
    return next((s for prefijo, s in PREFIJOS_SENSOR.items() if col.startswith(prefijo)), SENSOR_SIN_PREFIJO)


def es_medicion(col):
    """Indica si una columna es una medicion que entra al calculo de completitud.

    Args:
        col (str): Nombre de la columna.

    Returns:
        bool: True si no esta excluida.
    """
    return not (col in VARIABLES_EXCLUIR or col.startswith(INICIOS_EXCLUIR) or col.endswith(SUFIJOS_EXCLUIR))


def completitud_finca(df, malla):
    """Dias reportados y registros encontrados de cada variable sobre la malla completa del periodo.

    Args:
        df (pd.DataFrame): Sincronizado de la finca con indice temporal.
        malla (pd.DatetimeIndex): Todos los instantes esperados del periodo (cada 30 min).

    Returns:
        pd.DataFrame: Una fila por variable con conteos, porcentajes y primer/ultimo dato.
    """
    datos = df.reindex(malla)                               # instantes sin fila en el archivo = sin dato
    presentes = datos.notna()
    por_dia = presentes.groupby(malla.normalize()).sum()    # registros con dato por dia y variable
    dias_totales, registros_totales = len(por_dia), len(malla)

    tabla = pd.DataFrame({
        "Sensor": [sensor_de(c) for c in datos.columns],
        "Dias reportados": (por_dia >= MIN_REGISTROS_DIA).sum(),
        "Dias totales": dias_totales,
        "Registros encontrados": presentes.sum(),
        "Registros totales": registros_totales,
        "Primer dato": [datos[c].first_valid_index() for c in datos.columns],
        "Ultimo dato": [datos[c].last_valid_index() for c in datos.columns],
    }, index=datos.columns)
    tabla.insert(3, "% dias", (100 * tabla["Dias reportados"] / dias_totales).round(2))
    tabla.insert(6, "% registros", (100 * tabla["Registros encontrados"] / registros_totales).round(2))
    return tabla.rename_axis("Variable").reset_index()


def colorear(hoja, primera_fila, ultima_fila, columnas):
    """Escala de color rojo-amarillo-verde (0 a 100 %) en las columnas de porcentaje.

    Args:
        hoja (openpyxl.worksheet.worksheet.Worksheet): Hoja de Excel.
        primera_fila (int): Primera fila con datos.
        ultima_fila (int): Ultima fila con datos.
        columnas (list[int]): Indices (base 1) de las columnas a colorear.

    Returns:
        None
    """
    regla = ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                           mid_type="num", mid_value=50, mid_color="FFEB84",
                           end_type="num", end_value=100, end_color="63BE7B")
    for c in columnas:
        letra = get_column_letter(c)
        hoja.conditional_formatting.add(f"{letra}{primera_fila}:{letra}{ultima_fila}", regla)


# =============================================================================
# EJECUCION POR FINCA
# =============================================================================
inicio = pd.Timestamp(FECHA_INICIO)
fin = pd.Timestamp(FECHA_FIN) + pd.Timedelta(days=1)       # incluye todo el ultimo dia
malla = pd.date_range(inicio, fin, freq=FRECUENCIA, inclusive="left")

resultados = []
for finca in fincas:
    archivo = os.path.join(carpeta, f"{finca}_3Sincronizado.xlsx")
    if not os.path.exists(archivo):
        print(f"{finca}: no se encontro {archivo} -> se omite")
        continue

    df = pd.read_excel(archivo, sheet_name="Dataset_Final")
    df = df.set_index(pd.to_datetime(df.pop("Time"))).sort_index()
    df = df[[c for c in df.select_dtypes("number").columns if es_medicion(c)]]
    df = df[~df.index.duplicated()]

    tabla = completitud_finca(df, malla)
    tabla.insert(0, "Finca", finca)
    resultados.append(tabla)
    print(f"{finca}: {len(tabla)} variables | datos del archivo {df.index.min():%d/%m/%Y} a {df.index.max():%d/%m/%Y}")

detalle = pd.concat(resultados, ignore_index=True)

# Tablas resumen: una fila por variable y una columna por finca
orden_sensor = {SENSOR_SIN_PREFIJO: 0, **{s: i + 1 for i, s in enumerate(PREFIJOS_SENSOR.values())}}
detalle = detalle.sort_values(["Sensor", "Variable", "Finca"], key=lambda s: s.map(orden_sensor) if s.name == "Sensor" else s)
resumen_dias = detalle.pivot_table(index=["Sensor", "Variable"], columns="Finca", values="% dias", sort=False)
resumen_registros = detalle.pivot_table(index=["Sensor", "Variable"], columns="Finca", values="% registros", sort=False)
fincas_presentes = [f for f in fincas if f in resumen_dias.columns]
resumen_dias, resumen_registros = resumen_dias[fincas_presentes], resumen_registros[fincas_presentes]

# =============================================================================
# EXPORTAR
# =============================================================================
os.makedirs(carpeta_salida, exist_ok=True)
periodo = pd.DataFrame({"Parametro": ["Periodo de reporte", "Dias totales", "Registros esperados por dia",
                                      "Registros totales", "Dia reportado si tiene al menos", "Fuente"],
                        "Valor": [f"{inicio:%d/%m/%Y} a {pd.Timestamp(FECHA_FIN):%d/%m/%Y} (incluidos)",
                                  len(malla) // 48, int(pd.Timedelta("1D") / pd.Timedelta(FRECUENCIA)), len(malla),
                                  f"{MIN_REGISTROS_DIA} registro(s)", "{finca}_3Sincronizado.xlsx (malla de 30 min)"]})

with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
    periodo.to_excel(writer, sheet_name="Periodo", index=False)
    resumen_dias.reset_index().to_excel(writer, sheet_name="% dias reportados", index=False)
    resumen_registros.reset_index().to_excel(writer, sheet_name="% registros", index=False)
    detalle.to_excel(writer, sheet_name="Detalle", index=False)

    for hoja in ["% dias reportados", "% registros"]:
        ws = writer.sheets[hoja]
        colorear(ws, 2, ws.max_row, list(range(3, ws.max_column + 1)))
        ws.column_dimensions["B"].width = 34
        for c in range(3, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(c)].width = 19
        ws.freeze_panes = "C2"
    ws = writer.sheets["Detalle"]
    colorear(ws, 2, ws.max_row, [detalle.columns.get_loc(c) + 1 for c in ["% dias", "% registros"]])
    for i, ancho in enumerate([20, 10, 34, 15, 12, 9, 20, 16, 12, 20, 20], start=1):
        ws.column_dimensions[get_column_letter(i)].width = ancho
    ws.freeze_panes = "D2"
    writer.sheets["Periodo"].column_dimensions["A"].width = 32
    writer.sheets["Periodo"].column_dimensions["B"].width = 50

print(f"Guardado: {archivo_salida}")
