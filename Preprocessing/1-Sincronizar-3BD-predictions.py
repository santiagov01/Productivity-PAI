# Librerias
import json
import os
import pandas as pd
from config import *

# =============================================================================
# CONFIGURACION
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"
carpeta_predicciones = DIR_DATOS / "predictions"      # {finca}_predictions.json

fincas = FINCAS_POR_NOMBRE

frecuencia = "30min"        # malla de sincronizacion
registros_dia_cropx = 48    # CropX reporta cada 30 min
prefijo_cropx = "cx_"       # evita columnas repetidas (_x, _y) al unir
prefijo_sistema = "sis_"

# Variables del dataset de sistema que se sincronizan (agrega o quita de esta lista)
variables_sistema = [
    "mppt_battery_voltage_V",
    "mppt_battery_current_A",
    # "mppt_battery_charging_percentage_pct",
    # "mppt_panel_voltage_V",
    # "mppt_panel_current_A",
    # "mppt_panel_power_W",
]

# Predicciones que se agregan. Se buscan por nombre dentro del JSON, en cualquier nivel:
#     formato nuevo:     sensores -> soil -> top -> ecpw20_ET
#     formato anterior:  soil -> top -> ecpw20_ET
variables_predicciones = ["ecpw20_ET", "ecpw41_ET", "ecpw66_ET"]

sincronizados = {}

for finca in fincas:

    archivo_general = RUTAS_TELEMETRIA_FIJA[finca]
    archivo_cropx = RUTAS_CROPX[finca]
    archivo_sistema = RUTAS_TELEMETRIA_SISTEMA[finca]
    archivo_predicciones = carpeta_predicciones / f"{finca}_predictions.json"

    archivo_salida = os.path.join(carpeta, f"{finca}_Sincronizado_Predicciones.xlsx")
    archivo_metricas_sincro = os.path.join(carpeta, f"{finca}_Calidad_Sincronizado_Predicciones.xlsx")

    archivos = (archivo_general, archivo_cropx, archivo_sistema, archivo_predicciones)
    faltan = [os.path.basename(a) for a in archivos if not os.path.exists(a)]
    if faltan:
        print(f"{finca}: falta {', '.join(faltan)} -> se omite")
        continue

    # =========================================================================
    # CARGA DE DATOS
    # =========================================================================
    df_general = pd.read_excel(archivo_general)
    df_cropx = pd.read_excel(archivo_cropx) # NOTE: No poner skiprows ya que se eliminaron manualmente de BD, en otro caso si
    df_sistema = pd.read_excel(archivo_sistema)

    # Solo las variables de sistema elegidas
    faltan_sistema = [v for v in variables_sistema if v not in df_sistema.columns]
    if faltan_sistema:
        print(f"{finca}: el sistema no tiene {faltan_sistema}")
    df_sistema = df_sistema[["timestamp"] + [v for v in variables_sistema if v in df_sistema.columns]]

    # Predicciones: el JSON anidado pasa a tabla y cada variable se ubica por el final de su ruta.
    # Los primeros registros no traen prediccion (el modelo necesita dias anteriores): quedan vacios.
    with open(archivo_predicciones, encoding="utf-8") as archivo:
        df_json = pd.json_normalize(json.load(archivo))
    rutas_pred = {columna.split(".")[-1]: columna for columna in df_json.columns}
    faltan_predicciones = [v for v in variables_predicciones if v not in rutas_pred]
    if faltan_predicciones:
        print(f"{finca}: el JSON no tiene {faltan_predicciones}, quedan vacias")
    df_pred = df_json.reindex(columns=["date"] + [rutas_pred.get(v, v) for v in variables_predicciones])
    df_pred.columns = ["date"] + variables_predicciones
    df_pred[variables_predicciones] = df_pred[variables_predicciones].apply(pd.to_numeric, errors="coerce")

    # =========================================================================
    # NORMALIZACION DE FECHAS
    # =========================================================================
    df_general["Time"] = pd.to_datetime(df_general["timestamp"], errors="coerce")
    df_cropx["Time"] = pd.to_datetime(df_cropx["Date"], errors="coerce")
    df_sistema["Time"] = pd.to_datetime(df_sistema["timestamp"], errors="coerce")
    df_pred["Time"] = pd.to_datetime(df_pred["date"], errors="coerce")

    # =========================================================================
    # CORRECCION AM/PM DE CROPX (reloj de 12 h sin AM/PM)
    # Dentro de cada dia, cuando la hora "retrocede" (11:30 -> 12:00) empieza
    # la tarde. Se usa el orden original del archivo, antes de ordenar.
    # =========================================================================
    if df_cropx["Time"].dt.hour.max() <= 12:
        fechas = df_cropx["Time"]
        if fechas.dropna().iloc[0] > fechas.dropna().iloc[-1]:   # archivo descendente
            fechas = fechas.iloc[::-1]

        dia = fechas.dt.normalize()
        hora = fechas.dt.hour % 12                               # "12:xx" pasa a 0
        minutos = hora * 60 + fechas.dt.minute
        retrocede = (minutos.diff() < 0) & (dia == dia.shift())
        pm = retrocede.astype(int).groupby(dia).cumsum() > 0     # despues del salto es tarde

        df_cropx["Time"] = (dia
                            + pd.to_timedelta(hora + 12 * pm, unit="h")
                            + pd.to_timedelta(fechas.dt.minute, unit="min"))   # se alinea por indice
        print(f"{finca}: CropX en 12 h -> {int(pm.sum())} registros pasados a la tarde")

    # Dias incompletos: AM/PM puede quedar mal (revisar con la temperatura)
    dias_cropx = df_cropx["Time"].dropna().groupby(df_cropx["Time"].dt.date).agg(["count", "min", "max"])
    dias_cropx.columns = ["Registros", "Primera hora", "Ultima hora"]
    dias_incompletos_cropx = dias_cropx[dias_cropx["Registros"] < registros_dia_cropx].rename_axis("Dia").reset_index()
    if len(dias_incompletos_cropx):
        print(f"   Dias incompletos de CropX (revisar AM/PM):")
        print(dias_incompletos_cropx.to_string(index=False))

    # =========================================================================
    # REPORTE DE FECHAS INVALIDAS, DUPLICADOS Y NULOS (antes de redondear)
    # =========================================================================
    fechas_invalidas_general = df_general["Time"].isna().sum()
    fechas_invalidas_cropx = df_cropx["Time"].isna().sum()
    fechas_invalidas_sistema = df_sistema["Time"].isna().sum()
    fechas_invalidas_pred = df_pred["Time"].isna().sum()

    df_general = df_general.dropna(subset=["Time"])
    df_cropx = df_cropx.dropna(subset=["Time"])
    df_sistema = df_sistema.dropna(subset=["Time"])
    df_pred = df_pred.dropna(subset=["Time"])

    duplicados_general = df_general["Time"].duplicated().sum()
    duplicados_cropx = df_cropx["Time"].duplicated().sum()
    duplicados_sistema = df_sistema["Time"].duplicated().sum()
    duplicados_pred = df_pred["Time"].duplicated().sum()

    duplicados_general_df = df_general[df_general["Time"].duplicated(keep=False)].sort_values("Time")
    duplicados_cropx_df = df_cropx[df_cropx["Time"].duplicated(keep=False)].sort_values("Time")
    duplicados_sistema_df = df_sistema[df_sistema["Time"].duplicated(keep=False)].sort_values("Time")
    duplicados_pred_df = df_pred[df_pred["Time"].duplicated(keep=False)].sort_values("Time")

    nulos_general = df_general.isna().sum().sort_values(ascending=False)
    nulos_cropx = df_cropx.isna().sum().sort_values(ascending=False)
    nulos_sistema = df_sistema.isna().sum().sort_values(ascending=False)
    nulos_pred = df_pred.isna().sum().sort_values(ascending=False)

    # =========================================================================
    # REDONDEO TEMPORAL Y PROMEDIO POR BLOQUE
    # =========================================================================
    df_general["Time"] = df_general["Time"].dt.round(frecuencia)
    df_cropx["Time"] = df_cropx["Time"].dt.round(frecuencia)
    df_sistema["Time"] = df_sistema["Time"].dt.round(frecuencia)
    df_pred["Time"] = df_pred["Time"].dt.round(frecuencia)

    # Registros que caen en el mismo bloque y se promedian (incluye duplicados)
    choques_general = df_general["Time"].duplicated().sum()
    choques_cropx = df_cropx["Time"].duplicated().sum()
    choques_sistema = df_sistema["Time"].duplicated().sum()
    choques_pred = df_pred["Time"].duplicated().sum()

    df_general_avg = df_general.groupby("Time").mean(numeric_only=True).reset_index()
    df_cropx_avg = df_cropx.groupby("Time").mean(numeric_only=True).add_prefix(prefijo_cropx).reset_index()
    df_sistema_avg = df_sistema.groupby("Time").mean(numeric_only=True).add_prefix(prefijo_sistema).reset_index()
    df_pred_avg = df_pred.groupby("Time").mean(numeric_only=True).reset_index()

    # =========================================================================
    # SINCRONIZACION EN MALLA COMPLETA (fija + CropX + sistema)
    # Los bloques sin datos en ninguna base quedan como filas con NaN
    # =========================================================================
    df_final = (df_general_avg
                .merge(df_cropx_avg, on="Time", how="outer")
                .merge(df_sistema_avg, on="Time", how="outer"))

    malla = pd.date_range(df_final["Time"].min(), df_final["Time"].max(), freq=frecuencia, name="Time")
    df_final = df_final.set_index("Time").reindex(malla).reset_index()

    # Las predicciones se agregan sobre esa malla: no alargan el periodo sincronizado
    df_final = df_final.merge(df_pred_avg, on="Time", how="left")
    pred_fuera = (~df_pred_avg["Time"].isin(df_final["Time"])).sum()

    # Que bases tienen dato en cada bloque, p. ej. "fija+cropx", "fija+cropx+sistema" o "ninguna"
    presencia = pd.DataFrame({
        "fija": df_final["Time"].isin(df_general_avg["Time"]),
        "cropx": df_final["Time"].isin(df_cropx_avg["Time"]),
        "sistema": df_final["Time"].isin(df_sistema_avg["Time"]),
    })
    df_final["Fuente"] = presencia.apply(lambda fila: "+".join(fila.index[fila]) or "ninguna", axis=1)

    # =========================================================================
    # ESTADISTICAS DE SINCRONIZACION
    # =========================================================================
    total = len(df_final)
    con_fija = presencia["fija"].sum()
    con_cropx = presencia["cropx"].sum()
    con_sistema = presencia["sistema"].sum()
    con_las_tres = presencia.all(axis=1).sum()
    ninguna = (~presencia.any(axis=1)).sum()

    # Un bloque tiene prediccion si al menos una de las variables trae valor
    tiene_pred = df_final[variables_predicciones].notna().any(axis=1)
    con_pred = tiene_pred.sum()
    tres_y_pred = (presencia.all(axis=1) & tiene_pred).sum()

    resumen_pred = df_final[variables_predicciones].agg(["count", "min", "mean", "max"]).T
    resumen_pred.insert(1, "porcentaje", 100 * resumen_pred["count"] / total)
    resumen_pred = resumen_pred.round(4).rename_axis("Variable").reset_index()
    resumen_pred.columns = ["Variable", "Bloques con valor", "Porcentaje (%)", "Minimo", "Promedio", "Maximo"]

    combinaciones = (df_final["Fuente"].value_counts().rename_axis("Fuente").reset_index(name="Bloques"))
    combinaciones["Porcentaje (%)"] = (100 * combinaciones["Bloques"] / total).round(2)

    # =========================================================================
    # REPORTE DE CALIDAD
    # =========================================================================
    reporte_calidad = pd.DataFrame({
        "Metrica": [
            "Registros originales",
            "Fechas invalidas",
            "Duplicados reales (misma fecha)",
            "Choques por redondeo (incluye duplicados)",
            "Timestamps unicos",
            "Nulos totales",
            "Variables con nulos",
        ],
        "General": [
            len(df_general) + fechas_invalidas_general,
            fechas_invalidas_general,
            duplicados_general,
            choques_general,
            len(df_general_avg),
            nulos_general.sum(),
            (nulos_general > 0).sum(),
        ],
        "CropX": [
            len(df_cropx) + fechas_invalidas_cropx,
            fechas_invalidas_cropx,
            duplicados_cropx,
            choques_cropx,
            len(df_cropx_avg),
            nulos_cropx.sum(),
            (nulos_cropx > 0).sum(),
        ],
        "Sistema": [
            len(df_sistema) + fechas_invalidas_sistema,
            fechas_invalidas_sistema,
            duplicados_sistema,
            choques_sistema,
            len(df_sistema_avg),
            nulos_sistema.sum(),
            (nulos_sistema > 0).sum(),
        ],
        "Predicciones": [
            len(df_pred) + fechas_invalidas_pred,
            fechas_invalidas_pred,
            duplicados_pred,
            choques_pred,
            len(df_pred_avg),
            nulos_pred.sum(),
            (nulos_pred > 0).sum(),
        ],
    })

    # =========================================================================
    # REPORTE DE SINCRONIZACION
    # =========================================================================
    reporte_sync = pd.DataFrame({
        "Metrica": [
            "Registros totales",
            "Con las tres bases",
            "Sin ninguna base",
            "Bloques con fija (%)",
            "Bloques con CropX (%)",
            "Bloques con sistema (%)",
            "Bloques con las tres (%)",
            "Bloques con predicciones (%)",
            "Bloques con las tres y predicciones (%)",
            "Predicciones fuera del periodo sincronizado",
        ],
        "Valor": [
            total,
            con_las_tres,
            ninguna,
            round(100 * con_fija / total, 2),
            round(100 * con_cropx / total, 2),
            round(100 * con_sistema / total, 2),
            round(100 * con_las_tres / total, 2),
            round(100 * con_pred / total, 2),
            round(100 * tres_y_pred / total, 2),
            pred_fuera,
        ],
    })

    # =========================================================================
    # EXPORTAR RESULTADOS
    # =========================================================================
    os.makedirs(carpeta, exist_ok=True)
    with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
        df_final.to_excel(writer, sheet_name="Dataset_Final", index=False)

    with pd.ExcelWriter(archivo_metricas_sincro, engine="openpyxl") as writer:
        reporte_calidad.to_excel(writer, sheet_name="Calidad_Datos", index=False)
        reporte_sync.to_excel(writer, sheet_name="Sincronizacion", index=False)
        combinaciones.to_excel(writer, sheet_name="Combinaciones_Fuente", index=False)
        resumen_pred.to_excel(writer, sheet_name="Resumen_Predicciones", index=False)
        dias_incompletos_cropx.to_excel(writer, sheet_name="Dias_incompletos_CropX", index=False)
        nulos_general.to_frame("Cantidad_Nulos").to_excel(writer, sheet_name="Nulos_General")
        nulos_cropx.to_frame("Cantidad_Nulos").to_excel(writer, sheet_name="Nulos_CropX")
        nulos_sistema.to_frame("Cantidad_Nulos").to_excel(writer, sheet_name="Nulos_Sistema")
        nulos_pred.to_frame("Cantidad_Nulos").to_excel(writer, sheet_name="Nulos_Predicciones")
        duplicados_general_df.to_excel(writer, sheet_name="Duplicados_General", index=False)
        duplicados_cropx_df.to_excel(writer, sheet_name="Duplicados_CropX", index=False)
        duplicados_sistema_df.to_excel(writer, sheet_name="Duplicados_Sistema", index=False)
        duplicados_pred_df.to_excel(writer, sheet_name="Duplicados_Predicciones", index=False)

    sincronizados[finca] = df_final
    print(f"{finca}: {total} TimeStamps | las tres {con_las_tres} | fija {con_fija} | CropX {con_cropx} "
          f"| sistema {con_sistema} | predicciones {con_pred} (fuera del periodo {pred_fuera}) | ninguna {ninguna}")