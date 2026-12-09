# Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from openpyxl.drawing.image import Image as ImagenExcel
from config import *
from funciones_comunes import obtener_rangos, _limites_rango

# =============================================================================
# CONFIGURACION
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"                     # donde estan los {finca}_3Sincronizado.xlsx
carpeta_alarmas = carpeta / "Alarmas"
carpeta_graficas = carpeta_alarmas / "graficas"
carpeta_comparacion = carpeta_alarmas / "graficas_comparacion_etapas"     # alarmas de todas las etapas

fincas = FINCAS_POR_NOMBRE

prefijo_cropx = "cx_"       # mismo prefijo que en la sincronizacion
ventana_mad = 48            # 48 bloques de 30 min = 24 h
umbral_mad = 4              # z-score robusto para el flag 5
contaminacion_if = 0.01     # proporcion esperada de registros anomalos (flag 6)

# Variables con alarma: 7in1 (sin prefijo) y CropX (con prefijo). Las de sistema no entran.
mapa_7in1 = {col: tipo for col, tipo in VARIABLES_MAPPING.items() if col not in VARIABLES_CROPX}
mapa_cropx = {f"{prefijo_cropx}{col}": tipo for col, tipo in VARIABLES_MAPPING.items() if col in VARIABLES_CROPX}
bases = {"7in1": mapa_7in1, "CropX": mapa_cropx}

columnas_flags = [f"{k} - {v}" for k, v in FLAGS.items() if 1 <= k <= 6]

os.makedirs(carpeta_graficas, exist_ok=True)
os.makedirs(carpeta_comparacion, exist_ok=True)


# =============================================================================
# FUNCIONES DE ALARMAS (misma logica que el notebook 06 / ProcessingModule.py)
# Cada dato conserva la PRIMERA alarma que recibe, en el orden 1 -> 5.
# =============================================================================
def agregar_alarmas(reporte, mask, variable, valores, flag, detalle):
    """Agrega al reporte una fila por cada dato marcado en `mask`.

    Args:
        reporte (list): Lista de DataFrames con las alarmas acumuladas.
        mask (pd.Series): True en los registros con alarma (indice temporal).
        variable (str): Nombre de la variable (o "Multivariable ...").
        valores (pd.Series): Valor que se guarda en la columna "Valor".
        flag (int): Codigo de la alarma (clave de FLAGS).
        detalle (str | pd.Series): Texto que explica la alarma (uno fijo o uno por registro).

    Returns:
        list: El mismo reporte con las nuevas filas.
    """
    if mask.any():
        reporte.append(pd.DataFrame({
            "Fecha": mask.index[mask],
            "Variable": variable,
            "Valor": valores[mask].to_numpy(),
            "Flag": flag,
            "Alarma": FLAGS[flag],
            "Detalle": detalle[mask].to_numpy() if isinstance(detalle, pd.Series) else detalle,
        }))
    return reporte


def validar_rangos(df, mapa, reporte):
    """Flag 1: fuera del rango fisico (VALID_RANGES). Flag 2: fuera de P1-P99 de los datos validos.

    Args:
        df (pd.DataFrame): Datos con indice temporal y columnas `<variable>_flag` en 0.
        mapa (dict): {columna: tipo de variable}.
        reporte (list): Lista de alarmas acumuladas.

    Returns:
        list: Reporte con las nuevas alarmas (df se modifica en sitio).
    """
    for col, tipo in mapa.items():
        minimo, maximo = VALID_RANGES[tipo]
        mask = df[col].notna() & ((df[col] < minimo) | (df[col] > maximo))
        df.loc[mask, f"{col}_flag"] = 1
        reporte = agregar_alarmas(reporte, mask, col, df[col], 1, f"Fuera del rango fisico [{minimo}, {maximo}]")

        validos = df.loc[df[f"{col}_flag"] == 0, col].dropna()
        if validos.empty:
            continue
        q_low, q_high = validos.quantile(0.01), validos.quantile(0.99)
        mask = (df[f"{col}_flag"] == 0) & df[col].notna() & ((df[col] < q_low) | (df[col] > q_high))
        df.loc[mask, f"{col}_flag"] = 2
        reporte = agregar_alarmas(reporte, mask, col, df[col], 2, f"Fuera de P1-P99 [{q_low:.2f}, {q_high:.2f}]")
    return reporte


def detectar_spikes(df, mapa, reporte):
    """Flag 3: un dato salta respecto a sus dos vecinos mientras los vecinos son parecidos entre si.

    Args:
        df (pd.DataFrame): Datos con columnas `_flag`.
        mapa (dict): {columna: tipo de variable}.
        reporte (list): Lista de alarmas acumuladas.

    Returns:
        list: Reporte con las nuevas alarmas.
    """
    for col, tipo in mapa.items():
        umbral = MAX_CHANGE[tipo]
        prev, curr, nxt = df[col].shift(1), df[col], df[col].shift(-1)
        d_prev, d_next, d_vecinos = (curr - prev).abs(), (nxt - curr).abs(), (nxt - prev).abs()
        mask = ((df[f"{col}_flag"] == 0) & prev.notna() & curr.notna() & nxt.notna() &
                (d_prev > umbral) & (d_next > umbral) & (d_vecinos <= umbral))
        df.loc[mask, f"{col}_flag"] = 3
        detalle = ("Salto de " + d_prev.round(2).astype(str) + " y " + d_next.round(2).astype(str)
                   + f" respecto a vecinos (umbral {umbral})")
        reporte = agregar_alarmas(reporte, mask, col, df[col], 3, detalle)
    return reporte


def validar_cambio_brusco(df, mapa, reporte):
    """Flag 4: el cambio respecto al registro anterior supera MAX_CHANGE.

    Args:
        df (pd.DataFrame): Datos con columnas `_flag`.
        mapa (dict): {columna: tipo de variable}.
        reporte (list): Lista de alarmas acumuladas.

    Returns:
        list: Reporte con las nuevas alarmas.
    """
    for col, tipo in mapa.items():
        umbral = MAX_CHANGE[tipo]
        delta = df[col].diff().abs()
        mask = (df[f"{col}_flag"] == 0) & df[col].notna() & (delta > umbral)
        df.loc[mask, f"{col}_flag"] = 4
        reporte = agregar_alarmas(reporte, mask, col, df[col], 4,
                                  "Cambio de " + delta.round(2).astype(str) + f" (umbral {umbral})")
    return reporte


def validar_outliers_mad(df, mapa, reporte):
    """Flag 5: dato alejado de la mediana movil de 24 h segun un z-score robusto (MAD).

    Args:
        df (pd.DataFrame): Datos con columnas `_flag`.
        mapa (dict): {columna: tipo de variable}.
        reporte (list): Lista de alarmas acumuladas.

    Returns:
        list: Reporte con las nuevas alarmas.
    """
    for col in mapa:
        serie = df[col].where(~df[f"{col}_flag"].isin([1, 3]))          # sin errores claros
        mediana = serie.rolling(ventana_mad, center=True, min_periods=ventana_mad // 2).median()
        mad = (serie - mediana).abs().rolling(ventana_mad, center=True, min_periods=ventana_mad // 2).median()
        mad = mad.where(mad > 1e-9)                                     # MAD = 0 no se evalua
        z = (serie - mediana).abs() / (1.4826 * mad)
        mask = df[col].notna() & (df[f"{col}_flag"] == 0) & (z > umbral_mad)
        df.loc[mask, f"{col}_flag"] = 5
        reporte = agregar_alarmas(reporte, mask, col, df[col], 5,
                                  "Z-score robusto " + z.round(1).astype(str) + f" (umbral {umbral_mad})")
    return reporte


def detectar_anomalias_multivariables(df, columnas, nombre_base, reporte):
    """Flag 6: combinacion de variables atipica (Isolation Forest), solo en bloques con datos de esa base.

    Args:
        df (pd.DataFrame): Datos de la finca.
        columnas (list[str]): Columnas de la base que usa el modelo.
        nombre_base (str): "7in1" o "CropX"; crea la columna `multivariable_<base>_flag`.
        reporte (list): Lista de alarmas acumuladas.

    Returns:
        list: Reporte con las nuevas alarmas.
    """
    col_flag = f"multivariable_{nombre_base}_flag"
    df[col_flag] = 0
    con_dato = df[columnas].notna().any(axis=1)                         # se ignoran los bloques vacios
    if con_dato.sum() < 2 or not columnas:
        return reporte

    X = df.loc[con_dato, columnas]
    X = X.fillna(X.median())                                            # Isolation Forest no acepta NaN
    modelo = IsolationForest(contamination=contaminacion_if, random_state=42, n_estimators=200, n_jobs=-1).fit(X)
    puntaje = pd.Series(np.nan, index=df.index)
    puntaje[con_dato] = modelo.decision_function(X)
    mask = pd.Series(False, index=df.index)
    mask[con_dato] = modelo.predict(X) == -1

    df.loc[mask, col_flag] = 6
    return agregar_alarmas(reporte, mask, f"Multivariable {nombre_base}", puntaje, 6,
                           "Puntaje Isolation Forest " + puntaje.round(3).astype(str))


def graficar_alarmas_por_etapa(df, col, flag_final, finca, etapas):
    """Una figura por variable con un panel por etapa: serie en gris y alarmas por color.

    Args:
        df (pd.DataFrame): Datos de la finca con indice temporal.
        col (str): Variable a graficar.
        flag_final (pd.Series): Flag de cada registro (0 a 6) de esa variable.
        finca (str): Nombre de la finca.
        etapas (dict): {etapa: (inicio, fin)} de config.py.

    Returns:
        str: Ruta del PNG guardado.
    """
    fig, ejes = plt.subplots(len(etapas), 1, figsize=(13, 2.3 * len(etapas)), squeeze=False,
                             layout="constrained")
    for ax, (etapa, (inicio, fin)) in zip(ejes[:, 0], etapas.items()):
        t_ini, t_fin = _limites_rango(inicio, fin)
        tramo = (df.index >= t_ini) & (df.index < t_fin)
        if not df.loc[tramo, col].notna().any():
            ax.text(0.5, 0.5, "Sin datos en esta etapa", ha="center", va="center",
                    transform=ax.transAxes, color="0.4")
            ax.set_yticks([])
        ax.plot(df.index[tramo], df.loc[tramo, col], color="0.65", lw=0.7)
        for flag in range(1, 7):
            marca = tramo & (flag_final == flag).to_numpy()
            if marca.any():
                ax.scatter(df.index[marca], df.loc[marca, col], s=14, zorder=3, color=COLORES_FLAGS[flag],
                           marker="x" if flag == 6 else "o", label=f"{flag} - {FLAGS[flag]} ({marca.sum()})")
        ax.set_xlim(t_ini, t_fin)
        ax.set_title(f"{etapa} ({t_ini:%d/%m/%y} a {(t_fin - pd.Timedelta('1s')):%d/%m/%y})", fontsize=9, loc="left")
        fechas_eje = mdates.AutoDateLocator()                           # etapas cortas muestran la hora
        ax.xaxis.set_major_locator(fechas_eje)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(fechas_eje))
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    fig.suptitle(f"{finca} - Alarmas de {col} por etapa")

    ruta = os.path.join(carpeta_graficas, f"{finca}_{col.replace(' ', '_')}_alarmas.png")
    fig.savefig(ruta, dpi=75)
    plt.close(fig)
    return ruta


def graficar_comparacion_etapas(resumen_var, col, finca, etapas):
    """Barras apiladas por etapa: % de registros con cada tipo de alarma, con el total encima de cada barra.

    Args:
        resumen_var (pd.DataFrame): Filas del resumen de UNA variable (una por etapa).
        col (str): Nombre de la variable.
        finca (str): Nombre de la finca.
        etapas (dict): {etapa: (inicio, fin)} de config.py, para respetar su orden.

    Returns:
        str: Ruta del PNG guardado.
    """
    orden = list(etapas) + [e for e in resumen_var["Etapa"] if e not in etapas]   # p. ej. "Sin etapa"
    tabla = resumen_var.set_index("Etapa").reindex(orden)
    porcentaje = 100 * tabla[columnas_flags].div(tabla["Registros con dato"].replace(0, np.nan), axis=0)

    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    x = np.arange(len(tabla))
    acumulado = np.zeros(len(tabla))
    for flag, nombre_flag in zip(range(1, 7), columnas_flags):
        valores = porcentaje[nombre_flag].fillna(0).to_numpy()
        ax.bar(x, valores, bottom=acumulado, width=0.6, color=COLORES_FLAGS[flag], label=nombre_flag)
        acumulado += valores

    for xi, (total, registros) in enumerate(zip(tabla["Alarmas"], tabla["Registros con dato"])):
        texto = f"{int(total)} / {int(registros)}" if registros > 0 else "Sin datos"
        ax.text(xi, acumulado[xi], texto, ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x, tabla.index, rotation=30, ha="right")
    ax.set_ylabel("% de registros con alarma")
    ax.set_ylim(0, max(acumulado.max() * 1.15, 1))
    ax.set_title(f"{finca} - {col}: alarmas por etapa (texto: alarmas / registros con dato)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ruta = os.path.join(carpeta_comparacion, f"{finca}_{col.replace(' ', '_')}_comparacion_etapas.png")
    fig.savefig(ruta, dpi=90)
    plt.close(fig)
    return ruta


# =============================================================================
# EJECUCION POR FINCA
# =============================================================================
for finca in fincas:

    archivo = os.path.join(carpeta, f"{finca}_3Sincronizado.xlsx")
    if not os.path.exists(archivo):
        print(f"{finca}: no se encontro {archivo} -> se omite")
        continue

    # =========================================================================
    # CARGA DE DATOS (malla de 30 min del sincronizado)
    # =========================================================================
    df = pd.read_excel(archivo, sheet_name="Dataset_Final")
    df["Time"] = pd.to_datetime(df["Time"])
    df = df.set_index("Time").sort_index()

    mapas = {base: {c: t for c, t in mapa.items() if c in df.columns and df[c].notna().any()}
             for base, mapa in bases.items()}
    variables = {**mapas["7in1"], **mapas["CropX"]}
    if not variables:
        print(f"{finca}: sin variables 7in1 ni CropX con datos -> se omite")
        continue

    # =========================================================================
    # ETAPA DE CADA REGISTRO (si dos etapas se cruzan, queda la que va despues en config.py)
    # =========================================================================
    etapas = obtener_rangos(FINCAS_POR_NOMBRE[finca])
    df["Etapa"] = "Sin etapa"
    for etapa, (inicio, fin) in etapas.items():
        t_ini, t_fin = _limites_rango(inicio, fin)
        df.loc[(df.index >= t_ini) & (df.index < t_fin), "Etapa"] = etapa

    # =========================================================================
    # ALARMAS (flags 1 a 6)
    # =========================================================================
    for col in variables:
        df[f"{col}_flag"] = 0

    reporte = []
    reporte = validar_rangos(df, variables, reporte)
    reporte = detectar_spikes(df, variables, reporte)
    reporte = validar_cambio_brusco(df, variables, reporte)
    reporte = validar_outliers_mad(df, variables, reporte)
    for base, mapa in mapas.items():
        reporte = detectar_anomalias_multivariables(df, list(mapa), base, reporte)

    detalle = (pd.concat(reporte, ignore_index=True) if reporte
               else pd.DataFrame(columns=["Fecha", "Variable", "Valor", "Flag", "Alarma", "Detalle"]))
    detalle.insert(0, "Etapa", df["Etapa"].reindex(detalle["Fecha"]).to_numpy())
    detalle = detalle.sort_values(["Fecha", "Flag"]).reset_index(drop=True)

    # =========================================================================
    # REPORTE DIARIO, RESUMEN POR ETAPA Y GRAFICAS (una hoja por variable)
    # =========================================================================
    diarios, imagenes, resumen = {}, {}, []
    for col in variables:
        base = "7in1" if col in mapas["7in1"] else "CropX"

        # Flag final del registro: el de la variable (1-5) o, si no tiene, el multivariable de su base (6)
        flag_var = df[f"{col}_flag"]
        flag_mv = df[f"multivariable_{base}_flag"].where(df[col].notna(), 0)
        flag_final = flag_var.where(flag_var > 0, flag_mv)

        tabla = pd.DataFrame({"Fecha": df.index.date, "Etapa": df["Etapa"].to_numpy(),
                              "con_dato": df[col].notna().to_numpy(), "flag": flag_final.to_numpy()})
        por_dia = tabla.groupby("Fecha")
        conteo = pd.crosstab(tabla["Fecha"], tabla["flag"]).reindex(columns=range(1, 7), fill_value=0)
        conteo.columns = columnas_flags

        diario = pd.concat([por_dia["Etapa"].first(), por_dia["con_dato"].sum().rename("Registros con dato"),
                            conteo], axis=1)
        diario["Total alarmas"] = diario[columnas_flags].sum(axis=1)
        diario["% registros con alarma"] = (100 * diario["Total alarmas"]
                                            / diario["Registros con dato"].replace(0, np.nan)).round(2)
        diarios[col] = diario.rename_axis("Fecha")

        # Resumen de la variable por etapa
        for etapa, grupo in diario.groupby("Etapa", sort=False):
            registros, total = grupo["Registros con dato"].sum(), grupo["Total alarmas"].sum()
            fila = {"Base": base, "Variable": col, "Etapa": etapa, "Registros con dato": registros,
                    "Alarmas": total,
                    "% alarmas": round(100 * total / registros, 2) if registros else np.nan,
                    "Dias alarma / total dias": f"{(grupo['Total alarmas'] > 0).sum()} / {len(grupo)}"}
            fila.update(grupo[columnas_flags].sum().to_dict())
            resumen.append(fila)

        imagenes[col] = graficar_alarmas_por_etapa(df, col, flag_final, finca, etapas)
        resumen_var = pd.DataFrame([f for f in resumen if f["Variable"] == col])
        graficar_comparacion_etapas(resumen_var, col, finca, etapas)

    # =========================================================================
    # EXPORTAR RESULTADOS
    # =========================================================================
    archivo_salida = os.path.join(carpeta_alarmas, f"{finca}_alarmas_sincronizado.xlsx")
    with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
        pd.DataFrame(resumen).to_excel(writer, sheet_name="Resumen", index=False)
        detalle.to_excel(writer, sheet_name="Detalle", index=False)
        for col, diario in diarios.items():
            hoja = col[:31]                                             # Excel: maximo 31 caracteres
            diario.to_excel(writer, sheet_name=hoja)
            writer.sheets[hoja].add_image(ImagenExcel(imagenes[col]), "N2")

    print(f"{finca}: {len(detalle)} alarmas en {len(variables)} variables -> {archivo_salida}")