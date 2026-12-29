# Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from openpyxl.drawing.image import Image as ImagenExcel
from config import *
from funciones_comunes import obtener_rangos, periodo_finca, _limites_rango

# =============================================================================
# PARAMETROS AJUSTABLES
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"                     # donde estan los {finca}_3Sincronizado.xlsx
carpeta_salida = carpeta / "Preprocesamiento"
carpeta_png = carpeta_salida / "graficas_png"
carpeta_svg = carpeta_salida / "graficas_svg"

fincas = FINCAS_POR_NOMBRE

RECORTAR_A_ETAPAS = True        # True: solo el periodo que cubren las etapas de config.py

# ----- Variables (telemetria fija + CropX). Se excluyen sistema, coordenadas y estimaciones
PREFIJO_CROPX = "cx_"
PREFIJOS_EXCLUIR = ("sis_",)
VARIABLES_EXCLUIR = list(var_nosel) + ["Fuente"]
SUFIJOS_EXCLUIR = ("_pred",)
INICIOS_EXCLUIR = ("conductivity_est",)

# ----- Paso 1: completitud e imputacion
UMBRAL_COMPLETITUD = 70         # % de datos presentes. Menor -> se descarta la variable; mayor o igual -> se imputa
MAX_HUECO_INTERPOLACION = "2h"  # huecos de hasta esta duracion: interpolacion lineal en el tiempo
IMPUTAR_HUECOS_LARGOS = True    # huecos mas largos: mediana de la misma hora en los dias vecinos
VENTANA_PERFIL_DIAS = 15        # dias de la ventana centrada para la mediana horaria
MIN_DIAS_PERFIL = 3             # dias con dato minimos en la ventana para imputar esa hora
IMPUTAR_EXTREMOS = False        # False: no inventa datos antes del primer ni despues del ultimo dato real

VALIDAR_IMPUTACION = True       # quita datos reales a proposito y mide el error de la imputacion
HUECOS_VALIDACION = {"1 h": "1h", "6 h": "6h", "24 h": "24h"}
N_HUECOS_VALIDACION = 30        # huecos artificiales por duracion y variable
SEMILLA = 42

# ----- Paso 2: variacion y PCA
UMBRAL_CV = 5                   # % . Por debajo la variable se marca como de baja variacion
EXCLUIR_BAJA_VARIACION_PCA = False
VARIANZA_OBJETIVO = 0.80        # el PCA busca cuantas componentes explican esta fraccion
GRUPOS_PCA = ["Fija", "CropX", "Todas"]

FRECUENCIA = "30min"            # malla del sincronizado

os.makedirs(carpeta_png, exist_ok=True)
os.makedirs(carpeta_svg, exist_ok=True)


# =============================================================================
# FUNCIONES
# =============================================================================
def es_variable(col):
    """Indica si una columna del sincronizado entra al preprocesamiento.

    Args:
        col (str): Nombre de la columna.

    Returns:
        bool: True si es de telemetria fija o CropX y no esta excluida.
    """
    return not (col in VARIABLES_EXCLUIR or col.startswith(PREFIJOS_EXCLUIR + INICIOS_EXCLUIR)
                or col.endswith(SUFIJOS_EXCLUIR))


def interpolar_huecos_cortos(serie, max_bloques):
    """Interpola en el tiempo solo los huecos de hasta `max_bloques` registros seguidos.

    A diferencia de interpolate(limit=...), un hueco mas largo queda completo sin tocar.

    Args:
        serie (pd.Series): Variable con indice temporal regular.
        max_bloques (int): Longitud maxima del hueco que se interpola.

    Returns:
        pd.Series: Serie con los huecos cortos rellenos.
    """
    falta = serie.isna()
    largo_hueco = falta.groupby((~falta).cumsum()).transform("sum")       # largo del hueco de cada NaN
    interpolada = serie.interpolate(method="time", limit_area="inside")
    return serie.where(~(falta & (largo_hueco <= max_bloques)), interpolada)


def imputar_perfil_horario(serie):
    """Rellena los NaN con la mediana de la misma hora en los dias vecinos (ventana centrada).

    Args:
        serie (pd.Series): Variable con indice temporal regular de 30 min.

    Returns:
        pd.Series: Serie con los NaN rellenos donde la ventana tiene datos suficientes.
    """
    dia, hora = serie.index.normalize(), serie.index.time
    tabla = serie.groupby([dia, hora]).first().unstack()                  # dias x horas del dia
    perfil = tabla.rolling(VENTANA_PERFIL_DIAS, center=True, min_periods=MIN_DIAS_PERFIL).median()
    # Valor del perfil para cada registro (misma fila de dia y columna de hora)
    valores = perfil.to_numpy()[tabla.index.get_indexer(dia), tabla.columns.get_indexer(hora)]
    return serie.fillna(pd.Series(valores, index=serie.index))


def imputar(serie, max_bloques):
    """Imputacion en dos niveles: huecos cortos por interpolacion y largos por perfil horario.

    Args:
        serie (pd.Series): Variable con indice temporal regular.
        max_bloques (int): Longitud maxima del hueco que se interpola.

    Returns:
        tuple: (pd.Series imputada, int imputados por interpolacion, int imputados por perfil horario).
    """
    corta = interpolar_huecos_cortos(serie, max_bloques)
    larga = imputar_perfil_horario(corta) if IMPUTAR_HUECOS_LARGOS else corta
    if not IMPUTAR_EXTREMOS:                                              # sensor aun sin instalar o apagado
        larga = larga.loc[serie.first_valid_index():serie.last_valid_index()].reindex(serie.index)
    n_interp = int(corta.notna().sum() - serie.notna().sum())
    return larga, n_interp, int(larga.notna().sum() - corta.notna().sum())


def validar_imputacion(serie, max_bloques, rng):
    """Quita bloques de datos reales, los imputa y mide el error frente al valor real.

    Args:
        serie (pd.Series): Variable original (sin imputar) con indice temporal regular.
        max_bloques (int): Longitud maxima del hueco que se interpola.
        rng (np.random.Generator): Generador aleatorio.

    Returns:
        list[dict]: Una fila por duracion de hueco con MAE, RMSE y error relativo.
    """
    filas = []
    presentes = serie.notna().to_numpy()
    for nombre, duracion in HUECOS_VALIDACION.items():
        largo = int(pd.Timedelta(duracion) / pd.Timedelta(FRECUENCIA))
        # Inicios donde el bloque completo tiene datos reales
        completos = np.convolve(presentes, np.ones(largo, dtype=int), "valid") == largo
        inicios = np.flatnonzero(completos)
        if len(inicios) == 0:
            continue
        inicios = rng.choice(inicios, size=min(N_HUECOS_VALIDACION, len(inicios)), replace=False)
        quitar = np.zeros(len(serie), dtype=bool)
        for i in inicios:
            quitar[i:i + largo] = True
        prueba, _, _ = imputar(serie.mask(quitar), max_bloques)
        error = (prueba[quitar] - serie[quitar]).dropna()
        if error.empty:
            continue
        filas.append({"Hueco": nombre, "Puntos evaluados": len(error),
                      "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
                      "MAE / desv. estandar (%)": 100 * error.abs().mean() / serie.std()})
    return filas


def guardar_figura(fig, nombre):
    """Guarda una figura en PNG (para el Excel) y SVG, y la cierra.

    Args:
        fig (plt.Figure): Figura.
        nombre (str): Nombre del archivo sin extension.

    Returns:
        str: Ruta del PNG.
    """
    fig.savefig(os.path.join(carpeta_svg, f"{nombre}.svg"), format="svg", bbox_inches="tight")
    ruta = os.path.join(carpeta_png, f"{nombre}.png")
    fig.savefig(ruta, dpi=90, bbox_inches="tight")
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
    # CARGA Y PERIODO DE ANALISIS
    # =========================================================================
    df = pd.read_excel(archivo, sheet_name="Dataset_Final")
    df = df.set_index(pd.to_datetime(df["Time"])).drop(columns="Time").sort_index()
    if RECORTAR_A_ETAPAS:
        inicio, fin = periodo_finca(finca)
        df = df.loc[(df.index >= inicio) & (df.index < fin)]

    variables = [c for c in df.select_dtypes("number").columns if es_variable(c)]
    sensor = {c: "CropX" if c.startswith(PREFIJO_CROPX) else "Fija" for c in variables}

    etapa = pd.Series("Sin etapa", index=df.index)
    for nombre_etapa, (ini, fin_etapa) in obtener_rangos(FINCAS_POR_NOMBRE[finca]).items():
        t_ini, t_fin = _limites_rango(ini, fin_etapa)
        etapa[(df.index >= t_ini) & (df.index < t_fin)] = nombre_etapa

    # =========================================================================
    # PASO 1: COMPLETITUD -> DESCARTAR O IMPUTAR
    # =========================================================================
    completitud = 100 * df[variables].notna().mean()
    por_etapa = (100 * df[variables].notna().groupby(etapa).mean()).T.round(1)
    tabla_completitud = pd.DataFrame({
        "Sensor": pd.Series(sensor),
        "Registros con dato": df[variables].notna().sum(),
        "Registros totales": len(df),
        "Completitud (%)": completitud.round(2),
        "Decision": np.where(completitud >= UMBRAL_COMPLETITUD, "Imputar", "Descartar"),
    }).join(por_etapa.add_prefix("Completitud % - ")).sort_values(["Sensor", "Completitud (%)"])
    tabla_completitud.index.name = "Variable"

    conservadas = tabla_completitud.index[tabla_completitud["Decision"] == "Imputar"].tolist()
    descartadas = tabla_completitud.index[tabla_completitud["Decision"] == "Descartar"].tolist()

    max_bloques = int(pd.Timedelta(MAX_HUECO_INTERPOLACION) / pd.Timedelta(FRECUENCIA))
    rng = np.random.default_rng(SEMILLA)
    imputado = df[conservadas].copy()
    filas_imputacion, filas_validacion = [], []
    for col in conservadas:
        imputado[col], n_interp, n_perfil = imputar(df[col], max_bloques)
        filas_imputacion.append({"Variable": col, "Sensor": sensor[col], "Faltantes": int(df[col].isna().sum()),
                                 "Imputados por interpolacion": n_interp, "Imputados por perfil horario": n_perfil,
                                 "Siguen sin dato": int(imputado[col].isna().sum())})
        if VALIDAR_IMPUTACION:
            for fila in validar_imputacion(df[col], max_bloques, rng):
                filas_validacion.append({"Variable": col, "Sensor": sensor[col], **fila})
    tabla_imputacion = pd.DataFrame(filas_imputacion)
    tabla_validacion = pd.DataFrame(filas_validacion).round(4)

    # =========================================================================
    # PASO 2A: COEFICIENTE DE VARIACION (sobre los datos reales, sin imputar)
    # =========================================================================
    reales = df[conservadas]
    media, desv = reales.mean(), reales.std()
    q1, q2, q3 = reales.quantile(0.25), reales.median(), reales.quantile(0.75)
    tabla_cv = pd.DataFrame({
        "Sensor": pd.Series(sensor)[conservadas],
        "Media": media, "Desv. estandar": desv,
        "CV (%)": 100 * desv / media.abs().where(media.abs() > 1e-9),
        "CV robusto IQR/mediana (%)": 100 * (q3 - q1) / q2.abs().where(q2.abs() > 1e-9),
    })
    tabla_cv["Variacion"] = np.where(tabla_cv["CV (%)"] < UMBRAL_CV, "Baja", "Normal")
    tabla_cv = tabla_cv.round(3).sort_values("CV (%)")
    tabla_cv.index.name = "Variable"

    # =========================================================================
    # PASO 2B: PCA SOBRE LOS DATOS IMPUTADOS Y ESTANDARIZADOS
    # =========================================================================
    hojas_pca, imagenes = {}, {}
    for grupo in GRUPOS_PCA:
        columnas = [c for c in conservadas if grupo == "Todas" or sensor[c] == grupo]
        columnas = [c for c in columnas if imputado[c].std() > 0]                  # constantes no aportan
        if EXCLUIR_BAJA_VARIACION_PCA:
            columnas = [c for c in columnas if tabla_cv.loc[c, "Variacion"] == "Normal"]
        datos = imputado[columnas].dropna()                                         # PCA no acepta NaN
        if len(columnas) < 2 or len(datos) < 10:
            print(f"{finca}: PCA {grupo} omitido ({len(columnas)} variables, {len(datos)} registros)")
            continue

        pca = PCA().fit(StandardScaler().fit_transform(datos))
        explicada = pca.explained_variance_ratio_
        n_comp = int(np.searchsorted(np.cumsum(explicada), VARIANZA_OBJETIVO) + 1)
        nombres = [f"PC{i + 1}" for i in range(len(explicada))]

        varianza = pd.DataFrame({"Componente": nombres, "Varianza explicada (%)": 100 * explicada,
                                 "Acumulada (%)": 100 * np.cumsum(explicada),
                                 "Seleccionada": ["Si" if i < n_comp else "No" for i in range(len(explicada))]})
        cargas = pd.DataFrame(pca.components_[:n_comp].T, index=columnas, columns=nombres[:n_comp])
        # Aporte de cada variable a la varianza retenida: suma de carga^2 x varianza de cada componente
        aporte = (cargas ** 2 * explicada[:n_comp]).sum(axis=1) / explicada[:n_comp].sum()
        contribucion = pd.DataFrame({"Sensor": pd.Series(sensor)[columnas],
                                     "Aporte a la varianza retenida (%)": 100 * aporte}).sort_values(
            "Aporte a la varianza retenida (%)", ascending=False)
        contribucion["Aporte acumulado (%)"] = contribucion["Aporte a la varianza retenida (%)"].cumsum()
        contribucion.index.name = "Variable"
        hojas_pca[grupo] = (varianza.round(3), cargas.round(3), contribucion.round(3), len(datos), n_comp)

        # Graficas: varianza explicada y cargas de las componentes seleccionadas
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(1, len(explicada) + 1)
        ax.bar(x, 100 * explicada, color=["#0072B2" if i < n_comp else "#BBBBBB" for i in range(len(x))])
        ax.plot(x, 100 * np.cumsum(explicada), marker="o", color="#D55E00", label="Acumulada")
        ax.axhline(100 * VARIANZA_OBJETIVO, color="black", ls="--", lw=0.8, label=f"Objetivo {VARIANZA_OBJETIVO:.0%}")
        ax.set_xlabel("Componente principal")
        ax.set_ylabel("Varianza explicada (%)")
        ax.set_title(f"{finca} - PCA {grupo}: {n_comp} componentes explican "
                     f"{100 * np.cumsum(explicada)[n_comp - 1]:.1f} %")
        ax.legend()
        ax.grid(alpha=0.3)
        imagenes[f"PCA {grupo}"] = [guardar_figura(fig, f"{finca}_PCA_{grupo}_varianza")]

        fig, ax = plt.subplots(figsize=(1.2 * n_comp + 4, 0.32 * len(columnas) + 1.5))
        sns.heatmap(cargas, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                    annot_kws={"size": 7})
        ax.set_title(f"{finca} - PCA {grupo}: cargas de las componentes seleccionadas")
        imagenes[f"PCA {grupo}"].append(guardar_figura(fig, f"{finca}_PCA_{grupo}_cargas"))

    # Graficas de completitud y CV
    fig, ax = plt.subplots(figsize=(10, 0.25 * len(variables) + 1.5))
    orden = tabla_completitud.sort_values("Completitud (%)")
    ax.barh(orden.index, orden["Completitud (%)"],
            color=np.where(orden["Decision"] == "Imputar", "#009E73", "#D55E00"))
    ax.axvline(UMBRAL_COMPLETITUD, color="black", ls="--", lw=0.8, label=f"Umbral {UMBRAL_COMPLETITUD} %")
    ax.set_xlabel("Completitud (%)")
    ax.set_title(f"{finca} - Completitud por variable (verde: imputar, naranja: descartar)")
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", labelsize=7)
    imagenes["Completitud"] = [guardar_figura(fig, f"{finca}_completitud")]

    fig, ax = plt.subplots(figsize=(10, 0.25 * len(tabla_cv) + 1.5))
    ax.barh(tabla_cv.index, tabla_cv["CV (%)"], color=np.where(tabla_cv["Variacion"] == "Baja", "#D55E00", "#0072B2"))
    ax.axvline(UMBRAL_CV, color="black", ls="--", lw=0.8, label=f"Umbral {UMBRAL_CV} %")
    ax.set_xscale("log")
    ax.set_xlabel("Coeficiente de variacion (%) - escala logaritmica")
    ax.set_title(f"{finca} - Coeficiente de variacion (naranja: baja variacion)")
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", labelsize=7)
    imagenes["Variacion_CV"] = [guardar_figura(fig, f"{finca}_cv")]

    # =========================================================================
    # EXPORTAR RESULTADOS
    # =========================================================================
    parametros = pd.DataFrame({"Parametro": [
        "Periodo analizado", "Registros", "UMBRAL_COMPLETITUD (%)", "MAX_HUECO_INTERPOLACION",
        "IMPUTAR_HUECOS_LARGOS", "VENTANA_PERFIL_DIAS", "MIN_DIAS_PERFIL", "IMPUTAR_EXTREMOS", "UMBRAL_CV (%)",
        "VARIANZA_OBJETIVO", "Variables conservadas", "Variables descartadas"],
        "Valor": [f"{df.index.min()} a {df.index.max()}", len(df), UMBRAL_COMPLETITUD, MAX_HUECO_INTERPOLACION,
                  IMPUTAR_HUECOS_LARGOS, VENTANA_PERFIL_DIAS, MIN_DIAS_PERFIL, IMPUTAR_EXTREMOS, UMBRAL_CV,
                  VARIANZA_OBJETIVO,
                  len(conservadas), ", ".join(descartadas) or "-"]})

    archivo_reporte = os.path.join(carpeta_salida, f"{finca}_Preprocesamiento.xlsx")
    with pd.ExcelWriter(archivo_reporte, engine="openpyxl") as writer:
        parametros.to_excel(writer, sheet_name="Parametros", index=False)
        tabla_completitud.to_excel(writer, sheet_name="Completitud")
        tabla_imputacion.to_excel(writer, sheet_name="Imputacion", index=False)
        tabla_validacion.to_excel(writer, sheet_name="Validacion_imputacion", index=False)
        tabla_cv.to_excel(writer, sheet_name="Variacion_CV")
        for grupo, (varianza, cargas, contribucion, n_registros, n_comp) in hojas_pca.items():
            hoja = f"PCA {grupo}"
            varianza.to_excel(writer, sheet_name=hoja, index=False)
            cargas.to_excel(writer, sheet_name=hoja, startrow=len(varianza) + 3)
            contribucion.to_excel(writer, sheet_name=hoja, startrow=len(varianza) + len(cargas) + 6)
            writer.sheets[hoja].cell(row=len(varianza) + 3, column=1,
                                     value=f"Cargas ({n_comp} componentes, {n_registros} registros)")
        for hoja, rutas in imagenes.items():
            columna = writer.sheets[hoja].max_column + 2
            fila = 2
            for ruta in rutas:
                imagen = ImagenExcel(ruta)
                writer.sheets[hoja].add_image(imagen, f"{writer.sheets[hoja].cell(row=1, column=columna).column_letter}{fila}")
                fila += int(imagen.height / 20) + 2

    # Dataset preprocesado: variables conservadas e imputadas + etapa
    archivo_datos = os.path.join(carpeta_salida, f"{finca}_Preprocesado.xlsx")
    salida = imputado.assign(Etapa=etapa).reset_index()
    salida.to_excel(archivo_datos, sheet_name="Dataset_Preprocesado", index=False)

    resumen_pca = ", ".join(f"{g}: {v[4]} PC" for g, v in hojas_pca.items())
    print(f"{finca}: {len(conservadas)} variables imputadas, {len(descartadas)} descartadas "
          f"({', '.join(descartadas) or '-'}) | {resumen_pca}")
