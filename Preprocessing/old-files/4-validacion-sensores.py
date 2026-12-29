# Librerias
import os
import re
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from openpyxl.drawing.image import Image as ImagenExcel
from config import *

# =============================================================================
# CONFIGURACION
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"                      # donde estan los {finca}_3Sincronizado.xlsx
carpeta_salida = carpeta / "Validacion_profundidades"       # carpeta nueva con todos los resultados
carpeta_png = carpeta_salida / "graficas_png"               # PNG que se insertan en el Excel
carpeta_svg = carpeta_salida / "graficas_svg"               # SVG en alta resolucion

fincas = FINCAS_POR_NOMBRE

# Variables a comparar entre profundidades, por sensor: nombre -> columnas de la mas superficial a la mas profunda
columnas_suelo = TIPO_VARS_BD_FIJA["soil_20cm"] + TIPO_VARS_BD_FIJA["soil_40cm"] + TIPO_VARS_BD_FIJA["soil_60cm"]
tipos_7in1 = {"moisture": "Humedad", "temperature": "Temperatura", "conductivity": "Conductividad",
              "ph": "pH", "nitrogen": "Nitrogeno", "phosphorus": "Fosforo", "potassium": "Potasio"}
vars_ambientales = {} # TODO: Validar variables ambientales

GRUPOS_PROFUNDIDAD = {
    "7in1": {nombre: [c for c in columnas_suelo if f"_{tipo}_" in c] for tipo, nombre in tipos_7in1.items()},
    "CropX": {
        "Humedad": ["cx_Moisture 20", "cx_Moisture 41", "cx_Moisture 66"],
        "Temperatura": ["cx_Temperature 20", "cx_Temperature 41"],
        "Conductividad ECpw": ["cx_ECpw 20", "cx_ECpw 41", "cx_ECpw 66"],
    },
}

min_puntos_dia = 24     # pares validos minimos en el dia para calcular correlaciones (48 = dia completo)
colores_pares = ["#0072B2", "#D55E00", "#009E73"]          
colores_profundidad = ["#56B4E9", "#E69F00", "#000000"]         # superficial -> profunda

os.makedirs(carpeta_png, exist_ok=True)
os.makedirs(carpeta_svg, exist_ok=True)


# =============================================================================
# FUNCIONES
# =============================================================================
def profundidad(col):
    """Extrae la profundidad en cm del nombre de la columna.

    Args:
        col (str): Columna, p. ej. "medium_ph_40cm" o "cx_Moisture 41".

    Returns:
        str: Profundidad, p. ej. "40 cm".
    """
    numero = re.findall(r"\d+", col)[-1]        
    return f"{numero} cm"


def correlacion(x, y, metodo):
    """Correlacion entre dos series, solo con pares validos y sin series constantes.

    Args:
        x (pd.Series): Primera serie.
        y (pd.Series): Segunda serie.
        metodo (str): "spearman" o "pearson".

    Returns:
        float: Coeficiente, o NaN si hay menos de min_puntos_dia pares o una serie es constante.
    """
    pares = pd.concat([x, y], axis=1).dropna()
    if len(pares) < min_puntos_dia or pares.nunique().min() < 2:
        return np.nan
    return pares.iloc[:, 0].corr(pares.iloc[:, 1], method=metodo)


def comparar_por_dia(df, col_a, col_b):
    """Calcula por cada fecha la diferencia promedio, la diferencia maxima y las correlaciones de 24 h.

    La diferencia es col_a - col_b (superficial - profunda): positiva si la capa superficial mide mas.

    Args:
        df (pd.DataFrame): Dataset sincronizado con indice temporal.
        col_a (str): Columna de la profundidad mas superficial.
        col_b (str): Columna de la profundidad mas profunda.

    Returns:
        pd.DataFrame: Una fila por fecha con registros validos, diferencias y Spearman/Pearson de 24 h.
    """
    datos = df[[col_a, col_b]].dropna()
    datos = datos.assign(dif=datos[col_a] - datos[col_b])
    fechas = pd.date_range(df.index.min().normalize(), df.index.max().normalize(), freq="D").date
    por_dia = datos.groupby(datos.index.date)

    diario = pd.DataFrame({
        "Registros validos": por_dia.size(),
        "Diferencia promedio": por_dia["dif"].mean(),
        "Diferencia maxima": por_dia["dif"].apply(lambda d: d.abs().max()),
        "Spearman 24 h": por_dia.apply(lambda d: correlacion(d[col_a], d[col_b], "spearman")),
        "Pearson 24 h": por_dia.apply(lambda d: correlacion(d[col_a], d[col_b], "pearson")),
    }).reindex(fechas)                                       # todas las fechas, aunque no tengan datos
    diario["Registros validos"] = diario["Registros validos"].fillna(0).astype(int)
    return diario.rename_axis("Fecha")


def graficar_variable(df, sensor, variable, columnas, diarios, finca):
    """Figura de una variable: series por profundidad, diferencia promedio, diferencia maxima y Spearman diario.

    Args:
        df (pd.DataFrame): Dataset sincronizado con indice temporal.
        sensor (str): "7in1" o "CropX".
        variable (str): Nombre de la variable, p. ej. "pH".
        columnas (list[str]): Columnas de la variable, de la mas superficial a la mas profunda.
        diarios (dict): {nombre del par: resultado de comparar_por_dia}.
        finca (str): Nombre de la finca.

    Returns:
        str: Ruta del PNG guardado (tambien se guarda un SVG).
    """
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10), sharex=True,
                                             gridspec_kw={"height_ratios": [2, 1, 1, 1]})

    for col, color in zip(columnas, colores_profundidad):
        ax1.plot(df.index, df[col], lw=0.7, color=color, label=f"{profundidad(col)} ({col})")
    ax1.set_ylabel(variable)
    ax1.legend(loc="upper left", fontsize=8, ncol=len(columnas))
    ax1.set_title(f"{finca} - {sensor} - {variable}: comparacion entre profundidades")

    for (par, diario), color in zip(diarios.items(), colores_pares):
        fechas = pd.to_datetime(diario.index) + pd.Timedelta("12h")          # centrado en cada dia
        ax2.plot(fechas, diario["Diferencia promedio"], marker="o", ms=2.5, lw=1, color=color, label=par)
        ax3.plot(fechas, diario["Diferencia maxima"], marker="o", ms=2.5, lw=1, color=color, label=par)
        ax4.plot(fechas, diario["Spearman 24 h"], marker="o", ms=2.5, lw=1, color=color, label=par)

    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("Dif. promedio\ndiaria\n(sup. - prof.)")
    ax2.legend(loc="upper left", fontsize=8, ncol=len(diarios))
    ax3.set_ylabel("Dif. maxima\ndiaria")
    ax4.axhline(0, color="black", lw=0.6)
    ax4.set_ylim(-1.05, 1.05)
    ax4.set_ylabel("Spearman 24 h")
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))

    for ax in (ax1, ax2, ax3, ax4):
        ax.grid(alpha=0.3)
    fig.tight_layout()

    nombre_archivo = f"{finca}_{sensor}_{variable.replace(' ', '_')}"
    fig.savefig(os.path.join(carpeta_svg, f"{nombre_archivo}.svg"), format="svg", bbox_inches="tight")
    ruta = os.path.join(carpeta_png, f"{nombre_archivo}.png")
    fig.savefig(ruta, dpi=90)
    plt.close(fig)
    return ruta


def graficar_matriz(df, sensor, variable, columnas, finca):
    """Matrices de correlacion global (Spearman y Pearson) entre las profundidades de una variable.

    Args:
        df (pd.DataFrame): Dataset sincronizado con indice temporal.
        sensor (str): "7in1" o "CropX".
        variable (str): Nombre de la variable.
        columnas (list[str]): Columnas de la variable, de la mas superficial a la mas profunda.
        finca (str): Nombre de la finca.

    Returns:
        str: Ruta del PNG guardado (tambien se guarda un SVG).
    """
    etiquetas = [profundidad(c) for c in columnas]
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, metodo in zip(ejes, ["spearman", "pearson"]):
        # La diagonal tambien pasa por correlacion(): una profundidad constante queda en blanco, no en 1
        matriz = pd.DataFrame([[correlacion(df[a], df[b], metodo) for b in columnas] for a in columnas],
                              index=etiquetas, columns=etiquetas)
        sns.heatmap(matriz, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdBu_r", square=True,
                    cbar=False, ax=ax)
        ax.set_title(metodo.capitalize())
    fig.colorbar(ejes[0].collections[0], ax=ejes, shrink=0.8)
    fig.suptitle(f"{finca} - {sensor} - {variable}: correlacion global entre profundidades "
                 f"(en blanco: serie constante o pocos datos)")

    nombre_archivo = f"{finca}_{sensor}_{variable.replace(' ', '_')}_matriz"
    fig.savefig(os.path.join(carpeta_svg, f"{nombre_archivo}.svg"), format="svg", bbox_inches="tight")
    ruta = os.path.join(carpeta_png, f"{nombre_archivo}.png")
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
    # Leer el dataset sincronizado y poner la columna Time como indice temporal
    df = pd.read_excel(archivo, sheet_name="Dataset_Final")
    df["Time"] = pd.to_datetime(df["Time"])
    df = df.set_index("Time").sort_index()

    resumen, hojas = [], {}
    # Iterar por sensor y variable, comparando todas las profundidades disponibles
    for sensor, grupos in GRUPOS_PROFUNDIDAD.items():
        for variable, columnas in grupos.items():

            # Solo las profundidades con datos
            columnas = [c for c in columnas if c in df.columns and df[c].notna().any()]
            if len(columnas) < 2:
                print(f"{finca}: {sensor} {variable} tiene menos de dos profundidades con datos -> se omite")
                continue

            # =================================================================
            # COMPARACION POR PARES DE PROFUNDIDAD (superficial - profunda)
            # =================================================================
            diarios = {}
            for col_a, col_b in combinations(columnas, 2):
                par = f"{profundidad(col_a)} vs {profundidad(col_b)}"
                diario = comparar_por_dia(df, col_a, col_b)
                diarios[par] = diario

                spearman_global = correlacion(df[col_a], df[col_b], "spearman")
                if np.isnan(spearman_global):
                    print(f"{finca}: {sensor} {variable} {par} sin correlacion global "
                          f"(serie constante o pocos datos)")

                resumen.append({
                    "Sensor": sensor,
                    "Variable": variable,
                    "Par": par,
                    "Columna superficial": col_a,
                    "Columna profunda": col_b,
                    "Registros con ambos": int(df[[col_a, col_b]].notna().all(axis=1).sum()),
                    "Dias con Spearman": int(diario["Spearman 24 h"].notna().sum()),
                    "Spearman global": round(spearman_global, 3),
                    "Pearson global": round(correlacion(df[col_a], df[col_b], "pearson"), 3),
                    "Spearman diario promedio": round(diario["Spearman 24 h"].mean(), 3),
                    "Pearson diario promedio": round(diario["Pearson 24 h"].mean(), 3),
                    "Diferencia promedio (sup. - prof.)": round((df[col_a] - df[col_b]).mean(), 3),
                    "Diferencia maxima promedio": round(diario["Diferencia maxima"].mean(), 3),
                    "Diferencia maxima del periodo": round(diario["Diferencia maxima"].max(), 3),
                    "Fecha de la diferencia maxima": diario["Diferencia maxima"].idxmax()
                    if diario["Diferencia maxima"].notna().any() else None,
                })

            # =================================================================
            # TABLA DIARIA DE LA VARIABLE (columnas "par | metrica") Y GRAFICAS
            # =================================================================
            tabla = pd.concat({par: d for par, d in diarios.items()}, axis=1)
            tabla.columns = [f"{par} | {metrica}" for par, metrica in tabla.columns]
            hoja = f"{sensor} {variable}"[:31]                   # Excel: maximo 31 caracteres
            hojas[hoja] = (tabla.round(3),
                           graficar_variable(df, sensor, variable, columnas, diarios, finca),
                           graficar_matriz(df, sensor, variable, columnas, finca))

    # =========================================================================
    # EXPORTAR RESULTADOS
    # =========================================================================
    archivo_salida = os.path.join(carpeta_salida, f"{finca}_Validacion_profundidades.xlsx")
    with pd.ExcelWriter(archivo_salida, engine="openpyxl") as writer:
        pd.DataFrame(resumen).to_excel(writer, sheet_name="Resumen", index=False)
        for hoja, (tabla, img_variable, img_matriz) in hojas.items():
            tabla.to_excel(writer, sheet_name=hoja)
            columna_img = writer.sheets[hoja].cell(row=1, column=tabla.shape[1] + 3).column_letter
            writer.sheets[hoja].add_image(ImagenExcel(img_variable), f"{columna_img}2")
            writer.sheets[hoja].add_image(ImagenExcel(img_matriz), f"{columna_img}52")

    print(f"{finca}: {len(resumen)} pares en {len(hojas)} variables -> {archivo_salida}")