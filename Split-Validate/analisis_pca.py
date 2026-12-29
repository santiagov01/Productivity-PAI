# =============================================================================
# PCA E IMPORTANCIA DE VARIABLES (SOLO TRAIN)
# =============================================================================
# Funciones que usa el notebook 7_PCA.ipynb.
#     - Solo entran las filas en que todas las variables tienen dato; no se rellena nada.
#     - Una variable sin ningun dato en train, o constante en esas filas, no puede entrar.
#     - Importancia: % de la varianza que explica cada variable en los componentes que
#       suman VARIANZA_OBJETIVO. Todas las importancias suman 100.

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import (ESTADISTICOS, ESTADISTICOS_PCA, EXCLUIR_PCA, FINCAS_POR_NOMBRE, VARIABLES_DIARIAS,
                    VARIABLES_MAPPING, VARIANZA_OBJETIVO)
from utilidades import carpeta_ronda, guardar_excel, guardar_figura, leer_datos, profundidad, rondas_elegidas

COLORES = ["#0072B2", "#E69F00", "#009E73", "#A8327D", "#666666", "#56B4E9", "#D55E00", "#000000"]
MARCAS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TINTA, REJILLA = "#444444", "#e6e6e6"
MIN_FILAS = 10


@dataclass
class ResultadoPCA:
    nombre: str                      # p. ej. "interpolado, estandarizado, 20 cm"
    puntuaciones: pd.DataFrame       # Finca, Etapa, PC1, PC2, ...
    varianza: pd.Series              # % de varianza explicada por componente
    cargas: pd.DataFrame             # variables x componentes
    importancia: pd.Series           # % por variable, de mayor a menor
    componentes: int                 # componentes usados en la importancia


# =========================================================
# DATOS
# =========================================================
def etapa_cultivo(finca, fechas):
    """Etapa del cultivo de cada fecha; si dos etapas se cruzan, manda la que empieza despues.

    Args:
        finca (str): Nombre de la finca.
        fechas (pd.Series): Fechas.

    Returns:
        pd.Series: Nombre de la etapa.
    """
    etapa = pd.Series("Sin etapa", index=fechas.index)
    for nombre, (inicio, fin) in sorted(FINCAS_POR_NOMBRE[finca].rangos.items(), key=lambda r: r[1][0]):
        etapa[fechas.dt.normalize().between(inicio, fin)] = nombre
    return etapa


def cargar_train(origen, horas):
    """Carga los datos de train con su finca y su etapa.

    Args:
        origen (str): "interpolado" (un registro cada 30 min) o "diario" (una fila por dia).
        horas (int): Tamano de la ventana: 3, 6, 8 o 12.

    Returns:
        pd.DataFrame: Finca, Fecha, Etapa y las variables numericas.
    """
    carpeta = carpeta_ronda(rondas_elegidas()[0]) / f"{horas}h"
    if origen == "interpolado":
        datos = leer_datos(carpeta / "train_interpolado.xlsx").rename(columns={"finca": "Finca"})
        variables = list(VARIABLES_MAPPING)
    elif origen == "diario":
        datos = pd.read_excel(carpeta / f"Analisis_diario_{horas}h.xlsx", sheet_name="Analisis_diario")
        datos = datos[datos["Conjunto"] == "train"].reset_index(drop=True)
        variables = [c for c in datos if c not in ("Finca", "Conjunto", "Fecha") and
                     (variable_origen(c) in VARIABLES_DIARIAS or c.endswith(tuple(f"_{e}" for e in ESTADISTICOS_PCA)))]
    else:
        raise ValueError("origen debe ser 'interpolado' o 'diario'.")

    datos["Fecha"] = pd.to_datetime(datos["Fecha"])
    etapa = pd.concat([etapa_cultivo(f, d["Fecha"]) for f, d in datos.groupby("Finca", sort=False)])
    return datos[["Finca", "Fecha"]].assign(Etapa=etapa).join(datos[variables])


def variable_origen(columna):
    """Variable de la que sale una columna del reporte diario, p. ej. "top_ph_20cm_mean" -> "top_ph_20cm".

    Args:
        columna (str): Nombre de la columna.

    Returns:
        str: Nombre de la variable sin el estadistico.
    """
    for estadistico in ESTADISTICOS:
        if columna.endswith(f"_{estadistico}"):
            return columna[: -len(estadistico) - 1]
    return columna


def elegir_columnas(datos, cm=None, excluir=EXCLUIR_PCA):
    """Columnas que entran al PCA.

    Args:
        datos (pd.DataFrame): Salida de cargar_train.
        cm (int | None): 20, 40 o 60 para usar solo esa profundidad; None = todas las variables.
        excluir (list): Variables que no entran.

    Returns:
        list: Columnas con algun dato en train.
    """
    columnas = [c for c in datos.columns.drop(["Finca", "Fecha", "Etapa"]) if variable_origen(c) not in excluir
                and (cm is None or profundidad(c) == cm)]
    return [c for c in columnas if datos[c].notna().any()]


def filas_completas(datos, columnas):
    """Filas en que todas las columnas tienen dato.

    Args:
        datos (pd.DataFrame): Salida de cargar_train.
        columnas (list): Columnas del PCA.

    Returns:
        pd.DataFrame: Filas completas.
    """
    return datos.dropna(subset=columnas)


def disponibilidad(datos, columnas):
    """% de datos de cada variable por finca y cuantas filas completas quedarian sin ella.

    Args:
        datos (pd.DataFrame): Salida de cargar_train.
        columnas (list): Columnas del PCA.

    Returns:
        tuple: (pd.DataFrame por variable, pd.Series de filas completas por finca).
    """
    origen = pd.Series({c: variable_origen(c) for c in columnas})
    tiene = datos[columnas].notna().T.groupby(origen, sort=False).all().T
    tabla = (100 * tiene.groupby(datos["Finca"], sort=False).mean()).T.round(1).add_prefix("% ")
    total = tiene.all(axis=1).sum()
    tabla["Filas completas sin ella"] = [int(tiene.drop(columns=v).all(axis=1).sum()) for v in tabla.index]
    tabla["Filas que cuesta"] = tabla["Filas completas sin ella"] - total
    por_finca = tiene.all(axis=1).groupby(datos["Finca"], sort=False).sum()
    return tabla.sort_values("Filas que cuesta", ascending=False).rename_axis("Variable"), por_finca


# =========================================================
# PCA
# =========================================================
def ejecutar_pca(datos, nombre, estandarizar, cm=None, excluir=EXCLUIR_PCA):
    """PCA con las filas completas e importancia de cada variable.

    Args:
        datos (pd.DataFrame): Salida de cargar_train.
        nombre (str): Nombre del conjunto, p. ej. "interpolado".
        estandarizar (bool): True = cada variable con media 0 y desviacion 1; False = en sus unidades.
        cm (int | None): 20, 40 o 60 para usar solo esa profundidad; None = todas las variables.
        excluir (list): Variables que no entran.

    Returns:
        ResultadoPCA: Puntuaciones, varianza explicada, cargas e importancia.
    """
    nombre = f"{nombre}, {'estandarizado' if estandarizar else 'sin estandarizar'}" + (f", {cm} cm" if cm else "")
    columnas = elegir_columnas(datos, cm, excluir)
    completas = filas_completas(datos, columnas)
    columnas = [c for c in columnas if completas[c].nunique() > 1]
    if len(completas) < MIN_FILAS or len(columnas) < 2:
        raise ValueError(f"PCA {nombre}: {len(completas)} filas completas y {len(columnas)} variables. "
                         "Revise la tabla de disponibilidad y agregue a 'excluir' la variable que mas filas cuesta.")

    x = completas[columnas].to_numpy(float)
    modelo = PCA().fit(StandardScaler().fit_transform(x) if estandarizar else x)
    signo = np.sign(modelo.components_[np.arange(len(modelo.components_)),
                                       np.abs(modelo.components_).argmax(axis=1)])
    pc = [f"PC{i + 1}" for i in range(len(modelo.components_))]
    cargas = pd.DataFrame((modelo.components_ * signo[:, None]).T, index=columnas, columns=pc)
    puntos = pd.DataFrame(modelo.transform(StandardScaler().fit_transform(x) if estandarizar else x) * signo,
                          index=completas.index, columns=pc)

    varianza = pd.Series(100 * modelo.explained_variance_ratio_, index=pc)
    k = min(int((varianza.cumsum() < VARIANZA_OBJETIVO - 1e-9).sum()) + 1, len(pc))
    importancia = (cargas.iloc[:, :k] ** 2).mul(varianza[:k]).sum(axis=1) / varianza[:k].sum() * 100
    return ResultadoPCA(nombre, completas[["Finca", "Fecha", "Etapa"]].join(puntos), varianza, cargas,
                        importancia.sort_values(ascending=False), k)


# =========================================================
# GRAFICAS
# =========================================================
def _estilo(ax, titulo):
    """Titulo a la izquierda, sin marco superior ni derecho y rejilla tenue.

    Args:
        ax (matplotlib.axes.Axes): Eje.
        titulo (str): Titulo del panel.

    Returns:
        None
    """
    ax.set_title(titulo, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=TINTA)


def graficar_varianza(r, ax):
    """% de varianza explicada por componente y acumulada.

    Args:
        r (ResultadoPCA): Resultado del PCA.
        ax (matplotlib.axes.Axes): Eje.

    Returns:
        None
    """
    v = r.varianza[:10]
    ax.bar(v.index, v, color=COLORES[0], width=0.7, label="Por componente")
    ax.plot(v.index, v.cumsum(), color=TINTA, marker="o", ms=5, lw=2, label="Acumulada")
    ax.axhline(VARIANZA_OBJETIVO, color=TINTA, lw=1, ls="--")
    for i, valor in enumerate(v[:3]):
        dentro = valor > 12                                    # la etiqueta va en la barra si cabe
        ax.text(i, valor - 5 if dentro else valor + 1.5, f"{valor:.0f} %", ha="center", va="center" if dentro else
                "bottom", fontsize=9, color="white" if dentro else TINTA)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(frameon=False, fontsize=9, loc="center right")
    _estilo(ax, f"Varianza explicada ({r.componentes} componentes suman {VARIANZA_OBJETIVO} %)")


def graficar_puntos(r, ax, grupo):
    """Datos en el plano PC1-PC2, agrupados por color y forma.

    Args:
        r (ResultadoPCA): Resultado del PCA.
        ax (matplotlib.axes.Axes): Eje.
        grupo (str): "Finca" o "Etapa".

    Returns:
        None
    """
    orden = list(FINCAS_POR_NOMBRE) if grupo == "Finca" else list(dict.fromkeys(
        e for f in FINCAS_POR_NOMBRE.values() for e in sorted(f.rangos, key=lambda n: f.rangos[n][0])))
    presentes = [g for g in orden if (r.puntuaciones[grupo] == g).any()]
    estilo = {g: i for i, g in enumerate(orden if grupo == "Finca" else presentes)}     # el color sigue a la finca
    tamano = 14 if len(r.puntuaciones) > 500 else 36
    for g in presentes:
        p, i = r.puntuaciones[r.puntuaciones[grupo] == g], estilo[g] % len(COLORES)
        ax.scatter(p["PC1"], p["PC2"], s=tamano, color=COLORES[i], marker=MARCAS[i], alpha=0.55, lw=0,
                   label=f"{g.replace('_', ' ')} ({len(p)})")
    ax.set(xlabel=f"PC1 ({r.varianza.iloc[0]:.1f} %)", ylabel=f"PC2 ({r.varianza.iloc[1]:.1f} %)")
    leyenda = ax.legend(frameon=False, fontsize=9, markerscale=36 / tamano)
    for marca in leyenda.legend_handles:
        marca.set_alpha(1)
    _estilo(ax, f"Datos agrupados por {grupo.lower()}")


def graficar_importancia(r, ax, n=15):
    """Variables que mas aportan; la linea marca el aporte que tendrian si todas pesaran igual.

    Args:
        r (ResultadoPCA): Resultado del PCA.
        ax (matplotlib.axes.Axes): Eje.
        n (int): Numero de variables a mostrar.

    Returns:
        None
    """
    v, igual = r.importancia[:n][::-1], 100 / len(r.importancia)
    decimales = 1 if igual >= 1 else 2
    ax.barh(v.index, v, height=0.7, color=[COLORES[0] if x > igual else "#b3b3b3" for x in v])
    ax.axvline(igual, color=TINTA, lw=1, ls="--")
    for i, valor in enumerate(v):
        ax.text(valor + v.max() * 0.01, i, f"{valor:.{decimales}f}", va="center", fontsize=8, color=TINTA)
    ax.set_xlim(0, v.max() * 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=decimales - 1))
    _estilo(ax, f"Importancia de variables (linea = {igual:.{decimales}f} %, aporte igual)")
    ax.grid(axis="y", visible=False)


def graficar_pca(r):
    """Figura completa de un PCA: varianza, datos por finca, datos por etapa e importancia.

    Args:
        r (ResultadoPCA): Resultado del PCA.

    Returns:
        matplotlib.figure.Figure: Figura con cuatro paneles.
    """
    fig, ejes = plt.subplots(2, 2, figsize=(14, 10))
    graficar_varianza(r, ejes[0, 0])
    graficar_importancia(r, ejes[0, 1])
    graficar_puntos(r, ejes[1, 0], "Finca")
    graficar_puntos(r, ejes[1, 1], "Etapa")
    fig.suptitle(f"PCA {r.nombre}: {len(r.puntuaciones)} filas completas, {len(r.importancia)} variables",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


# =========================================================
# COMPARACION Y GUARDADO
# =========================================================
def comparar_importancia(resultados):
    """Importancia de cada variable en los PCA con todas las variables.

    Los PCA de una sola profundidad no entran: reparten el 100 % entre menos variables. En el
    reporte diario una variable tiene varias columnas (mean, std, ...): se usa el promedio por
    columna, para que no gane por tener mas columnas, y se lleva a que sume 100.

    Args:
        resultados (list): Lista de ResultadoPCA.

    Returns:
        pd.DataFrame: Variables x PCA, ordenadas por su promedio en los PCA estandarizados.
    """
    tabla = {}
    for r in (r for r in resultados if not r.nombre.endswith(" cm")):
        v = r.importancia.groupby(variable_origen).mean()
        tabla[r.nombre] = 100 * v / v.sum()
    tabla = pd.DataFrame(tabla)
    estandarizados = [c for c in tabla if c.endswith(", estandarizado")] or list(tabla)
    return tabla.loc[tabla[estandarizados].mean(axis=1).sort_values(ascending=False).index].rename_axis("Variable")


def graficar_comparacion(tabla):
    """Mapa de calor de la importancia de cada variable en cada PCA.

    Args:
        tabla (pd.DataFrame): Salida de comparar_importancia.

    Returns:
        matplotlib.figure.Figure: Figura.
    """
    fig, ax = plt.subplots(figsize=(1.8 * tabla.shape[1] + 4, 0.32 * len(tabla) + 1.8))
    sns.heatmap(tabla, cmap="Blues", annot=True, fmt=".1f", annot_kws={"size": 8}, linewidths=1, vmin=0,
                vmax=np.nanpercentile(tabla, 95), linecolor="white", cbar_kws={"label": "Importancia (%)"}, ax=ax)
    ax.set_xticklabels([c.replace(", ", "\n") for c in tabla.columns], rotation=0, fontsize=9)
    ax.set(xlabel="", ylabel="")
    ax.set_title("Importancia de las variables en cada PCA (%)", loc="left", fontsize=12)
    return fig


def guardar_pca(resultados, horas):
    """Guarda las figuras (PNG y SVG) y un Excel con todos los PCA.

    Args:
        resultados (list): Lista de ResultadoPCA.
        horas (int): Tamano de la ventana usada.

    Returns:
        Path: Carpeta de salida.
    """
    salida = carpeta_ronda(rondas_elegidas()[0]) / f"{horas}h" / "PCA"
    comparacion = comparar_importancia(resultados)
    resumen, varianza, importancia, cargas = [], [], [], []
    for r in resultados:
        guardar_figura(graficar_pca(r), salida / r.nombre.replace(", ", "_").replace(" ", "_"))
        resumen.append({"PCA": r.nombre, "Filas completas": len(r.puntuaciones), "Variables": len(r.importancia),
                        "PC1 (%)": r.varianza.iloc[0], "PC2 (%)": r.varianza.iloc[1],
                        f"Componentes para {VARIANZA_OBJETIVO} %": r.componentes,
                        "Variable mas importante": r.importancia.index[0]})
        varianza.append(pd.DataFrame({"PCA": r.nombre, "Componente": r.varianza.index, "Varianza (%)": r.varianza,
                                      "Acumulada (%)": r.varianza.cumsum()}))
        importancia.append(pd.DataFrame({"PCA": r.nombre, "Columna": r.importancia.index,
                                         "Importancia (%)": r.importancia}))
        cargas.append(r.cargas.iloc[:, :5].rename_axis("Columna").reset_index().assign(PCA=r.nombre))
    guardar_figura(graficar_comparacion(comparacion), salida / "Comparacion_importancia")

    hojas = {"Resumen": pd.DataFrame(resumen), "Comparacion_importancia": comparacion.reset_index(),
             "Importancia": pd.concat(importancia), "Varianza": pd.concat(varianza), "Cargas": pd.concat(cargas)}
    guardar_excel(salida / f"PCA_train_{horas}h.xlsx",
                  {h: t.round({c: 4 for c in t.select_dtypes("number")}) for h, t in hojas.items()})
    return salida
