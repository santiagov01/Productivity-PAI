# Librerias
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from openpyxl.drawing.image import Image as ImagenExcel
from config import *

# =============================================================================
# CONFIGURACION
# =============================================================================
carpeta = DIR_DATOS / "Sincronizacion"                     # donde estan los {finca}_Sincronizado.xlsx
carpeta_graficas_cropx = carpeta / "graficas_7in1_vs_cropx"
carpeta_graficas_sistema = carpeta / "graficas_sistema_vs_7in1"
carpeta_svg_cropx = carpeta / "graficas_7in1_vs_cropx_svg"     

fincas = FINCAS_POR_NOMBRE

# ======================================
# ====== Parte 1: 7in1 vs CropX ========
# ======================================
# Pares a comparar por profundidad: nombre -> (columna 7in1, columna CropX en el sincronizado)
# CropX no tiene temperatura a 66 cm, por eso no hay "Temperatura 60 cm"
pares = {
    "Temperatura 20 cm": ("top_temperature_20cm", "cx_Temperature 20"),
    "Temperatura 40 cm": ("medium_temperature_40cm", "cx_Temperature 41"),
    "Humedad 20 cm": ("top_moisture_20cm", "cx_Moisture 20"),
    "Humedad 40 cm": ("medium_moisture_40cm", "cx_Moisture 41"),
    "Humedad 60 cm": ("bottom_moisture_60cm", "cx_Moisture 66"),
    "Conductividad 20 cm": ("top_conductivity_20cm", "cx_ECpw 20"),
    "Conductividad 40 cm": ("medium_conductivity_40cm", "cx_ECpw 41"),
    "Conductividad 60 cm": ("bottom_conductivity_60cm", "cx_ECpw 66"),
}

# Factor que multiplica la 7in1 para llevarla a las unidades de CropX
# (p. ej. 0.001 si la conductividad 7in1 esta en uS/cm y la de CropX en dS/m)
factor_7in1 = {"Temperatura": 1, "Humedad": 1, "Conductividad": 1}

min_puntos_dia = 24     # pares validos minimos en el dia para calcular Spearman (48 = dia completo)
# ======================================
# ====== Parte 2: sistema vs 7in1 ======
# ======================================
col_voltaje = "sis_mppt_battery_voltage_V"
col_corriente = "sis_mppt_battery_current_A"
col_potencia = "sis_potencia_W"                            # se calcula como voltaje x corriente

# Umbrales de sistema: columna -> (umbral inferior, umbral superior). Agrega aqui la corriente si la necesitas
umbrales_sistema = {
    col_voltaje: (11.5, 12.5),
}

# Paneles de la 7in1: tipo de variable -> etiqueta del eje y
tipos_7in1 = {
    "moisture": "Humedad (%)",
    "temperature": "Temperatura (C)",
    "conductivity": "Conductividad",
    "ph": "pH",
    "nitrogen": "Nitrogeno (mg/kg)",
    "phosphorus": "Fosforo (mg/kg)",
    "potassium": "Potasio (mg/kg)",
}
columnas_suelo = TIPO_VARS_BD_FIJA["soil_20cm"] + TIPO_VARS_BD_FIJA["soil_40cm"] + TIPO_VARS_BD_FIJA["soil_60cm"]
colores_profundidad = {"20cm": "#0072B2", "40cm": "#E69F00", "60cm": "#009E73"}

os.makedirs(carpeta_graficas_cropx, exist_ok=True)
os.makedirs(carpeta_graficas_sistema, exist_ok=True)
os.makedirs(carpeta_svg_cropx, exist_ok=True)


# =============================================================================
# FUNCIONES PARTE 1: 7in1 vs CropX
# =============================================================================
def comparar_por_dia(df, col_7in1, col_cropx, factor=1):
    """Calcula por cada fecha la diferencia promedio, la diferencia maxima, su porcentaje respecto a CropX y el Spearman de 24 h.

    La diferencia promedio conserva el signo (7in1 - CropX): positiva si la 7in1 mide mas que CropX.
    El porcentaje es |7in1 - CropX| / |CropX| x 100 en el instante de la diferencia maxima del dia.

    Args:
        df (pd.DataFrame): Dataset sincronizado con la columna "Time".
        col_7in1 (str): Columna del sensor 7in1.
        col_cropx (str): Columna de CropX.
        factor (float): Factor que lleva la 7in1 a las unidades de CropX.

    Returns:
        pd.DataFrame: Una fila por fecha con registros validos, diferencia promedio, diferencia maxima,
            porcentaje y Spearman 24 h.
    """
    datos = pd.DataFrame({"7in1": df[col_7in1].to_numpy() * factor, "CropX": df[col_cropx].to_numpy()},
                         index=pd.DatetimeIndex(df["Time"])).dropna()
    # Diferencia con signo (para el promedio) y absoluta (para el maximo)
    datos["dif_signo"] = datos["7in1"] - datos["CropX"]
    datos["dif"] = datos["dif_signo"].abs()
    # Porcentaje de diferencia respecto a CropX, evitando division por cero
    datos["pct"] = (100 * datos["dif"] / datos["CropX"].abs()).replace(np.inf, np.nan)   # CropX = 0 -> sin %
    # Fechas
    fechas = pd.date_range(df["Time"].min().normalize(), df["Time"].max().normalize(), freq="D").date
    # Agrupacion por dia y calculo de la diferencia maxima, porcentaje y Spearman
    por_dia = datos.groupby(datos.index.date)
    momento_max = por_dia["dif"].idxmax()                  # instante de la diferencia maxima de cada dia
    # =============================================================================
    # Construccion del DataFrame diario
    # =============================================================================
    diario = pd.DataFrame({
        "Registros validos": por_dia.size(),
        "Diferencia promedio": por_dia["dif_signo"].mean(),
        "Diferencia maxima": por_dia["dif"].max(),
        # Porcentaje de diferencia
        "Porcentaje de diferencia (%)": pd.Series(datos.loc[momento_max.to_numpy(), "pct"].to_numpy(),
                                                  index=momento_max.index),
        # Spearman diario de 24 h, solo si hay registros validos suficientes y ambas series no son constantes
        "Spearman 24 h": por_dia.apply(lambda d: d["7in1"].corr(d["CropX"], method="spearman")   # constante -> sin dato
                                      if d["7in1"].std() > 0 and d["CropX"].std() > 0 else np.nan),
    }).reindex(fechas)                                     # todas las fechas, aunque no tengan datos
    # Se reemplazan los NaN de registros validos por 0 y se convierten a int
    diario["Registros validos"] = diario["Registros validos"].fillna(0).astype(int)
    diario.loc[diario["Registros validos"] < min_puntos_dia, "Spearman 24 h"] = np.nan
    return diario.rename_axis("Fecha")


def graficar_par(df, nombre, col_7in1, col_cropx, diario, finca, factor=1):
    """Grafica las dos series, la diferencia promedio diaria, la diferencia maxima diaria y el Spearman diario; guarda PNG (para el Excel) y SVG.

    Args:
        df (pd.DataFrame): Dataset sincronizado con la columna "Time".
        nombre (str): Nombre del par, p. ej. "Humedad 20 cm".
        col_7in1 (str): Columna del sensor 7in1.
        col_cropx (str): Columna de CropX.
        diario (pd.DataFrame): Resultado de comparar_por_dia.
        finca (str): Nombre de la finca.
        factor (float): Factor que lleva la 7in1 a las unidades de CropX.

    Returns:
        str: Ruta del PNG guardado.
    """
    fechas = pd.to_datetime(diario.index) + pd.Timedelta("12h")     # centrado en cada dia
    fig, (ax1, ax_prom, ax2, ax3) = plt.subplots(4, 1, figsize=(12, 10), sharex=True,
                                                 gridspec_kw={"height_ratios": [2, 1, 1, 1]})

    ax1.plot(df["Time"], df[col_7in1] * factor, lw=0.7, color="#0072B2", label=f"7in1 ({col_7in1})")
    ax1.plot(df["Time"], df[col_cropx], lw=0.7, color="#D55E00", label=f"CropX ({col_cropx})")
    ax1.set_ylabel(nombre.split()[0])
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(f"{finca} - {nombre}: 7in1 vs CropX")

    # Diferencia promedio con signo: azul si la 7in1 mide mas, naranja si mide menos que CropX
    promedio = diario["Diferencia promedio"]
    ax_prom.bar(fechas, promedio, width=0.8, color=np.where(promedio >= 0, "#0072B2", "#D55E00"))
    ax_prom.axhline(0, color="black", lw=0.6)
    ax_prom.set_ylabel("Dif. promedio\ndiaria\n(7in1 - CropX)")

    ax2.bar(fechas, diario["Diferencia maxima"], width=0.8, color="gray")
    ax2.set_ylabel("Dif. maxima\ndiaria")

    ax3.plot(fechas, diario["Spearman 24 h"], marker="o", ms=3, lw=1, color="#009E73")
    ax3.axhline(0, color="black", lw=0.6)
    ax3.set_ylim(-1.05, 1.05)
    ax3.set_ylabel("Spearman 24 h")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))

    for ax in (ax1, ax_prom, ax2, ax3):
        ax.grid(alpha=0.3)
    fig.tight_layout()

    nombre_archivo = f"{finca}_{nombre.replace(' ', '_')}"
    fig.savefig(os.path.join(carpeta_svg_cropx, f"{nombre_archivo}.svg"), format="svg", bbox_inches="tight")

    ruta = os.path.join(carpeta_graficas_cropx, f"{nombre_archivo}.png")     # PNG para insertar en el Excel
    fig.savefig(ruta, dpi=90)
    plt.close(fig)
    return ruta


# =============================================================================
# FUNCIONES PARTE 2: sistema vs 7in1
# =============================================================================
def estado_sistema(valores, inferior, superior):
    """Clasifica cada registro de sistema respecto a sus umbrales.

    Args:
        valores (pd.Series): Valores de la variable de sistema.
        inferior (float): Umbral inferior.
        superior (float): Umbral superior.

    Returns:
        pd.Series: "Bajo umbral", "Sobre umbral", "Dentro de rango" o "Sin dato sistema".
    """
    estado = np.select([valores < inferior, valores > superior, valores.notna()],
                       ["Bajo umbral", "Sobre umbral", "Dentro de rango"], default="Sin dato sistema")
    return pd.Series(estado, index=valores.index)


def fuera_rango_valido(df, col):
    """Marca los registros de una variable 7in1 fuera de su rango valido (VALID_RANGES de config.py).

    Args:
        df (pd.DataFrame): Dataset sincronizado.
        col (str): Columna 7in1.

    Returns:
        pd.Series | None: True si esta fuera de rango, o None si la variable no tiene rango definido.
    """
    tipo = VARIABLES_MAPPING.get(col)
    if tipo not in VALID_RANGES:
        return None
    minimo, maximo = VALID_RANGES[tipo]
    return (df[col] < minimo) | (df[col] > maximo)


def graficar_sistema_7in1(df, finca, fuera):
    """Grafica voltaje, corriente, potencia y las variables 7in1 por tipo, sombreando cuando el sistema sale de rango.

    Args:
        df (pd.DataFrame): Dataset sincronizado con la columna de potencia ya calculada.
        finca (str): Nombre de la finca.
        fuera (pd.Series): True en los registros donde alguna variable de sistema esta fuera de umbral.

    Returns:
        tuple: (plt.Figure, str ruta del PNG guardado).
    """
    paneles = [(c, e) for c, e in [(col_voltaje, "Voltaje (V)"), (col_corriente, "Corriente (A)"),
                                   (col_potencia, "Potencia (W)")] if c in df.columns]
    tipos = {t: e for t, e in tipos_7in1.items() if any(f"_{t}_" in c and c in df.columns for c in columnas_suelo)}
    fig, ejes = plt.subplots(len(paneles) + len(tipos), 1, figsize=(13, 1.8 * (len(paneles) + len(tipos))),
                             sharex=True)

    for ax, (col, etiqueta) in zip(ejes, paneles):
        ax.plot(df["Time"], df[col], lw=0.7, color="black")
        if col in umbrales_sistema:
            for umbral in umbrales_sistema[col]:
                ax.axhline(umbral, color="#D55E00", ls="--", lw=0.8)
        ax.set_ylabel(etiqueta)

    for ax, (tipo, etiqueta) in zip(ejes[len(paneles):], tipos.items()):
        for col in [c for c in columnas_suelo if f"_{tipo}_" in c and c in df.columns]:
            profundidad = col.split("_")[-1]
            ax.plot(df["Time"], df[col], lw=0.7, color=colores_profundidad[profundidad], label=profundidad)
        ax.set_ylabel(etiqueta)
        ax.legend(loc="upper left", fontsize=7, ncol=3)

    for ax in ejes:
        ax.fill_between(df["Time"], 0, 1, where=fuera.to_numpy(), transform=ax.get_xaxis_transform(),
                        color="#D55E00", alpha=0.15, step="mid", lw=0)
        ax.grid(alpha=0.3)
    ejes[0].set_title(f"{finca} - Sistema vs 7in1 (sombreado: sistema fuera de umbral)")
    ejes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    fig.tight_layout()

    ruta = os.path.join(carpeta_graficas_sistema, f"{finca}_sistema_vs_7in1.png")
    fig.savefig(ruta, dpi=80)
    return fig, ruta


def resumen_fuera_de_rango(df, estados):
    """Cuenta, para cada estado del sistema, cuantos registros de cada variable 7in1 estan fuera de VALID_RANGES.

    Args:
        df (pd.DataFrame): Dataset sincronizado.
        estados (dict): Columna de sistema -> pd.Series con el estado (resultado de estado_sistema).

    Returns:
        pd.DataFrame: Una fila por variable de sistema, estado y variable 7in1.
    """
    filas = []
    for col_sis, estado in estados.items():
        for col in columnas_suelo:
            fuera_7in1 = fuera_rango_valido(df, col) if col in df.columns else None
            if fuera_7in1 is None:
                continue
            tabla = pd.DataFrame({"Estado": estado, "sin_dato": df[col].isna(), "fuera": fuera_7in1})
            for nombre_estado, grupo in tabla.groupby("Estado"):
                con_dato = (~grupo["sin_dato"]).sum()
                filas.append({
                    "Variable sistema": col_sis,
                    "Estado sistema": nombre_estado,
                    "Variable 7in1": col,
                    "Registros": len(grupo),
                    "7in1 sin dato": int(grupo["sin_dato"].sum()),
                    "7in1 fuera de rango valido": int(grupo["fuera"].sum()),
                    "% fuera de rango (sobre registros con dato)": round(100 * grupo["fuera"].sum() / con_dato, 2)
                    if con_dato else np.nan,
                })
    return pd.DataFrame(filas)


def eventos_fuera_de_umbral(df, estados):
    """Agrupa los registros consecutivos de sistema fuera de umbral en eventos y revisa la 7in1 en cada uno.

    Args:
        df (pd.DataFrame): Dataset sincronizado.
        estados (dict): Columna de sistema -> pd.Series con el estado (resultado de estado_sistema).

    Returns:
        pd.DataFrame: Una fila por evento con inicio, fin, valores de sistema y variables 7in1 fuera de rango.
    """
    filas = []
    for col_sis, estado in estados.items():
        fuera = estado.isin(["Bajo umbral", "Sobre umbral"])
        evento = (estado != estado.shift()).cumsum()       # cambia de numero cada vez que cambia el estado
        for _, idx in df[fuera].groupby(evento[fuera]).groups.items():
            bloque = df.loc[idx]
            fuera_7in1, sin_dato_7in1 = [], []
            for col in columnas_suelo:
                marca = fuera_rango_valido(bloque, col) if col in bloque.columns else None
                if marca is not None and marca.any():
                    fuera_7in1.append(f"{col} ({int(marca.sum())}/{len(bloque)})")
                if col in bloque.columns and bloque[col].isna().all():
                    sin_dato_7in1.append(col)
            filas.append({
                "Variable sistema": col_sis,
                "Estado sistema": estado[idx[0]],
                "Inicio": bloque["Time"].min(),
                "Fin": bloque["Time"].max(),
                "Registros": len(bloque),
                "Minimo": round(bloque[col_sis].min(), 3),
                "Maximo": round(bloque[col_sis].max(), 3),
                "Variables 7in1 fuera de rango (registros)": ", ".join(fuera_7in1) or "-",
                "Variables 7in1 sin dato": ", ".join(sin_dato_7in1) or "-",
            })
    return pd.DataFrame(filas)


# =============================================================================
# EJECUCION POR FINCA
# =============================================================================
for finca in fincas:

    archivo = os.path.join(carpeta, f"{finca}_3Sincronizado.xlsx")
    if not os.path.exists(archivo):
        print(f"{finca}: no se encontro {archivo} -> se omite")
        continue

    df = pd.read_excel(archivo, sheet_name="Dataset_Final")
    df["Time"] = pd.to_datetime(df["Time"])

    # =========================================================================
    # PARTE 1: 7in1 vs CropX
    # =========================================================================
    resumen, diarios, imagenes = [], {}, {}
    for nombre, (col_7in1, col_cropx) in pares.items():
        if col_7in1 not in df.columns or col_cropx not in df.columns:
            print(f"{finca}: falta {col_7in1} o {col_cropx} -> se omite {nombre}")
            continue

        factor = factor_7in1[nombre.split()[0]]
        diario = comparar_por_dia(df, col_7in1, col_cropx, factor)
        diarios[nombre] = diario
        imagenes[nombre] = graficar_par(df, nombre, col_7in1, col_cropx, diario, finca, factor)

        x, y = df[col_7in1] * factor, df[col_cropx]
        pares_validos = pd.concat([x, y], axis=1).dropna()
        if pares_validos.nunique().min() > 1:
            corr_global = round(x.corr(y, method="spearman"), 3)
        else:                                                   # una de las dos series es constante
            corr_global = np.nan
            print(f"{finca} - {nombre}: serie constante en los pares validos -> sin Spearman global")

        resumen.append({
            "Variable": nombre,
            "Columna 7in1": col_7in1,
            "Columna CropX": col_cropx,
            "Dias con Spearman": diario["Spearman 24 h"].notna().sum(),
            "Spearman global": corr_global,
            "Spearman diario promedio": round(diario["Spearman 24 h"].mean(), 3),
            "Diferencia promedio (7in1 - CropX)": round((df[col_7in1] * factor - df[col_cropx]).mean(), 3),
            "Diferencia maxima promedio": round(diario["Diferencia maxima"].mean(), 3),
            "Porcentaje de diferencia maxima promedio (%)": round(diario["Porcentaje de diferencia (%)"].mean(), 2),
            "Fecha de la diferencia maxima": diario["Diferencia maxima"].idxmax()
            if diario["Diferencia maxima"].notna().any() else None,
        })

    archivo_cropx = os.path.join(carpeta, f"{finca}_Comparacion_7in1_CropX.xlsx")
    with pd.ExcelWriter(archivo_cropx, engine="openpyxl") as writer:
        pd.DataFrame(resumen).to_excel(writer, sheet_name="Resumen", index=False)
        for nombre, diario in diarios.items():
            diario.round(3).to_excel(writer, sheet_name=nombre)
            writer.sheets[nombre].add_image(ImagenExcel(imagenes[nombre]), "G2")
    print(f"{finca}: 7in1 vs CropX -> {len(diarios)} variables en {archivo_cropx}")

    # =========================================================================
    # PARTE 2: sistema vs 7in1
    # =========================================================================
    if col_voltaje not in df.columns:
        print(f"{finca}: no hay {col_voltaje} en el sincronizado -> se omite sistema vs 7in1")
        continue
    if col_corriente in df.columns:
        df[col_potencia] = df[col_voltaje] * df[col_corriente]
    # df con los estados de cada variable de sistema, y un booleano indicando si alguna esta fuera de umbral
    estados = {col: estado_sistema(df[col], *umbrales) for col, umbrales in umbrales_sistema.items()
               if col in df.columns}
    fuera_sistema = pd.concat([e.isin(["Bajo umbral", "Sobre umbral"]) for e in estados.values()], axis=1).any(axis=1)

    fig, ruta_figura = graficar_sistema_7in1(df, finca, fuera_sistema)
    #plt.show()                                             # se ve en el notebook
    plt.close(fig)

    tabla_resumen = resumen_fuera_de_rango(df, estados)
    tabla_eventos = eventos_fuera_de_umbral(df, estados)
    conteo_estados = pd.concat({col: e.value_counts() for col, e in estados.items()}, names=["Variable sistema", "Estado"])

    archivo_sistema = os.path.join(carpeta, f"{finca}_Sistema_vs_7in1.xlsx")
    with pd.ExcelWriter(archivo_sistema, engine="openpyxl") as writer:
        conteo_estados.to_frame("Registros").reset_index().to_excel(writer, sheet_name="Estados_sistema", index=False)
        tabla_resumen.to_excel(writer, sheet_name="Resumen_fuera_rango", index=False)
        tabla_eventos.to_excel(writer, sheet_name="Eventos", index=False)
        pd.DataFrame().to_excel(writer, sheet_name="Grafica")
        writer.sheets["Grafica"].add_image(ImagenExcel(ruta_figura), "A1")
    print(f"{finca}: sistema vs 7in1 -> {len(tabla_eventos)} eventos fuera de umbral en {archivo_sistema}")