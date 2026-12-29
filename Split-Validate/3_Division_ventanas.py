# =============================================================================
# 3. DIVISION EN VENTANAS DE TIEMPO
# =============================================================================
# Divide train, validacion y test en ventanas de 3, 6, 8 y 12 h. Cada tamano va
# en su propia carpeta. A cada registro se le agrega:
#     Fecha       dia
#     N_ventana   numero de la ventana dentro del dia (1, 2, ...)
#     Ventana     hora en que empieza la ventana
#
# Entrada: train, validacion y test.xlsx de la carpeta de la division
# Salida:  {3h, 6h, 8h, 12h}/{train, validacion, test}.xlsx en esa misma carpeta

from config import CONJUNTOS, TIPO_DIVISION, VENTANAS_HORAS
from utilidades import carpeta_ronda, guardar_excel, leer_datos, rondas_elegidas


# =========================================================
# FUNCIONES
# =========================================================
def agregar_ventanas(df, horas):
    """Asigna a cada registro su dia y su ventana.

    Args:
        df (pd.DataFrame): Datos con finca y Time.
        horas (int): Tamano de la ventana; debe dividir exacto las 24 h.

    Returns:
        pd.DataFrame: Copia con Fecha, N_ventana y Ventana antes de Time.
    """
    df = df.copy()
    df.insert(1, "Fecha", df["Time"].dt.normalize())
    df.insert(2, "N_ventana", df["Time"].dt.hour // horas + 1)
    df.insert(3, "Ventana", df["Time"].dt.floor(f"{horas}h"))
    return df


# =========================================================
# EJECUCION
# =========================================================
if __name__ == "__main__":
    if any(24 % horas for horas in VENTANAS_HORAS):
        raise ValueError("Cada valor de VENTANAS_HORAS debe dividir exacto las 24 h del dia.")

    for ronda in rondas_elegidas():
        carpeta = carpeta_ronda(ronda)
        conjuntos = {c: leer_datos(carpeta / f"{c}.xlsx") for c in CONJUNTOS}
        print(f"tipo_division: {TIPO_DIVISION} | {ronda}")

        for horas in VENTANAS_HORAS:
            conteo = {}
            for conjunto, df in conjuntos.items():
                df = agregar_ventanas(df, horas)
                guardar_excel(carpeta / f"{horas}h" / f"{conjunto}.xlsx", {conjunto: df})
                conteo[conjunto] = df.groupby(["finca", "Ventana"]).ngroups
            print(f"   {horas}h: ventanas {conteo}")
