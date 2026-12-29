# =============================================================================
# CONFIGURACION DE LA DIVISION Y EL ANALISIS POR VENTANAS (proyecto PAI-New)
# Todo lo que se ajusta a mano esta aqui. Los scripts 1 a 6 y el
# notebook 7 lo importan.
# En Jupyter, reinicie el kernel despues de editar este archivo.
# =============================================================================
from dataclasses import dataclass
from pathlib import Path


# =============================================================================
# 1. RUTAS
# =============================================================================
DIR_BASE = Path(__file__).resolve().parent
DIR_DATOS = Path(R"D:\Estudio\OneDrive - Universidad de Antioquia\Estudio\PAI\Nuevos-Modelos-Paulina\Datos")
DIR_SINCRONIZADOS = DIR_DATOS / "Sincronizacion"
DIR_SALIDA = DIR_BASE / "Resultados"

SUFIJO_DATOS = "Sincronizado_Preprocesado"      # {finca}_{sufijo}.xlsx, salida de Preprocessing
HOJA_SINCRONIZADO = "Dataset_Final"
COL_TIEMPO = "Time"
FRECUENCIA = "30min"
HORAS_REGISTRO = 0.5                 # horas que representa cada registro


# =============================================================================
# 2. FINCAS: ciclo del cultivo y etapas
# =============================================================================
ETAPA_INICIO_CICLO = "Vegetativa"    # el ciclo productivo va del inicio de esta etapa...
ETAPA_FIN_CICLO = "Cosecha"          # ...al fin de esta


@dataclass(frozen=True)
class Finca:
    nombre: str
    fecha_inicio: str                # inicio del ciclo del cultivo (incluye Pre-siembra)
    fecha_fin: str                   # fin del ciclo del cultivo
    rangos: dict                     # {"Etapa": (inicio, fin)}, ambos dias incluidos

    @property
    def ciclo_productivo(self):
        """Inicio de Vegetativa y fin de Cosecha.

        Returns:
            tuple: (str inicio, str fin), ambos dias incluidos.
        """
        return self.rangos[ETAPA_INICIO_CICLO][0], self.rangos[ETAPA_FIN_CICLO][1]

    @property
    def ruta_datos(self):
        """Excel sincronizado y preprocesado de la finca.

        Returns:
            Path: Ruta de {finca}_{SUFIJO_DATOS}.xlsx.
        """
        return DIR_SINCRONIZADOS / f"{self.nombre}_{SUFIJO_DATOS}.xlsx"


FINCAS = [
    Finca(
        nombre="La_Orquidea",
        fecha_inicio="2025-11-24",
        fecha_fin="2026-05-21",
        rangos={
            "Cosecha-1": ("2025-10-21", "2025-11-20"),
            "Descanso": ("2025-11-21", "2025-11-23"),
            "Pre-siembra": ("2025-11-24", "2025-12-04"),
            "Vegetativa": ("2025-12-05", "2026-01-10"),
            "Floración":  ("2026-01-11", "2026-03-09"),
            "Cosecha":    ("2026-03-02", "2026-05-21"),
            "Descanso2": ("2026-05-22", "2026-08-05"),
            "Siembra-nuevo": ("2026-08-06", "2026-10-19")
        },
    ),
    Finca(
        nombre="Venecia",
        fecha_inicio="2026-02-17",
        fecha_fin="2026-12-08",
        rangos={
            "Cosecha-1": ("2025-10-21", "2025-12-21"),
            "Descanso": ("2025-12-22", "2026-02-16"),
            "Pre-siembra": ("2026-02-17", "2026-05-20"),
            "Vegetativa": ("2026-05-21", "2026-06-20"),
            "Floración":  ("2026-06-21", "2026-08-26"),
            "Cosecha":    ("2026-08-27", "2026-12-08"),
            # "Descanso2": ("2026-10-20", "AAAA-MM-DD"),   # activar cuando haya datos después del 19/10/2026
        },
    ),
    Finca(
        nombre="Puerto_Arturo",
        fecha_inicio="2026-02-06",
        fecha_fin="2026-09-01",
        rangos={
            "Descanso": ("2025-10-21", "2026-02-05"),
            "Pre-siembra": ("2026-02-06", "2026-02-09"),
            "Vegetativa": ("2026-02-10", "2026-03-21"),
            "Floración":  ("2026-03-22", "2026-06-14"),
            "Cosecha":    ("2026-06-15", "2026-09-01"),
            "Descanso2": ("2026-09-02", "2026-10-19")
        },
    ),
    Finca(
        nombre="Jair_Arias",
        fecha_inicio="2026-02-14",
        fecha_fin="2026-08-03",
        rangos={
            "Cosecha-1": ("2025-10-22", "2025-10-31"),
            "Descanso": ("2025-11-01", "2026-02-13"),
            "Pre-siembra": ("2026-02-14", "2026-03-15"),
            "Vegetativa": ("2026-03-16", "2026-04-11"),
            "Floración":  ("2026-04-12", "2026-05-24"),
            "Cosecha":    ("2026-05-25", "2026-08-03"),
            "Descanso2": ("2026-08-04", "2026-10-19")
        }
    ),
    Finca(
        nombre="Ciudadela_San_Jose",
        fecha_inicio="2026-05-14",
        fecha_fin="2026-12-15",
        rangos={
            "Cosecha-1": ("2025-11-18", "2026-04-22"),
            "Descanso": ("2026-04-23", "2026-05-13"),
            "Pre-siembra": ("2026-05-14", "2026-05-17"),
            "Vegetativa": ("2026-05-18", "2026-06-16"),
            "Floración":  ("2026-06-17", "2026-08-05"),
            "Cosecha":    ("2026-08-06", "2026-12-15")
        }
    )
]

# Fincas que no entran al analisis: {nombre: motivo}. Para incluir una de nuevo, borre su linea.
FINCAS_DESCARTADAS = {"Jair_Arias": "falta de datos"}

FINCAS = [f for f in FINCAS if f.nombre not in FINCAS_DESCARTADAS]
FINCAS_POR_NOMBRE = {f.nombre: f for f in FINCAS}


# =============================================================================
# 3. RANGO DE DATOS Y VARIABLES (script 1)
# =============================================================================
RANGO_DATOS = "cultivo"              # "cultivo":     inicio de Vegetativa -> fin de Cosecha
                                     # "pre_cultivo": primer dato          -> fin de Cosecha

# Columnas que salen de entrada: metadatos, estimaciones de otros modelos, sistema y NPK.
# agua_total y las humedades _norm se resumen en moisture_total.
COLUMNAS_EXCLUIR = ["lat", "lon", "Fuente", "agua_total"]
PATRONES_NPK = ["nitrogen", "phosphorus", "potassium"]
PATRONES_EXCLUIR = ["_pred", "conductivity_est_", "sis_", "_norm"] + PATRONES_NPK

# Prefijo de las columnas de cada base
PREFIJOS_BASE = {"7in1": ("top_", "medium_", "bottom_"), "CropX": ("cx_",)}

# Variable -> tipo (define su rango fisico, su cambio maximo y su rango optimo)
VARIABLES_MAPPING = {
    "top_moisture_20cm": "moisture",
    "medium_moisture_40cm": "moisture",
    "bottom_moisture_60cm": "moisture",
    "top_temperature_20cm": "temperature",
    "medium_temperature_40cm": "temperature",
    "bottom_temperature_60cm": "temperature",
    "top_conductivity_20cm": "conductivity",
    "medium_conductivity_40cm": "conductivity",
    "bottom_conductivity_60cm": "conductivity",
    "top_ph_20cm": "pH",
    "medium_ph_40cm": "pH",
    "bottom_ph_60cm": "pH",
    "cx_Moisture 20": "moisture",
    "cx_Moisture 41": "moisture",
    "cx_Moisture 66": "moisture",
    "cx_Temperature 20": "temperature",
    "cx_Temperature 41": "temperature",
    "cx_ECpw 20": "conductivity",
    "cx_ECpw 41": "conductivity",
    "cx_ECpw 66": "conductivity",
    "ecpw20_ET": "conductivity",
    "ecpw41_ET": "conductivity",
    "ecpw66_ET": "conductivity",
    "moisture_total": "aguaTotal",
    "radiation": "radiation",
    "air_temperature": "airTemperature",
    "air_humidity": "airHumidity",
}

# Un solo valor por dia: no se analizan por ventanas, pasan directo a la tabla diaria
VARIABLES_DIARIAS = ["Maxradiation", "HoraSol", "Acumradiation", "deltaTemp"]


# =============================================================================
# 4. DIVISION TRAIN / VALIDACION / TEST (script 2)
# =============================================================================
TIPO_DIVISION = "temporal"           # "temporal":  en cada finca, train -> validacion -> test en el tiempo
                                     # "por_finca": una finca es test, otra validacion y el resto train

PORCENTAJES = (56, 14, 30)           # train, validacion, test (solo "temporal")
# PORCENTAJES = (60, 20, 20)
# PORCENTAJES = (70, 20, 10)

RONDA = "ronda_01"                   # "por_finca": ronda que usan los scripts 3 a 6 y notebook 7, o "todas"

CONJUNTOS = ("train", "validacion", "test")

# Cada forma de division tiene su propia carpeta: cambiarla no borra las anteriores
_PORCENTAJES = "_" + "-".join(map(str, PORCENTAJES)) if TIPO_DIVISION == "temporal" else ""
DIR_DIVISION = DIR_SALIDA / f"{TIPO_DIVISION}_{RANGO_DATOS}{_PORCENTAJES}"


# =============================================================================
# 5. VENTANAS DE TIEMPO (scripts 3 y 4)
# =============================================================================
VENTANAS_HORAS = (3, 6, 8, 12)       # una carpeta por tamano: 3h, 6h, 8h y 12h

# Una ventana se descarta si no cumple alguno de estos criterios
MIN_COMPLETITUD = 50                 # % de registros con dato: debe ser MAYOR
MAX_SPIKES = 50                      # % de spikes aislados: debe ser MENOR
MAX_OUTLIERS = 50                    # % de outliers fisicos: debe ser MENOR
                                     # la varianza debe ser distinta de 0

DESCARTAR_SATURACION = False         # True = descartar tambien las ventanas de moisture_total que se quedan
                                     # fijas en 0 (suelo seco) o en 100 (suelo saturado)

# Valores constantes que no cuentan como falta de variabilidad: {tipo: valores}
CONSTANTE_VALIDA = {"radiation": (0,)}                           # radiacion 0 = noche
if not DESCARTAR_SATURACION:
    CONSTANTE_VALIDA["aguaTotal"] = (0, 100)

VALID_RANGES = {                     # fuera de este rango = outlier fisico
    "conductivity": (0, 5), "temperature": (10, 30), "pH": (3, 9),
    "radiation": (0, 1000), "moisture": (0, 100), "airTemperature": (10, 50),
    "airHumidity": (20, 100),
}
MAX_CHANGE = {                       # salto que va y vuelve en un solo registro = spike aislado
    "conductivity": 0.8, "temperature": 1, "pH": 0.5, "radiation": 200,
    "moisture": 10, "airTemperature": 6, "airHumidity": 25,
}

# Otras alarmas: solo se informan, no deciden nada. Lo que se aprende sale de train
OTRAS_ALARMAS = ["Historica", "Cambio brusco", "MAD", "Multivariable"]
PERCENTILES = (0.01, 0.99)           # historica: fuera de P1-P99 de train
VENTANA_MAD, UMBRAL_MAD = 48, 4      # MAD: contra los 48 registros anteriores (24 h)
CONTAMINACION = 0.01                 # multivariable: Isolation Forest por base

UMBRAL_ROJO = 50                     # "% descartadas" se pinta de rojo por encima de este valor


# =============================================================================
# 6. ANALISIS DIARIO (script 5)
# =============================================================================
RANGOS_OPTIMOS = {
    "conductivity": (0.5, 3.0),      # dS/m (500 a 3000 uS/cm)
    "temperature": (18, 22),
    "pH": (5.5, 7.0),
    "radiation": (0, 1000),
    "aguaTotal": (60, 100),          # reemplaza la humedad por profundidad
    "airTemperature": (10, 30),      # dia entre 18 y 25, noche entre 10 y 20
    "airHumidity": (50, 80),
}
RANGOS_OPTIMOS_DIARIOS = {
    "Maxradiation": (400, 800),      # maximo del dia
    "HoraSol": (2, 8),               # 4 a 6 aceptable, optimo de 6 a 8
    "Acumradiation": (2000, 5000),   # 2000 a 3000 aceptable, optimo de 3000 a 5000
    "deltaTemp": (5, 10),
}

# =============================================================================
# 7. CORRELACION Y PCA, SOLO CON TRAIN (script 6 y notebook 7)
# =============================================================================
VENTANA_ANALISIS = 6                 # carpeta de la que salen los datos: 3 | 6 | 8 | 12

EQUIVALENCIA_PROFUNDIDAD = {41: 40, 66: 60}     # profundidad de CropX -> profundidad de la 7in1
UMBRAL_SPEARMAN = 0.5                # por encima, el par se marca como redundante
MIN_REGISTROS_SPEARMAN = 12          # registros minimos del dia (6 h) para el Spearman diario

EXCLUIR_PCA = []                     # variables que no entran al PCA, p. ej. ["bottom_ph_60cm"]
VARIANZA_OBJETIVO = 80               # % de varianza que deben sumar los componentes de la importancia
ESTADISTICOS = ["mean", "median", "std", "max", "min", "#HFOP", "#VFOP", "PDiffA"]
ESTADISTICOS_PCA = ESTADISTICOS      # columnas del reporte diario que entran al PCA, p. ej. ["mean", "std"]


# =============================================================================
# 8. MENSAJES
# =============================================================================
MENSAJES_ADVERTENCIA = {
    "conductivity_low": "Bajo: Disponibilidad de nutrientes limitados, Fertilizar.",
    "conductivity_high": "Alto: Estrés salino, Se puede reducir el rendimiento por encima del 10%.",
    "aguaTotal_low": "Bajo: Regar.",
    "aguaTotal_high": "Alto: Drenar, airear el suelo.",
    "temperature_low": "Bajo: Ralentizacion del crecimiento.",
    "temperature_high": "Alto: Estrés termico, afecta la absorcion de nutrientes.",
    "pH_low": "Bajo: Suelo demasiado acido. Limitación en la disponibilidad de nutrientes",
    "pH_high": "Alto: Suelo alcalino. Deficiencias micronutricionales",
    "airTemperature_low": "Bajo: Aumentan la susceptibilidad a enfermedades.",
    "airTemperature_high": "Alto: Altera al cuajado del fruto.",
    "deltaTemp_low": "Bajo: Afectaciones en la producción.",
    "deltaTemp_high": "Alto: Afecta la producción.",
    "airHumidity_low": "Bajo: Disminucion de transpiracion y calcio en el fruto.",
    "airHumidity_high": "Alto: Mayor probabilidad de enfermedades por hongos.",
    "Maxradiation_low": "Bajo: No activa fotosintesis.",
    "Maxradiation_high": "Alto: Disminuye su capacidad fotosintetica por estres.",
    "HoraSol_low": "Bajo: Horas de sol insuficientes.",
    "HoraSol_high": "Alto: Horas de sol en exceso",
    "Acumradiation_low": "Bajo: Deficit energetico para la planta",
    "Acumradiation_high": "Alto: Riesgo de estres para la planta"
}
