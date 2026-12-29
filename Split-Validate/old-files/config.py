# =============================================================================
# CONFIGURACION DEL PREPROCESAMIENTO (proyecto PAI-New)
# Todo lo que se ajusta a mano esta aqui. Los scripts 1 a 4 lo importan.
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
    def ruta_sincronizado(self):
        """Excel sincronizado de la finca.

        Returns:
            Path: Ruta de {finca}_3Sincronizado.xlsx.
        """
        return DIR_SINCRONIZADOS / f"{self.nombre}_3Sincronizado.xlsx"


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
FINCAS_POR_NOMBRE = {f.nombre: f for f in FINCAS}


# =============================================================================
# 3. VARIABLES
# =============================================================================
# No son mediciones: metadatos, estimaciones de modelos y telemetria de sistema
COLUMNAS_EXCLUIR = ["lat", "lon", "Fuente"]
PATRONES_EXCLUIR = ["_pred", "conductivity_est_", "sis_",
                    "nitrogen", "phosphorus", "potassium"]        # NPK descartado de entrada

# Prefijo de las columnas de cada base
PREFIJOS_BASE = {"7in1": ("top_", "medium_", "bottom_"), "CropX": ("cx_",)}

# Variable -> (base, tipo, profundidad)
VARIABLES_MAPPING = {
    "top_moisture_20cm": ("7in1", "moisture", 20),
    "medium_moisture_40cm": ("7in1", "moisture", 40),
    "bottom_moisture_60cm": ("7in1", "moisture", 60),
    "top_temperature_20cm": ("7in1", "temperature", 20),
    "medium_temperature_40cm": ("7in1", "temperature", 40),
    "bottom_temperature_60cm": ("7in1", "temperature", 60),
    "top_conductivity_20cm": ("7in1", "conductivity", 20),
    "medium_conductivity_40cm": ("7in1", "conductivity", 40),
    "bottom_conductivity_60cm": ("7in1", "conductivity", 60),
    "top_ph_20cm": ("7in1", "pH", 20),
    "medium_ph_40cm": ("7in1", "pH", 40),
    "bottom_ph_60cm": ("7in1", "pH", 60),
    "cx_Moisture 20": ("CropX", "moisture", 20),
    "cx_Moisture 41": ("CropX", "moisture", 41),
    "cx_Moisture 66": ("CropX", "moisture", 66),
    "cx_Temperature 20": ("CropX", "temperature", 20),
    "cx_Temperature 41": ("CropX", "temperature", 41),
    "cx_ECpw 20": ("CropX", "conductivity", 20),
    "cx_ECpw 41": ("CropX", "conductivity", 41),
    "cx_ECpw 66": ("CropX", "conductivity", 66),
    "radiation": ("Ambiente", "radiation", None),
    "air_temperature": ("Ambiente", "airTemperature", None),
    "air_humidity": ("Ambiente", "airHumidity", None),
    "agua_total": ("Ambiente", "aguaTotal", None),
}
EQUIVALENCIA_CROPX = {20: 20, 40: 41, 60: 66}                     # profundidad 7in1 -> CropX


# =============================================================================
# 4. DIVISION TRAIN / VALIDACION / TEST (script 2)
# =============================================================================
TIPO_DIVISION = "temporal"           # "temporal":  en cada finca, train -> validacion -> test en el tiempo
                                     # "por_finca": una finca es test, otra validacion y el resto train
INCLUIR_INFO_ANTERIOR = False        # False = solo ciclo productivo | True = desde el primer dato

PORCENTAJES = (56, 14, 30)           # train, validacion, test (solo "temporal")
# PORCENTAJES = (60, 20, 20)
# PORCENTAJES = (70, 20, 10)

RONDA = "ronda_01"                   # "por_finca": ronda que analiza el script 4

CONJUNTOS = ("train", "validacion", "test")

# Cada forma de division tiene su propia carpeta: cambiarla no borra las anteriores
_PERIODO = "con_info_anterior" if INCLUIR_INFO_ANTERIOR else "solo_ciclo"
_PORCENTAJES = "_" + "-".join(map(str, PORCENTAJES)) if TIPO_DIVISION == "temporal" else ""
DIR_DIVISION = DIR_SALIDA / f"{TIPO_DIVISION}_{_PERIODO}{_PORCENTAJES}"


# =============================================================================
# 5. DECISION DE FINCA (script 3)
# =============================================================================
UMBRAL_COMPLETITUD = 50              # % minimo en train por base; si fallan las dos, sale la finca


# =============================================================================
# 6. ANOMALIAS (Val_Clean_v2.py)
# =============================================================================
VALID_RANGES = {
    "conductivity": (0, 5), "temperature": (10, 30), "pH": (3, 9),
    "radiation": (0, 1000), "moisture": (0, 100), "airTemperature": (10, 50),
    "airHumidity": (20, 100),
}
MAX_CHANGE = {
    "conductivity": 0.8, "temperature": 1, "pH": 0.5, "radiation": 200,
    "moisture": 10, "airTemperature": 6, "airHumidity": 25,
}
FLAGS = {1: "Fisica", 2: "Historica", 3: "Spike", 4: "Cambio brusco", 5: "MAD", 6: "Multivariable"}
PERCENTILES = (0.01, 0.99)           # anomalia historica, ajustada en train
VENTANA_MAD, UMBRAL_MAD = 48, 4      # 48 registros anteriores (24 h)
CONTAMINACION = 0.01                 # Isolation Forest


# =============================================================================
# 7. ANALISIS DIARIO POR VENTANAS (script 4)
# =============================================================================
VENTANA_HORAS = 6                    # 3 | 6 | 8 | 12
MIN_PRESENCIA = 50                   # % de datos reales: la ventana pasa si es MAYOR
MAX_ANOMALIAS = 50                   # % de spikes o de fisicas: la ventana pasa si es MENOR
UMBRAL_SPEARMAN = 0.5
MIN_PUNTOS_SPEARMAN = 5              # pares minimos por ventana
MAX_CORTE_RACHA = 24                 # horas sin evaluar que cortan una racha fuera de optimo
UMBRAL_SOL = 120                     # W/m2 para contar una hora de sol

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
