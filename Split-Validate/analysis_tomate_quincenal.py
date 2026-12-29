# app/analysis_tomate_quincenal.py
import os
import logging
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from utils_parametros import cargar_parametros_finca
import json
from sklearn.preprocessing import StandardScaler
from pyod.models.mad import MAD
import joblib

logger = logging.getLogger(__name__)

# DEBUG toggles
PAI_DEBUG = os.environ.get("PAI_DEBUG", "0") == "1"
PAI_DEBUG_SAMPLES = int(os.environ.get("PAI_DEBUG_SAMPLES", "20"))

# --- CONFIG / FALLBACKS ---
try:
    from config import MENSAJES_ADVERTENCIA, RANGOS_OPTIMOS
except Exception:
    print("Documento de configuración no disponible")

# try util wrappers if available
#try:
#    from utils import transformar_moisture as util_transformar_moisture, evaluar_variable as util_evaluar_variable
#except Exception:
#    util_transformar_moisture = None
#    util_evaluar_variable = None

# -------------------------
# TRANSFORMACIONES / CLAMP
# -------------------------
# Evaluando esta función 
#..............................................................................
def transformar_moisture(valor, capa, parametros_finca):
    try:
        if valor is None:
            return None
        v = float(valor)
    except Exception:
        return None
    
    if not parametros_finca:
        return None
    if capa not in parametros_finca[0]["moisture"]:
        return None
    pmp = parametros_finca[0]["moisture"][capa]["PMP"]
    cc  = parametros_finca[0]["moisture"][capa]["CC"]
    if cc <= pmp:
        return None

    out = (v - pmp) / (cc - pmp) * 100
    val_norm=float(np.clip(out, 0, 100))

    if not np.isfinite(out):
        return None

    return val_norm
#....................................................................................................

def calculo_cropXec(registros: Dict[str, List[float]],depth_cm) -> List[float]:
    """
    Calcula el valor de la conductividad electrica teniendo como referencia las medidas del corpX para 
    las diferentes fincas.
    """

    depth_map = {20: "top",40: "medium",60: "bottom"}
    suffix = depth_map.get(depth_cm)

    if suffix:
        nitrogen_s1 = registros.get(f"nitrogen_{suffix}", [])
        phosphorus_s1 = registros.get(f"phosphorus_{suffix}", [])
        potassium_s1 = registros.get(f"potassium_{suffix}", [])
        ph_s1 = registros.get(f"pH_{suffix}", [])
        moisture_s1 = registros.get(f"moisture_{suffix}", [])
        temperature_s1 = registros.get(f"temperature_{suffix}", [])
        conductivity_s1 = registros.get(f"conductivity_{suffix}", [])

        air_temperature = registros.get("airTemperature",[])
        air_humidity = registros.get("airHumidity",[])

    df_ec = pd.DataFrame({"depth_cm": [depth_cm] * len(nitrogen_s1),
                          "nitrogen_s1": nitrogen_s1,
                          "phosphorus_s1": phosphorus_s1,
                          "potassium_s1": potassium_s1,
                          "ph_s1": ph_s1,
                          "moisture_s1": moisture_s1,
                          "temperature_s1": temperature_s1,
                          "conductivity_s1": conductivity_s1,
                          "air_temperature": air_temperature,
                          "air_humidity": air_humidity})
    
    X = df_ec.copy()

    X["conductivity_s1"] = X["conductivity_s1"] / 1000

    column_order = ["depth_cm","nitrogen_s1","phosphorus_s1","potassium_s1","ph_s1",
                "moisture_s1","temperature_s1","conductivity_s1","air_temperature","air_humidity"]

    X = X[column_order]

    atipicos_ec = detectar_anomalias_robusto(X)
    X_corr = corregir_ruido_hampel(X, atipicos_ec)

    data = joblib.load("./modelos/rf_pipeline.pkl")

    model_loaded = data["model"]
    scaler_loaded = data["scaler"]

    X_new_scaled = scaler_loaded.transform(X_corr)
    preds_ec = model_loaded.predict(X_new_scaled)

    return preds_ec.tolist()
#..............................................................................
def calcular_moisture_total(registros: Dict[str, List[float]]) -> List[float]:
    """
    Calcula moisture total normalizada a partir de las capas top, medium y bottom.
    Devuelve lista de valores promedio por hora (o medición).
    """
    moisture_top = registros.get("moisture_top", [])
    moisture_med = registros.get("moisture_medium", [])
    moisture_bottom = registros.get("moisture_bottom", [])

    longitud = max(len(moisture_top), len(moisture_med), len(moisture_bottom))
    resultado = []

    for i in range(longitud):
        vals = []
        for arr in (moisture_top, moisture_med, moisture_bottom):
            if i < len(arr) and arr[i] is not None and np.isfinite(arr[i]):
                vals.append(arr[i])
        if vals:
            promedio = sum(vals) / len(vals)
            resultado.append(promedio)
        else:
            resultado.append(None)
    return resultado
#..............................................................................
def clamp_for_variable(var: str, val: Any):
    """
    Normaliza/clampea un valor antes de añadirlo a registros_globales o máximos.
    Devuelve None si inválido.
    """
    if val is None:
        return None
    try:
        v = float(val)
    except Exception:
        return None
    if not np.isfinite(v):
        return None

    low_var = var.lower()
    if low_var.startswith("moisture_") or "humidity" in low_var:
        if v < 0: return 0.0
        if v > 110: return 110.0
        return round(v, 3)
    if low_var.startswith("ph") or low_var.startswith("ph_"):
        if v < 0 or v > 14: return None
        return round(v, 3)
    if "temperature" in low_var or "temp" in low_var:
        if v < -50 or v > 80: return None
        return round(v, 3)
    if "radiation" in low_var:
        if v < 0: return None
        return round(v, 3)
    if "conductivity" in low_var or low_var.startswith("nitrogen") or low_var.startswith("phosphorus") or low_var.startswith("potassium"):
        if v < 0: return None
        if abs(v - round(v)) < 1e-9: return int(round(v))
        return round(v, 3)
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return round(v, 3)

def evaluar_variable(nombre, valor, min_val, max_val): 
    """
    Envoltura para la función de evaluación; devuelve (estado, mensaje).
    """
    #if util_evaluar_variable is not None:
    #    return util_evaluar_variable(nombre, valor, min_val, max_val)
    try:
        if valor is None:
            return "ok", ""
        v = float(valor)
    except Exception:
        return "ok", ""
    if v < min_val:
        return "bajo", MENSAJES_ADVERTENCIA.get(f"{nombre}_low", "")
    if v > max_val:
        return "alto", MENSAJES_ADVERTENCIA.get(f"{nombre}_high", "")
    return "ok", ""

# -------------------------
# DETECCION ATIPICOS (robusta)
# -------------------------
def detectar_anomalias_robusto(
    df: pd.DataFrame,
    umbral_cv_ruido: float = 2.0,
    umbral_std_sin_cambio: float = 1e-4
) -> Dict[str, List[str]]:
    """
    Detecta anomalías en base a:
    1. No varía durante un largo periodo.
    2. Valores con demasiado ruido.
    3. MAD automático (robusto) + fuera de rangos definidos.
    4. Anomalías multivariadas con Isolation Forest.
    """
    if df is None or not hasattr(df, "columns"):
        return {}

    resultado = {}
    columnas_validas = [c for c in df.columns if c.split("_")[0] in RANGOS_OPTIMOS]
    df_num = df[columnas_validas].apply(pd.to_numeric, errors="coerce")
    df_num = df_num.replace([np.inf, -np.inf], np.nan).dropna()
    scaler = StandardScaler()
    x_scaled=scaler.fit_transform(df_num)
    # ===============================
    # 4. Isolation Forest multivariado
    # ===============================
    anomalos_iforest_idx = []
    if df_num.shape[0] >= 10:
        iforest = IsolationForest(contamination=0.05, random_state=42)
        etiquetas = iforest.fit_predict(x_scaled)
        anomalos_iforest_idx = df_num.index[etiquetas == -1]

    # ===============================
    # Escalado global para MAD
    # ===============================
    
    X_std_mad = pd.DataFrame(
        df_num,
        columns=df_num.columns,
        index=df_num.index
    )

    mad_model = MAD(threshold=3.5)

    for col in columnas_validas:
        serie = pd.to_numeric(df[col], errors="coerce").dropna()
        if serie.shape[0] < 5:
            continue

        advertencias = []

        # 1. Sin variación
        if serie.std() < umbral_std_sin_cambio:
            advertencias.append("Prácticamente sin variación")

        # 2. Ruido (CV)
        cv = serie.std() / (np.abs(serie.mean()) + 1e-9)
        if cv > umbral_cv_ruido:
            advertencias.append("Alta variabilidad (ruido)")

        # ===============================
        # 3. MAD automático + rango físico
        # ===============================
        if col in X_std_mad.columns:
            datos = X_std_mad[col].values.reshape(-1, 1)
            if np.std(datos) == 0:
                labels = np.zeros(len(datos))  # no hay outliers
            else:
                labels = mad_model.fit_predict(datos)  # 1 = outlier

            low, high = RANGOS_OPTIMOS[col.split("_")[0]]
            valores_originales = df_num[col].values
            porc_anom= (sum(labels)/len(labels))*100

            mask = (labels == 1) & (
                (valores_originales < low) |
                (valores_originales > high)
            )

            if mask.sum() > 0:
                valores_fuera = [i.round(2) for i in valores_originales[mask]]
                advertencias.append(
                    f"{porc_anom.round(2)}% anomalias, {int(mask.sum())} valores atípicos fuera de rango ({valores_fuera})")

        # 4. Multivariado
        if col in df_num.columns:
            if df_num.loc[anomalos_iforest_idx, col].notna().any():
               advertencias.append("Participa en anomalías multivariadas")

        if advertencias:
            resultado[col] = advertencias

    return resultado
# ----------------------------------------
# Sección de preprocesamiento para modelos
# Filtros para corrección de ruido
# Se devuelve dataset corregido df_corr
# --------------------------------------- 
def hampel_filter(series, window_size=6, n_sigmas=3.5):
    """
    Filtro Hampel mejorado:
    - Ventana centrada
    - MAD ajustado
    - Reemplaza valores atípicos por la mediana local
    """
    
    x = series.values
    n = len(x)

    new_x = x.copy()
    outliers = np.zeros(n)

    k = window_size
    t = n_sigmas

    for i in range(n):
        # Ventana centrada
        i0 = max(i - k, 0)
        i1 = min(i + k, n - 1)
        window = x[i0:i1+1]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        #mad_adj = 1.4826 * mad  # escala consistente con N(0,1)

        if mad == 0:
            continue
        if np.abs(x[i] - median) > t * mad:
            outliers[i] = 1
            new_x[i] = median

    # Regresa mismo formato que tu función original
    return pd.Series(new_x, index=series.index)


def corregir_ruido_hampel(df: pd.DataFrame, reporte_anomalias: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Aplica filtro Hampel solo a variables marcadas como ruidosas.
    """
    df_corr = df.copy()

    for var, advertencias in reporte_anomalias.items():
        if not any("ruido" in a.lower() for a in advertencias):
            continue

        s = df_corr[var]
        if "moisture" in var.lower():
            df_corr[var] = hampel_filter(s, window_size=2, n_sigmas=4.5)
        elif "conductivity" in var.lower() or "ec" in var.lower():
            df_corr[var] = hampel_filter(s, window_size=20, n_sigmas=3.5)
        elif "temperature" in var.lower() or "temp" in var.lower():
            df_corr[var] = hampel_filter(s, window_size=40, n_sigmas=3)

    return df_corr

# -------------------------
# PROCESAR ENTRADAS POR DÍA
# -------------------------
def _procesar_dia_entradas(entradas: List[Dict[str, Any]],
                           debug_store: Optional[Dict[str, Dict[str, Any]]] = None
                           ) -> Tuple[Dict[str, float], Dict[str, list], Dict[str, list], List[float]]:
    """
    Procesa un día de entradas:
      - Preprocesamiento de variables
      - transforma humedad y otras variables
      - calcula moisture total normalizada (aguaTotal_normalizada)
      - contabiliza horas fuera de rango y advertencias
      - retorna lista de radiación diaria
    """
    fuera_rango = defaultdict(float)
    fuera_rango2 = defaultdict(float)
    advertencias = defaultdict(list)
    registros = defaultdict(list)
    registros_procesados = defaultdict(list)
    radiacion_dia = []
    horas_sol, radiacion_acumulada, Maxradiation,deltaTemp = 0.0, 0.0, 0.0, 0.0
    INTERVALO_HORAS = 0.5
    UMBRAL_SOL = 200 # para cada cultivo

    for ent in entradas:

        soil = ent.get("soil", {}) or {}
        env = ent.get("environment", {}) or {}

        # FECHAS
        raw_val = ent.get("date")
        if raw_val is None:
            registros["time"].append(None)
        else:
            registros["time"].append(raw_val)
        
        # EC,PH,TEMP POR CAP
        for capa in ("top", "medium", "bottom"):
            s = soil.get(capa, {}) or {}
            for variable in ("nitrogen", "phosphorus", "potassium", "conductivity", "temperature", "pH"):
                raw_val = s.get(variable)
                key = f"{variable}_{capa}"
                key2 = (f"{variable}_s1").lower()
                if raw_val is None:
                    registros[key].append(None)
                    continue
                try:
                    val_proc = float(raw_val)
                except Exception:
                    val_proc = None

                registros[key].append(val_proc)
        
        # MOISTURE POR CAPA (transformar)
        for capa in ("top", "medium", "bottom"):
            s = soil.get(capa, {}) or {}
            raw_val = s.get("moisture")
            key = f"moisture_{capa}"
            if raw_val is None:
                registros[key].append(None)
                continue
            try:
                val_proc = float(raw_val)
            except Exception:
                val_proc = None

            parametros_finca=cargar_parametros_finca(nombre_finca="Venecia")
            val_proc = transformar_moisture(raw_val, capa,parametros_finca)
            if val_proc is not None:
                val_proc = abs(val_proc)
            registros[key].append(val_proc)

        # ENTORNO
        for var in ("radiation", "airTemperature", "airHumidity"):
            raw_val = env.get(var)
            if raw_val is None:
                registros[var].append(None)
                continue
            try:
                val_proc = float(raw_val)
            except Exception:
                val_proc = None
            registros[var].append(val_proc)
#..............................................................................        
        #Calculo de DeltaTemp
        deltaTemp=max(registros["airTemperature"])-min(registros["airTemperature"])
#..............................................................................        
        # RADIACION diaria
        r = env.get("radiation")
        try:
            rv = float(r)
            if np.isfinite(rv):
                radiacion_dia.append(rv)
        except Exception:
            pass

    # -----------------------------
    # HUMEDAD TOTAL NORMALIZADA
    # -----------------------------
    registros["aguaTotal_normalizada"] = calcular_moisture_total(registros)

    # -----------------------------
    # CONDUCTIVIDAD ELECTRICA CROPX
    # -----------------------------
    registros["conductivity_preds_20"] =calculo_cropXec(registros,20)
    registros["conductivity_preds_40"] =calculo_cropXec(registros,40)
    registros["conductivity_preds_60"] =calculo_cropXec(registros,60)

    # -----------------------------
    # RADIACION maxima del día
    # -----------------------------
    #..............................................................................
    valid_radiation = [r for r in radiacion_dia if r is not None and np.isfinite(r)]
    for r in valid_radiation:
        if r >= UMBRAL_SOL:
            horas_sol += INTERVALO_HORAS 
    if valid_radiation:
        Maxradiation = max(valid_radiation)
        radiacion_acumulada = sum(r * INTERVALO_HORAS for r in valid_radiation if r and r >= 200) 
    #..............................................................................

    registros_procesados["Maxradiation"]=Maxradiation
    registros_procesados["HoraSol"]= horas_sol
    registros_procesados["Acumradiation"]= radiacion_acumulada
    registros_procesados["deltaTemp"]=deltaTemp

    # -----------------------------
    # EVALUAR VARIABLES DATO A DATO EN REGISTROS Y REGISTROS PROCESADOS
    # -----------------------------
    for var, valores in registros.items():
        nombre_base = var.split("_")[0]
        if nombre_base not in RANGOS_OPTIMOS:
            continue
        low, high = RANGOS_OPTIMOS[nombre_base]
        for v in valores:
            if v is None or not np.isfinite(v):
                continue

            estado, msg = evaluar_variable(nombre_base, v, low, high)
            if estado != "ok":
                fuera_rango[var] += 0.5
                if msg and msg not in advertencias[var]:
                    advertencias[var].append(msg)

    for var, valores in registros_procesados.items():
        nombre_base = var.split("_")[0]
        
        if nombre_base not in RANGOS_OPTIMOS:
            continue
        low, high = RANGOS_OPTIMOS[nombre_base]
        if  valores is None or not np.isfinite(valores):
            continue
        estado, msg = evaluar_variable(nombre_base, valores, low, high)
        if estado != "ok":
            fuera_rango2[var] += 1 # Este hace referente al num de días
            if msg and msg not in advertencias[var]:
                advertencias[var].append(msg)
    

    return fuera_rango, fuera_rango2, registros,registros_procesados, advertencias

# -------------------------
# PREPARACION DATAFRAME
# -------------------------

def preparar_dataframe(df, columna_tiempo):
    if df.empty:
        return df

    df[columna_tiempo] = pd.to_datetime(df[columna_tiempo], errors="coerce")
    df = df.set_index(columna_tiempo)
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")

    df_interp = df.interpolate(method="time").ffill().bfill()
    atipicos = detectar_anomalias_robusto(df_interp)
    df_corr = corregir_ruido_hampel(df_interp, atipicos)

    return df_corr, atipicos

# -------------------------
# FUNCION PRINCIPAL
# -------------------------
def analyze_tomate_quincenal(telemetry_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Procesa los datos de telemetría de tomate de forma quincenal.
    
    Args:
        telemetry_data: lista de dicts con datos diarios de sensores y ambiente.

    Returns:
        dict: {
            "reporte_diario": {fecha: resultado de _procesar_dia_entradas, ...},
            "resumen_quincenal": {
                "maximos_variables": {...},
                "minimos_variables": {...},
                "dias_fuera_rango": {var: num_dias, ...},
                "mensajes_alerta": {var: [mensajes], ...}
            }
        }
    """
    if not telemetry_data:
        return {"reporte_diario": {}, "resumen_quincenal": {}}

    # Agrupar datos por fecha
    dias = defaultdict(list)
    for entry in telemetry_data:
        dt = entry.get("date")
        if not dt:
            continue
        try:
            fecha = datetime.fromisoformat(dt).date()
        except Exception:
            continue
        dias[fecha].append(entry)

    dias_fuera_rango = defaultdict(set)
    acumulado_fuera_rango = defaultdict(int)
    acumulado_advertencias = defaultdict(set)
    lista_dfs = []
    lista_dfs2 = []
    df_total = pd.DataFrame()
    df_total_proc = pd.DataFrame()
    metricas_diarias = {}

    # Procesar cada día
    for fecha, entradas in sorted(dias.items()):
    # -----------------------------
    # PROCESAR ENTRADAS DEL DÍA
    # -----------------------------
        fuera_rango, fuera_rango2, registros, registros_procesados, advertencias= _procesar_dia_entradas(
        entradas)

        # Guardar métricas del día (para reporte diario después)
        metricas_diarias[fecha] = {
        "fuera_rango": fuera_rango,
        "advertencias": advertencias
        }

        for var, horas in fuera_rango.items():
            acumulado_fuera_rango[var] += horas

        for var, horas in fuera_rango.items():
            if horas >= 5:
                dias_fuera_rango[var].add(fecha)
                acumulado_advertencias[var].update(advertencias[var])

        for var, dias in fuera_rango2.items():
            if dias >= 1:
                dias_fuera_rango[var].add(fecha)
                acumulado_advertencias[var].update(advertencias[var])

        try:
            df_raw = pd.DataFrame.from_dict(registros, orient="index").transpose()
            df_proc = pd.DataFrame.from_dict(registros_procesados, orient="index").transpose()

            # RAW: convertir time correctamente
            if "time" in df_raw.columns:
                df_raw["time"] = pd.to_datetime(df_raw["time"], errors="coerce")
                df_raw["fecha"] = df_raw["time"].dt.date
            else:
                df_raw["fecha"] = fecha  # fallback

            # PROCESADO: ya es diario
            df_proc["fecha"] = fecha

            lista_dfs.append(df_raw)
            lista_dfs2.append(df_proc)

        except Exception:
            continue

    # Concatenar una sola vez
    df_total = pd.concat(lista_dfs, ignore_index=True)
    df_total_proc = pd.concat(lista_dfs2, ignore_index=True)

    #------------------------------------------
    # LIMPIEZA DE DATOS Y DETECCION DE ATIPICOS
    # ----------------------------------------- 
    try:
        df_corr, atipicos_raw = preparar_dataframe(df_total, "time")
        df_corr_proc, atipicos_proc = preparar_dataframe(df_total_proc, "fecha")
    except Exception:
        print("Error al procesar los dataframes")

    if not df_corr.empty:
        df_corr["fecha"] = df_corr.index.date

    if not df_corr_proc.empty:
        df_corr_proc["fecha"] = df_corr_proc.index.date

    # -----------------------------
    # CONSTRUIR REPORTE DIARIO
    # -----------------------------
    
    reporte_diario = {}

    for fecha, datos in metricas_diarias.items():
        fecha_str = str(fecha)

        # Estadísticas RAW
        if not df_corr.empty:
            df_dia_raw = df_corr[df_corr["fecha"] == fecha]
            stats_raw = df_dia_raw.mean(numeric_only=True).to_dict() if not df_dia_raw.empty else {}
        else:
         stats_raw = {}

        # Estadísticas PROC
        if not df_corr_proc.empty:
            df_dia_proc = df_corr_proc[df_corr_proc["fecha"] == fecha]
            stats_proc = df_dia_proc.mean(numeric_only=True).to_dict() if not df_dia_proc.empty else {}
        else:
            stats_proc = {}

        reporte_diario[fecha_str] = {
            #"sensores": stats_raw,
            #"procesado": stats_proc,
            "horas_fuera_rango": datos["fuera_rango"],
            "advertencias": datos["advertencias"]}

    # -----------------------------
    # ACUMULAR METRICAS PARA RESUMEN QUINCENAL
    # -----------------------------
    dias_fuera_rango = {
    k: {"cantidad": len(v),
        "fechas": [str(fecha) for fecha in v]}
    for k, v in dias_fuera_rango.items()
}
    
    dias_atipicos = defaultdict(set)

    for var, msgs in atipicos_raw.items():
            if msgs:  # hubo al menos una anomalía ese día
                dias_atipicos[var].add(fecha)
            for m in msgs:
                if m:
                    acumulado_advertencias[var].add(m) 
    
    for var, msgs in atipicos_proc.items():
        if msgs:  # hubo al menos una anomalía ese día
            dias_atipicos[var].add(fecha)
        for m in msgs:
            if m:
                acumulado_advertencias[var].add(m) 
    
    acumulado_advertencias = {k: list(v) for k, v in acumulado_advertencias.items()}

    maximos1 = df_corr.max(numeric_only=True).round(3).to_dict()
    maximos2 = df_corr_proc.max(numeric_only=True).round(3).to_dict()

    minimos1 = df_corr.min(numeric_only=True).round(3).to_dict()
    minimos2 = df_corr_proc.min(numeric_only=True).round(3).to_dict()

    maximos = {**maximos1, **maximos2}
    minimos = {**minimos1, **minimos2}

    resumen_quincenal = {
        "maximos_variables": maximos,
        "minimos_variables": minimos,
        "dias fuera de rango por más de 5 horas": dict(dias_fuera_rango),
        "mensajes_alerta": acumulado_advertencias
    }

    return {
        #"reporte_diario": reporte_diario,
        "resumen_quincenal": resumen_quincenal
    }

with open("./data/Venecia_15.json", "r", encoding="utf-8") as f:
    telemetry_data = json.load(f)

resultado = analyze_tomate_quincenal(telemetry_data)

with open("./data/reporte_quincenal_Venecia.json", "w", encoding="utf-8") as f:
    json.dump(resultado, f, indent=2, ensure_ascii=False)



