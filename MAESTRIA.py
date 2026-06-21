# ============================================================
# TABLERO INTERACTIVO - MODELO DE ALERTA TEMPRANA ISIMANCHI
# Simulación Monte Carlo para proyectos de inversión minera
# bajo administración pública
# ============================================================

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.stats import spearmanr


# ============================================================
# 1. CONFIGURACIÓN GENERAL DE LA APLICACIÓN
# ============================================================

st.set_page_config(
    page_title="Modelo de Alerta Temprana - Isimanchi",
    page_icon="⚠️",
    layout="wide"
)

st.title("Modelo interactivo de alerta temprana para el proyecto Isimanchi")

st.markdown(
    """
    Este tablero permite visualizar de manera didáctica el funcionamiento de un modelo de alerta temprana
    para proyectos de inversión minera bajo administración pública. El modelo integra una fase cualitativa
    de identificación y jerarquización de riesgos, junto con un módulo cuantitativo de simulación Monte Carlo
    aplicado al proyecto Isimanchi.
    """
)


# ============================================================
# 2. FUNCIONES DEL MODELO
# ============================================================

def beta_pert(minimo, mas_probable, maximo, lamb=4, size=1):
    """
    Genera valores aleatorios con distribución Beta-PERT.
    Se utiliza para modelar la volatilidad porcentual del CAPEX.
    """

    if not (minimo <= mas_probable <= maximo):
        raise ValueError("Debe cumplirse: mínimo <= más probable <= máximo.")

    if minimo == maximo:
        return np.full(size, minimo)

    alpha = 1 + lamb * ((mas_probable - minimo) / (maximo - minimo))
    beta = 1 + lamb * ((maximo - mas_probable) / (maximo - minimo))

    valores_beta = np.random.beta(alpha, beta, size)
    valores_pert = minimo + valores_beta * (maximo - minimo)

    return valores_pert


def triangular_segura(minimo, mas_probable, maximo, size):
    """
    Genera valores aleatorios con distribución triangular.
    Si los tres valores son iguales, devuelve un vector constante.
    """

    if not (minimo <= mas_probable <= maximo):
        raise ValueError("Debe cumplirse: mínimo <= más probable <= máximo.")

    if minimo == mas_probable == maximo:
        return np.full(size, minimo)

    return np.random.triangular(
        left=minimo,
        mode=mas_probable,
        right=maximo,
        size=size
    )


def resumen_estadistico(serie):
    """
    Devuelve los estadísticos principales de una serie simulada.
    """

    return {
        "Mínimo": np.min(serie),
        "Media": np.mean(serie),
        "Mediana / P50": np.percentile(serie, 50),
        "P75": np.percentile(serie, 75),
        "P80": np.percentile(serie, 80),
        "P90": np.percentile(serie, 90),
        "Máximo": np.max(serie),
        "Desviación estándar": np.std(serie, ddof=1)
    }


def spearman_seguro(x, y):
    """
    Calcula Spearman rho evitando errores cuando una variable es constante.
    """

    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    rho, _ = spearmanr(x, y)

    if np.isnan(rho):
        return 0.0

    return rho


def formato_usd(valor):
    """
    Formatea valores monetarios en dólares.
    """

    return f"USD {valor:,.2f}"


def formato_dias(valor):
    """
    Formatea valores temporales en días.
    """

    return f"{valor:,.2f} días"


# ============================================================
# 3. PARÁMETROS INTERACTIVOS
# ============================================================

st.sidebar.header("Parámetros del modelo")

st.sidebar.subheader("Línea Base Cero")

capex_base = st.sidebar.number_input(
    "CAPEX base del proyecto (USD)",
    min_value=1_000_000.00,
    max_value=150_000_000.00,
    value=38_075_024.00,
    step=100_000.00
)

duracion_base_dias = st.sidebar.number_input(
    "Duración base del proyecto (días)",
    min_value=1,
    max_value=3000,
    value=720,
    step=10
)

n_iteraciones = st.sidebar.slider(
    "Número de iteraciones Monte Carlo",
    min_value=1000,
    max_value=50000,
    value=10000,
    step=1000
)

semilla = st.sidebar.number_input(
    "Semilla aleatoria",
    min_value=1,
    max_value=999999,
    value=42,
    step=1
)

st.sidebar.subheader("R-12: Volatilidad del CAPEX")

x1_min_pct = st.sidebar.number_input(
    "Escenario optimista R-12 (%)",
    min_value=0.00,
    max_value=30.00,
    value=0.00,
    step=0.10
)

x1_mas_probable_pct = st.sidebar.number_input(
    "Escenario más probable R-12 (%)",
    min_value=0.00,
    max_value=30.00,
    value=1.07,
    step=0.10
)

x1_max_pct = st.sidebar.number_input(
    "Escenario pesimista R-12 (%)",
    min_value=0.00,
    max_value=50.00,
    value=4.42,
    step=0.10
)

st.sidebar.subheader("R-13: Fricción sociocomunitaria laboral")

x2_prob_ocurrencia = st.sidebar.slider(
    "Probabilidad de ocurrencia R-13 (%)",
    min_value=0,
    max_value=100,
    value=35,
    step=5
) / 100

x2_dias_min = st.sidebar.number_input(
    "Días mínimos de paralización",
    min_value=0.0,
    max_value=60.0,
    value=0.0,
    step=1.0
)

x2_dias_mas_probable = st.sidebar.number_input(
    "Días más probables de paralización",
    min_value=0.0,
    max_value=60.0,
    value=2.0,
    step=1.0
)

x2_dias_max = st.sidebar.number_input(
    "Días máximos de paralización",
    min_value=0.0,
    max_value=120.0,
    value=6.0,
    step=1.0
)

costo_diario_paralizacion = st.sidebar.number_input(
    "Costo diario de paralización (USD/día)",
    min_value=0.00,
    max_value=1_000_000.00,
    value=22_000.00,
    step=1000.00
)


# ============================================================
# 4. VALIDACIÓN DE PARÁMETROS
# ============================================================

if not (x1_min_pct <= x1_mas_probable_pct <= x1_max_pct):
    st.error("En R-12 debe cumplirse: escenario optimista ≤ más probable ≤ pesimista.")
    st.stop()

if not (x2_dias_min <= x2_dias_mas_probable <= x2_dias_max):
    st.error("En R-13 debe cumplirse: días mínimos ≤ días más probables ≤ días máximos.")
    st.stop()


# Conversión de porcentajes a proporciones
x1_min = x1_min_pct / 100
x1_mas_probable = x1_mas_probable_pct / 100
x1_max = x1_max_pct / 100


# ============================================================
# 5. EJECUCIÓN DE LA SIMULACIÓN MONTE CARLO
# ============================================================

np.random.seed(semilla)

# X1: volatilidad porcentual del CAPEX
x1_volatilidad_capex = beta_pert(
    minimo=x1_min,
    mas_probable=x1_mas_probable,
    maximo=x1_max,
    lamb=4,
    size=n_iteraciones
)

# X2: ocurrencia del riesgo R-13 mediante Bernoulli
ocurre_r13 = np.random.binomial(
    n=1,
    p=x2_prob_ocurrencia,
    size=n_iteraciones
)

# X2: días de paralización condicionados a la ocurrencia del evento
dias_r13_si_ocurre = triangular_segura(
    minimo=x2_dias_min,
    mas_probable=x2_dias_mas_probable,
    maximo=x2_dias_max,
    size=n_iteraciones
)

x2_friccion_sociocomunitaria_laboral = ocurre_r13 * dias_r13_si_ocurre

# Impacto financiero R-12
impacto_r12_capex = capex_base * x1_volatilidad_capex

# Impacto financiero R-13
impacto_r13_friccion = (
    x2_friccion_sociocomunitaria_laboral * costo_diario_paralizacion
)

# Costo total estocástico
costo_total_simulado = (
    capex_base
    + impacto_r12_capex
    + impacto_r13_friccion
)

# Duración total simulada
duracion_total_simulada = (
    duracion_base_dias
    + x2_friccion_sociocomunitaria_laboral
)

# Desviaciones
desviacion_costo_usd = costo_total_simulado - capex_base
desviacion_costo_pct = desviacion_costo_usd / capex_base
desviacion_tiempo_dias = duracion_total_simulada - duracion_base_dias
desviacion_tiempo_pct = desviacion_tiempo_dias / duracion_base_dias


# ============================================================
# 6. CONSOLIDACIÓN DE RESULTADOS
# ============================================================

resultados = pd.DataFrame({
    "Iteracion": np.arange(1, n_iteraciones + 1),
    "X1_volatilidad_CAPEX_pct": x1_volatilidad_capex * 100,
    "Impacto_R12_CAPEX_USD": impacto_r12_capex,
    "Ocurre_R13": ocurre_r13,
    "X2_dias_paralizacion": x2_friccion_sociocomunitaria_laboral,
    "Impacto_R13_USD": impacto_r13_friccion,
    "Costo_total_simulado_USD": costo_total_simulado,
    "Desviacion_costo_USD": desviacion_costo_usd,
    "Desviacion_costo_pct": desviacion_costo_pct * 100,
    "Duracion_total_simulada_dias": duracion_total_simulada,
    "Desviacion_tiempo_dias": desviacion_tiempo_dias,
    "Desviacion_tiempo_pct": desviacion_tiempo_pct * 100
})


# ============================================================
# 7. RESÚMENES ESTADÍSTICOS
# ============================================================

resumen_costo_total = pd.DataFrame(
    resumen_estadistico(resultados["Costo_total_simulado_USD"]),
    index=["Costo total simulado USD"]
).T

resumen_desviacion_costo = pd.DataFrame(
    resumen_estadistico(resultados["Desviacion_costo_USD"]),
    index=["Desviación de costo USD"]
).T

resumen_duracion = pd.DataFrame(
    resumen_estadistico(resultados["Duracion_total_simulada_dias"]),
    index=["Duración total simulada días"]
).T

resumen_desviacion_tiempo = pd.DataFrame(
    resumen_estadistico(resultados["Desviacion_tiempo_dias"]),
    index=["Desviación temporal días"]
).T


# ============================================================
# 8. PERCENTILES, RESERVAS Y BUFFERS
# ============================================================

costo_p50 = np.percentile(costo_total_simulado, 50)
costo_p75 = np.percentile(costo_total_simulado, 75)
costo_p80 = np.percentile(costo_total_simulado, 80)
costo_p90 = np.percentile(costo_total_simulado, 90)

duracion_p50 = np.percentile(duracion_total_simulada, 50)
duracion_p75 = np.percentile(duracion_total_simulada, 75)
duracion_p80 = np.percentile(duracion_total_simulada, 80)
duracion_p90 = np.percentile(duracion_total_simulada, 90)

reserva_contingencia_p80 = costo_p80 - capex_base
reserva_gestion_p90_menos_p80 = costo_p90 - costo_p80
cobertura_estocastica_total_p90 = costo_p90 - capex_base

buffer_temporal_p80 = duracion_p80 - duracion_base_dias
buffer_temporal_p90 = duracion_p90 - duracion_base_dias


# ============================================================
# 9. MATRIZ DE ALERTA TEMPRANA
# ============================================================

matriz_alerta = pd.DataFrame({
    "Nivel de alerta": [
        "Alerta base",
        "Alerta técnica operativa",
        "Alerta de blindaje patrimonial crítico"
    ],
    "Umbral": [
        "P50 - P75",
        "P80",
        "P90"
    ],
    "Costo de referencia": [
        f"{formato_usd(costo_p50)} - {formato_usd(costo_p75)}",
        formato_usd(costo_p80),
        formato_usd(costo_p90)
    ],
    "Duración de referencia": [
        f"{formato_dias(duracion_p50)} - {formato_dias(duracion_p75)}",
        formato_dias(duracion_p80),
        formato_dias(duracion_p90)
    ],
    "Lectura gerencial": [
        "Fluctuación absorbible mediante gestión ordinaria.",
        "Activación de acciones preventivas y medidas de mitigación.",
        "Escalamiento gerencial y análisis de reservas adicionales."
    ]
})


reservas = pd.DataFrame({
    "Concepto": [
        "CAPEX base",
        "Costo P50",
        "Costo P75",
        "Costo P80",
        "Costo P90",
        "Reserva de contingencia operativa P80",
        "Reserva de gestión P90 - P80",
        "Cobertura estocástica total P90",
        "Duración base",
        "Duración P50",
        "Duración P75",
        "Duración P80",
        "Duración P90",
        "Buffer temporal operativo P80",
        "Buffer temporal crítico P90"
    ],
    "Valor": [
        capex_base,
        costo_p50,
        costo_p75,
        costo_p80,
        costo_p90,
        reserva_contingencia_p80,
        reserva_gestion_p90_menos_p80,
        cobertura_estocastica_total_p90,
        duracion_base_dias,
        duracion_p50,
        duracion_p75,
        duracion_p80,
        duracion_p90,
        buffer_temporal_p80,
        buffer_temporal_p90
    ]
})


# ============================================================
# 10. FASE CUALITATIVA DIDÁCTICA
# ============================================================

riesgos_cualitativos = pd.DataFrame({
    "Riesgo": ["R-01", "R-02", "R-12", "R-13"],
    "Proyecto": ["Unacota", "Unacota", "Isimanchi", "Isimanchi"],
    "Descripción": [
        "Demora regulatoria",
        "Fricción sociocomunitaria territorial",
        "Volatilidad del CAPEX",
        "Fricción sociocomunitaria laboral"
    ],
    "Probabilidad": [3, 3, 3, 3],
    "Impacto": [3, 3, 3, 3],
    "Criticidad": [9, 9, 9, 9],
    "Proximidad": [3, 3, 3, 2],
    "Detectabilidad": [1, 2, 3, 2],
    "Clasificación": [
        "Lista corta estratégica",
        "Lista corta estratégica",
        "Lista corta computacional",
        "Lista corta computacional"
    ],
    "Tratamiento": [
        "Vigilancia cualitativa",
        "Vigilancia cualitativa",
        "Simulación Monte Carlo",
        "Simulación Monte Carlo"
    ]
})


# ============================================================
# 11. ANÁLISIS DE SENSIBILIDAD
# ============================================================

sensibilidad_costo = pd.DataFrame({
    "Variable": [
        "X1 Volatilidad CAPEX",
        "X2 Fricción sociocomunitaria laboral"
    ],
    "Spearman_rho": [
        spearman_seguro(x1_volatilidad_capex, costo_total_simulado),
        spearman_seguro(x2_friccion_sociocomunitaria_laboral, costo_total_simulado)
    ]
})

sensibilidad_costo["Abs_rho"] = sensibilidad_costo["Spearman_rho"].abs()
sensibilidad_costo = sensibilidad_costo.sort_values("Abs_rho", ascending=False)

sensibilidad_tiempo = pd.DataFrame({
    "Variable": [
        "X1 Volatilidad CAPEX",
        "X2 Fricción sociocomunitaria laboral"
    ],
    "Spearman_rho": [
        spearman_seguro(x1_volatilidad_capex, duracion_total_simulada),
        spearman_seguro(x2_friccion_sociocomunitaria_laboral, duracion_total_simulada)
    ]
})

sensibilidad_tiempo["Abs_rho"] = sensibilidad_tiempo["Spearman_rho"].abs()
sensibilidad_tiempo = sensibilidad_tiempo.sort_values("Abs_rho", ascending=False)


# ============================================================
# 12. PANEL EJECUTIVO
# ============================================================

st.subheader("1. Lectura ejecutiva del modelo")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Costo P80",
    formato_usd(costo_p80),
    f"Reserva P80: {formato_usd(reserva_contingencia_p80)}"
)

col2.metric(
    "Costo P90",
    formato_usd(costo_p90),
    f"Cobertura P90: {formato_usd(cobertura_estocastica_total_p90)}"
)

col3.metric(
    "Duración P80",
    formato_dias(duracion_p80),
    f"Buffer P80: {formato_dias(buffer_temporal_p80)}"
)

col4.metric(
    "Duración P90",
    formato_dias(duracion_p90),
    f"Buffer P90: {formato_dias(buffer_temporal_p90)}"
)


# ============================================================
# 13. MATRIZ DE ALERTA TEMPRANA
# ============================================================

st.subheader("2. Matriz de alerta temprana")

st.dataframe(
    matriz_alerta,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 14. VISUALIZACIÓN DE LA FASE CUALITATIVA
# ============================================================

st.subheader("3. Fase cualitativa: lista corta estratégica y computacional")

st.dataframe(
    riesgos_cualitativos,
    use_container_width=True,
    hide_index=True
)

fig_burbujas = px.scatter(
    riesgos_cualitativos,
    x="Detectabilidad",
    y="Proximidad",
    size="Criticidad",
    color="Clasificación",
    hover_name="Riesgo",
    hover_data=["Proyecto", "Descripción", "Tratamiento"],
    text="Riesgo",
    title="Mapa didáctico Proximidad - Detectabilidad - Impacto"
)

fig_burbujas.update_traces(textposition="top center")

fig_burbujas.update_layout(
    xaxis=dict(
        title="Detectabilidad: 1 baja, 2 media, 3 alta",
        range=[0.5, 3.5],
        dtick=1
    ),
    yaxis=dict(
        title="Proximidad: 1 baja, 2 media, 3 alta",
        range=[0.5, 3.5],
        dtick=1
    ),
    legend_title="Clasificación"
)

st.plotly_chart(fig_burbujas, use_container_width=True)

st.info(
    """
    Lectura metodológica: R-01 y R-02 pertenecen a la lista corta estratégica del portafolio,
    pero permanecen bajo vigilancia cualitativa. R-12 y R-13 pertenecen a la lista corta computacional
    del proyecto Isimanchi y alimentan el módulo Monte Carlo.
    """
)


# ============================================================
# 15. HISTOGRAMA DEL COSTO TOTAL
# ============================================================

st.subheader("4. Histograma del costo total simulado")

fig_hist = px.histogram(
    resultados,
    x="Costo_total_simulado_USD",
    nbins=50,
    title="Distribución del costo total simulado"
)

fig_hist.add_vline(
    x=costo_p50,
    line_dash="dash",
    annotation_text="P50",
    annotation_position="top left"
)

fig_hist.add_vline(
    x=costo_p80,
    line_dash="dash",
    annotation_text="P80",
    annotation_position="top left"
)

fig_hist.add_vline(
    x=costo_p90,
    line_dash="dash",
    annotation_text="P90",
    annotation_position="top left"
)

fig_hist.update_layout(
    xaxis_title="Costo total simulado (USD)",
    yaxis_title="Frecuencia"
)

st.plotly_chart(fig_hist, use_container_width=True)


# ============================================================
# 16. CURVA S DEL COSTO TOTAL
# ============================================================

st.subheader("5. Curva S del costo total simulado")

costos_ordenados = np.sort(costo_total_simulado)
prob_acumulada_costo = np.arange(1, n_iteraciones + 1) / n_iteraciones

curva_s_costo = pd.DataFrame({
    "Costo total simulado USD": costos_ordenados,
    "Probabilidad acumulada": prob_acumulada_costo
})

fig_curva_costo = px.line(
    curva_s_costo,
    x="Costo total simulado USD",
    y="Probabilidad acumulada",
    title="Curva S del costo total simulado"
)

fig_curva_costo.add_vline(
    x=costo_p80,
    line_dash="dash",
    annotation_text="P80",
    annotation_position="top left"
)

fig_curva_costo.add_vline(
    x=costo_p90,
    line_dash="dash",
    annotation_text="P90",
    annotation_position="top left"
)

fig_curva_costo.update_layout(
    xaxis_title="Costo total simulado (USD)",
    yaxis_title="Probabilidad acumulada de no excedencia"
)

st.plotly_chart(fig_curva_costo, use_container_width=True)


# ============================================================
# 17. CURVA S DE DURACIÓN TOTAL
# ============================================================

st.subheader("6. Curva S de duración total simulada")

duraciones_ordenadas = np.sort(duracion_total_simulada)
prob_acumulada_tiempo = np.arange(1, n_iteraciones + 1) / n_iteraciones

curva_s_tiempo = pd.DataFrame({
    "Duración total simulada días": duraciones_ordenadas,
    "Probabilidad acumulada": prob_acumulada_tiempo
})

fig_curva_tiempo = px.line(
    curva_s_tiempo,
    x="Duración total simulada días",
    y="Probabilidad acumulada",
    title="Curva S de duración total simulada"
)

fig_curva_tiempo.add_vline(
    x=duracion_p80,
    line_dash="dash",
    annotation_text="P80",
    annotation_position="top left"
)

fig_curva_tiempo.add_vline(
    x=duracion_p90,
    line_dash="dash",
    annotation_text="P90",
    annotation_position="top left"
)

fig_curva_tiempo.update_layout(
    xaxis_title="Duración total simulada (días)",
    yaxis_title="Probabilidad acumulada de no excedencia"
)

st.plotly_chart(fig_curva_tiempo, use_container_width=True)


# ============================================================
# 18. ANÁLISIS DE SENSIBILIDAD
# ============================================================

st.subheader("7. Análisis de sensibilidad")

col_sens_1, col_sens_2 = st.columns(2)

with col_sens_1:
    fig_tornado_costo = px.bar(
        sensibilidad_costo,
        x="Spearman_rho",
        y="Variable",
        orientation="h",
        title="Sensibilidad sobre el costo total"
    )

    fig_tornado_costo.update_layout(
        xaxis_title="Coeficiente rho de Spearman",
        yaxis_title="Variable"
    )

    st.plotly_chart(fig_tornado_costo, use_container_width=True)

with col_sens_2:
    fig_tornado_tiempo = px.bar(
        sensibilidad_tiempo,
        x="Spearman_rho",
        y="Variable",
        orientation="h",
        title="Sensibilidad sobre la duración total"
    )

    fig_tornado_tiempo.update_layout(
        xaxis_title="Coeficiente rho de Spearman",
        yaxis_title="Variable"
    )

    st.plotly_chart(fig_tornado_tiempo, use_container_width=True)


# ============================================================
# 19. RESERVAS Y BUFFERS
# ============================================================

st.subheader("8. Reservas de contingencia y buffers temporales")

reservas_formateadas = reservas.copy()

reservas_formateadas["Valor"] = reservas_formateadas.apply(
    lambda fila: formato_usd(fila["Valor"])
    if "Costo" in fila["Concepto"]
    or "CAPEX" in fila["Concepto"]
    or "Reserva" in fila["Concepto"]
    or "Cobertura" in fila["Concepto"]
    else formato_dias(fila["Valor"]),
    axis=1
)

st.dataframe(
    reservas_formateadas,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 20. INTERPRETACIÓN GERENCIAL AUTOMÁTICA
# ============================================================

st.subheader("9. Interpretación gerencial automática")

variable_dominante_costo = sensibilidad_costo.iloc[0]["Variable"]
variable_dominante_tiempo = sensibilidad_tiempo.iloc[0]["Variable"]

st.markdown(
    f"""
    Con los parámetros seleccionados, el modelo estima que el costo total del proyecto Isimanchi
    alcanza **{formato_usd(costo_p80)} en P80** y **{formato_usd(costo_p90)} en P90**.

    Esto implica una **reserva de contingencia operativa P80 de {formato_usd(reserva_contingencia_p80)}**
    y una **cobertura estocástica total P90 de {formato_usd(cobertura_estocastica_total_p90)}**
    sobre el CAPEX base.

    En términos temporales, el modelo estima un **buffer operativo P80 de {formato_dias(buffer_temporal_p80)}**
    y un **buffer crítico P90 de {formato_dias(buffer_temporal_p90)}**.

    El análisis de sensibilidad identifica como variable dominante sobre el costo a **{variable_dominante_costo}**,
    mientras que la variable dominante sobre la duración es **{variable_dominante_tiempo}**.

    Esta lectura permite convertir la incertidumbre en criterios de decisión para la Empresa Minera Estatal,
    diferenciando entre gestión ordinaria, alerta técnica operativa y blindaje patrimonial crítico.
    """
)


# ============================================================
# 21. EXPORTACIÓN DE RESULTADOS
# ============================================================

st.subheader("10. Descarga de resultados")

buffer_excel = io.BytesIO()

with pd.ExcelWriter(buffer_excel, engine="openpyxl") as writer:
    resultados.to_excel(writer, sheet_name="Iteraciones", index=False)
    resumen_costo_total.to_excel(writer, sheet_name="Resumen costo total")
    resumen_desviacion_costo.to_excel(writer, sheet_name="Desviacion costo")
    resumen_duracion.to_excel(writer, sheet_name="Resumen duracion")
    resumen_desviacion_tiempo.to_excel(writer, sheet_name="Desviacion tiempo")
    reservas.to_excel(writer, sheet_name="Reservas", index=False)
    matriz_alerta.to_excel(writer, sheet_name="Matriz alerta", index=False)
    sensibilidad_costo.to_excel(writer, sheet_name="Sensibilidad costo", index=False)
    sensibilidad_tiempo.to_excel(writer, sheet_name="Sensibilidad tiempo", index=False)
    riesgos_cualitativos.to_excel(writer, sheet_name="Lista corta", index=False)

buffer_excel.seek(0)

st.download_button(
    label="Descargar resultados en Excel",
    data=buffer_excel,
    file_name="resultados_modelo_alerta_temprana_isimanchi.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

csv_resultados = resultados.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Descargar iteraciones en CSV",
    data=csv_resultados,
    file_name="iteraciones_montecarlo_isimanchi.csv",
    mime="text/csv"
)


# ============================================================
# 22. CIERRE
# ============================================================

st.success("Modelo ejecutado correctamente.")