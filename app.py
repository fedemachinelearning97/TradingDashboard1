import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta

# Configuración de la página
st.set_page_config(
    page_title="Trading Dashboard",
    page_icon="📈",
    layout="wide"
)

# Título principal
st.title("📊 Tablero de Control de Trading")
st.markdown("---")

# Funciones para calcular indicadores técnicos
def calcular_sma(data, periodo=20):
    """Calcula la Media Móvil Simple (SMA)"""
    return data['Close'].rolling(window=periodo).mean()

def calcular_ema(data, periodo=9):
    """Calcula la Media Móvil Exponencial (EMA)"""
    return data['Close'].ewm(span=periodo, adjust=False).mean()

def calcular_rsi(data, periodo=14):
    """Calcula el Índice de Fuerza Relativa (RSI)"""
    delta = data['Close'].diff()
    ganancia = (delta.where(delta > 0, 0)).rolling(window=periodo).mean()
    perdida = (-delta.where(delta < 0, 0)).rolling(window=periodo).mean()
    rs = ganancia / perdida
    rsi = 100 - (100 / (1 + rs))
    return rsi

def crear_features(data):
    """Crea features para el modelo de ML"""
    df = data.copy()
    
    # Indicadores técnicos
    df['SMA_20'] = calcular_sma(df, 20)
    df['EMA_9'] = calcular_ema(df, 9)
    df['RSI'] = calcular_rsi(df)
    
    # Features adicionales
    df['Precio_Change'] = df['Close'].pct_change()
    df['Volumen_Change'] = df['Volume'].pct_change()
    df['High_Low_Diff'] = (df['High'] - df['Low']) / df['Close']
    df['Close_Open_Diff'] = (df['Close'] - df['Open']) / df['Open']
    
    # Variable objetivo: 1 si el precio sube mañana, 0 si baja
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    return df

def entrenar_modelo(data):
    """Entrena el modelo RandomForestClassifier"""
    df = crear_features(data)
    
    # Eliminar filas con NaN
    df = df.dropna()
    
    # Seleccionar features
    features = ['SMA_20', 'EMA_9', 'RSI', 'Precio_Change', 'Volumen_Change', 
                'High_Low_Diff', 'Close_Open_Diff']
    
    X = df[features]
    y = df['Target']
    
    # Dividir datos (usamos los últimos datos para test)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Entrenar modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    modelo.fit(X_train, y_train)
    
    return modelo, df, features

def generar_senales(df, modelo, features):
    """Genera señales de compra/no compra"""
    df_signals = df.dropna().copy()
    
    # Predecir probabilidades
    X = df_signals[features]
    probabilidades = modelo.predict_proba(X)[:, 1]  # Probabilidad de subida
    predicciones = modelo.predict(X)
    
    df_signals['Probabilidad_Subida'] = probabilidades
    df_signals['Prediccion'] = predicciones
    df_signals['Señal'] = df_signals['Prediccion'].map({1: '✅ COMPRA', 0: '❌ NO COMPRAR'})
    
    return df_signals

# Sidebar: Selector de activo
st.sidebar.header("⚙️ Configuración")
ticker = st.sidebar.text_input("Símbolo del Activo", value="AAPL", help="Ej: AAPL, MSFT, GOOGL, TSLA")
periodo = st.sidebar.selectbox("Período de Datos", ["6mo", "1y", "2y", "5y"], index=1)

# Botón para actualizar datos
if st.sidebar.button("🔄 Actualizar Datos", type="primary"):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Información")
st.sidebar.info("""
**Indicadores:**
- **SMA 20**: Media móvil simple de 20 días
- **EMA 9**: Media móvil exponencial de 9 días
- **RSI**: Índice de fuerza relativa (14 días)

**Modelo IA:**
Random Forest entrenado con datos históricos para predecir movimientos de precio.
""")

# Descargar datos
try:
    with st.spinner(f"Descargando datos de {ticker}..."):
        data = yf.download(ticker, period=periodo, progress=False)
        
    if data.empty:
        st.error(f"❌ No se pudieron descargar datos para {ticker}. Verifica el símbolo.")
        st.stop()
    
    # Calcular indicadores
    data['SMA_20'] = calcular_sma(data, 20)
    data['EMA_9'] = calcular_ema(data, 9)
    data['RSI'] = calcular_rsi(data)
    
    # Entrenar modelo
    with st.spinner("Entrenando modelo de IA..."):
        modelo, df_features, features = entrenar_modelo(data)
        df_signals = generar_senales(df_features, modelo, features)
    
    # Métricas principales
    ultimo_precio = data['Close'].iloc[-1]
    precio_anterior = data['Close'].iloc[-2]
    variacion = ((ultimo_precio - precio_anterior) / precio_anterior) * 100
    
    # Obtener última predicción
    ultima_probabilidad = df_signals['Probabilidad_Subida'].iloc[-1] * 100
    ultima_senal = df_signals['Señal'].iloc[-1]
    
    # Mostrar métricas en columnas
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="💰 Último Precio",
            value=f"${ultimo_precio:.2f}",
            delta=f"{variacion:.2f}%"
        )
    
    with col2:
        st.metric(
            label="📊 SMA 20",
            value=f"${data['SMA_20'].iloc[-1]:.2f}"
        )
    
    with col3:
        st.metric(
            label="📈 RSI",
            value=f"{data['RSI'].iloc[-1]:.1f}"
        )
    
    with col4:
        delta_color = "normal" if ultima_probabilidad >= 50 else "inverse"
        st.metric(
            label="🤖 Probabilidad IA (Subida)",
            value=f"{ultima_probabilidad:.1f}%",
            delta=ultima_senal
        )
    
    st.markdown("---")
    
    # Gráfico de precios con medias móviles
    st.subheader("📈 Gráfico de Precios con Medias Móviles")
    
    fig_precio = go.Figure()
    
    # Precio de cierre
    fig_precio.add_trace(go.Scatter(
        x=data.index,
        y=data['Close'],
        name='Precio',
        line=dict(color='#2962FF', width=2)
    ))
    
    # SMA 20
    fig_precio.add_trace(go.Scatter(
        x=data.index,
        y=data['SMA_20'],
        name='SMA 20',
        line=dict(color='#FF6D00', width=1.5, dash='dash')
    ))
    
    # EMA 9
    fig_precio.add_trace(go.Scatter(
        x=data.index,
        y=data['EMA_9'],
        name='EMA 9',
        line=dict(color='#00C853', width=1.5, dash='dot')
    ))
    
    fig_precio.update_layout(
        title=f"{ticker} - Precio y Medias Móviles",
        xaxis_title="Fecha",
        yaxis_title="Precio (USD)",
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    st.plotly_chart(fig_precio, use_container_width=True)
    
    # Gráfico de RSI
    st.subheader("📊 Indicador RSI (Relative Strength Index)")
    
    fig_rsi = go.Figure()
    
    # RSI
    fig_rsi.add_trace(go.Scatter(
        x=data.index,
        y=data['RSI'],
        name='RSI',
        line=dict(color='#9C27B0', width=2),
        fill='tozeroy',
        fillcolor='rgba(156, 39, 176, 0.1)'
    ))
    
    # Líneas de referencia
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", 
                      annotation_text="Sobrecompra (70)", annotation_position="right")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", 
                      annotation_text="Sobreventa (30)", annotation_position="right")
    fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5)
    
    fig_rsi.update_layout(
        title="RSI - Índice de Fuerza Relativa (14 días)",
        xaxis_title="Fecha",
        yaxis_title="RSI",
        hovermode='x unified',
        height=350,
        template='plotly_white',
        yaxis=dict(range=[0, 100])
    )
    
    st.plotly_chart(fig_rsi, use_container_width=True)
    
    # Tabla de señales
    st.markdown("---")
    st.subheader("🎯 Últimas 10 Señales de Trading")
    
    # Seleccionar últimas 10 señales
    ultimas_senales = df_signals[['Señal', 'Probabilidad_Subida']].tail(10).copy()
    ultimas_senales.index = ultimas_senales.index.strftime('%Y-%m-%d')
    ultimas_senales['Probabilidad_Subida'] = ultimas_senales['Probabilidad_Subida'].apply(lambda x: f"{x*100:.1f}%")
    ultimas_senales = ultimas_senales.rename(columns={
        'Señal': 'Señal de Trading',
        'Probabilidad_Subida': 'Probabilidad de Subida'
    })
    
    # Invertir orden para mostrar más reciente primero
    ultimas_senales = ultimas_senales.iloc[::-1]
    
    st.dataframe(
        ultimas_senales,
        use_container_width=True,
        height=400
    )
    
    # Información adicional
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        ### 📊 Estadísticas del Modelo
        - **Precisión del modelo**: Basado en {len(df_features)} días de datos históricos
        - **Features utilizadas**: {len(features)} indicadores técnicos
        - **Algoritmo**: Random Forest Classifier
        """)
    
    with col2:
        st.warning(f"""
        ### ⚠️ Disclaimer
        Esta aplicación es solo con fines educativos y de demostración.
        
        **No constituye asesoramiento financiero.**
        
        Las predicciones del modelo pueden no ser precisas. Siempre consulta con un asesor financiero antes de tomar decisiones de inversión.
        """)

except Exception as e:
    st.error(f"❌ Error al procesar los datos: {str(e)}")
    st.stop()
