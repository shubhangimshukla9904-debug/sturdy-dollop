
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

st.set_page_config(layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("XAU_30m_data.csv")
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            df[col] = pd.to_datetime(df[col])
            df.set_index(col, inplace=True)
            break
    df = df.sort_index()
    return df

def ATR(df, period=2):
    high_low = df['High'] - df['Low']
    high_close = abs(df['High'] - df['Close'].shift())
    low_close = abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def Supertrend(df, period=2, multiplier=1.3):
    atr = ATR(df, period)
    hl2 = (df['High'] + df['Low']) / 2
    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr

    direction = []
    st_line = []

    for i in range(len(df)):
        if i == 0:
            direction.append(True)
            st_line.append(upperband.iloc[i])
        else:
            if df['Close'].iloc[i] > st_line[i-1]:
                direction.append(True)
                st_line.append(lowerband.iloc[i])
            else:
                direction.append(False)
                st_line.append(upperband.iloc[i])

    df['Supertrend'] = st_line
    df['ST_Direction'] = direction
    return df

def RSI(df, period=9):
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    return df

# Sidebar Settings
st.sidebar.title("Indicator Settings")
atr_period = st.sidebar.number_input("ATR Period", value=2)
atr_multiplier = st.sidebar.number_input("ATR Multiplier", value=1.3)
rsi_period = st.sidebar.number_input("RSI Period", value=9)
rsi_ma_fast = st.sidebar.number_input("RSI MA Fast", value=5)
rsi_ma_slow = st.sidebar.number_input("RSI MA Slow", value=13)

df = load_data()
df = Supertrend(df, atr_period, atr_multiplier)
df = RSI(df)

df['RSI_MA_Fast'] = df['RSI'].rolling(rsi_ma_fast).mean()
df['RSI_MA_Slow'] = df['RSI'].rolling(rsi_ma_slow).mean()

df['Buy'] = (df['ST_Direction']) & (df['RSI_MA_Fast'] > df['RSI_MA_Slow'])
df['Sell'] = (~df['ST_Direction']) & (df['RSI_MA_Fast'] < df['RSI_MA_Slow'])

tab1, tab2, tab3 = st.tabs(["Strategy", "VIX Regime", "Correlation"])

with tab1:
    st.subheader("Candlestick Chart")

    fig_candle = go.Figure(data=[go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close']
    )])
    st.plotly_chart(fig_candle, use_container_width=True)

    st.subheader("Supertrend Overlay")
    fig = plt.figure()
    plt.plot(df['Close'])
    plt.plot(df['Supertrend'])
    plt.scatter(df.index[df['Buy']], df['Close'][df['Buy']], marker="^")
    plt.scatter(df.index[df['Sell']], df['Close'][df['Sell']], marker="v")
    st.pyplot(fig)

with tab2:
    df['VIX'] = np.random.normal(20, 3, len(df))
    df['VIX_Regime'] = np.where(df['VIX'] > df['VIX'].rolling(20).mean(), 1, 0)
    fig = plt.figure()
    plt.plot(df['VIX'])
    plt.plot(df['VIX'].rolling(20).mean())
    st.pyplot(fig)

with tab3:
    df['DXY'] = np.random.normal(100, 2, len(df))
    df['Silver'] = np.random.normal(25, 1, len(df))
    df['Copper'] = np.random.normal(4, 0.2, len(df))
    window = 30
    fig = plt.figure()
    plt.plot(df['Close'].rolling(window).corr(df['DXY']))
    plt.plot(df['Close'].rolling(window).corr(df['Silver']))
    plt.plot(df['Close'].rolling(window).corr(df['Copper']))
    st.pyplot(fig)

st.success("Institutional Model with Candlestick Running 🚀")
