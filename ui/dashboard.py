import streamlit as st
import pandas as pd
import numpy as np
from core.risk_engine import RiskEngine
from brokers import get_broker

def render_dashboard():
    st.title("🚀 Smart Trader - Advanced Dashboard")
    
    # Initialize components
    broker = get_broker()
    risk_engine = RiskEngine()
    
    # 1. Top Metrics Row
    try:
        acct = broker.account_balances()
        equity = acct.get('equity', 0.0)
        cash = acct.get('cash', 0.0)
        
        # Mock daily returns for demo (replace with real historical data fetch)
        mock_returns = pd.Series(np.random.normal(0.001, 0.02, 100)) 
        
        var_95 = risk_engine.calculate_var(mock_returns)
        sharpe = risk_engine.calculate_sharpe_ratio(mock_returns)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Equity", f"₹{equity:,.2f}", delta=None)
        c2.metric("Available Cash", f"₹{cash:,.2f}")
        c3.metric("VaR (95%)", f"{var_95:.2%}", delta_color="inverse")
        c4.metric("Sharpe Ratio", f"{sharpe:.2f}")
        
    except Exception as e:
        st.error(f"Failed to load account data: {e}")

    # 2. Portfolio & Risk Analysis
    st.divider()
    c_left, c_right = st.columns([2, 1])
    
    with c_left:
        st.subheader("Portfolio Holdings")
        try:
            positions = broker.list_positions()
            if positions:
                df_pos = pd.DataFrame(positions)
                st.dataframe(df_pos, use_container_width=True)
            else:
                st.info("No open positions.")
        except Exception as e:
            st.warning(f"Could not fetch positions: {e}")

    with c_right:
        st.subheader("Risk Stress Test & AI")
        shock = st.slider("Market Shock Scenario", -20, 20, -10, 5)
        if positions:
            projected_loss = risk_engine.stress_test_portfolio(positions, shock/100.0)
            st.metric(f"Projected P&L at {shock}%", f"₹{projected_loss:,.2f}", delta=projected_loss)
            
            st.divider()
            if st.button("🤖 AI Risk Assessment"):
                with st.spinner("Gemini is analyzing your portfolio..."):
                    # Mock summary for AI
                    summary = {p['symbol']: p['market_value'] for p in positions}
                    analysis = risk_engine.analyze_risk_with_ai(summary)
                    st.info(analysis)
        else:
            st.write("No positions to stress test.")

    # 3. Correlation Matrix (Mock for Demo)
    st.divider()
    st.subheader("Asset Correlation Matrix")
    # In real app, fetch historical data for held assets
    mock_assets = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK']
    mock_corr = pd.DataFrame(np.random.uniform(0.5, 1.0, size=(4,4)), columns=mock_assets, index=mock_assets)
    np.fill_diagonal(mock_corr.values, 1.0)
    st.dataframe(mock_corr.style.background_gradient(cmap='coolwarm'), use_container_width=True)

    # 4. Option Chain (Mock Visual)
    st.divider()
    st.subheader("Option Chain Analysis (NIFTY)")
    # In a real app, fetch this from Kite.quote or option chain API
    # Mock data for visualization
    strikes = range(24000, 24500, 50)
    data = []
    for k in strikes:
        # Calculate mock Greeks
        greeks = risk_engine.calculate_greeks(24200, k, 0.05, 0.06, 0.15, 'call')
        data.append({
            "Strike": k,
            "CE LTP": np.random.randint(50, 200),
            "PE LTP": np.random.randint(50, 200),
            "Delta": f"{greeks['delta']:.2f}",
            "Gamma": f"{greeks['gamma']:.4f}",
            "Vega": f"{greeks['vega']:.2f}"
        })
    st.dataframe(pd.DataFrame(data), use_container_width=True)

    # 4. Market Movers
    st.divider()
    st.subheader("Market Movers")
    mm1, mm2 = st.columns(2)
    with mm1:
        st.write("**Top Gainers**")
        st.dataframe(pd.DataFrame({"Symbol": ["TCS", "INFY", "RELIANCE"], "Change": ["+2.5%", "+1.8%", "+1.2%"]}), use_container_width=True)
    with mm2:
        st.write("**Top Losers**")
        st.dataframe(pd.DataFrame({"Symbol": ["ADANIENT", "SUNPHARMA"], "Change": ["-3.1%", "-1.5%"]}), use_container_width=True)
