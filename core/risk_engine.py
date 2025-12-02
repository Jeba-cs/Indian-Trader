import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import List, Dict, Optional
import google.generativeai as genai
import os

class RiskEngine:
    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate
        # Configure Gemini
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash"))
        else:
            self.model = None

    def calculate_var(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR) using the parametric method (Variance-Covariance).
        """
        if returns.empty:
            return 0.0
        mu = np.mean(returns)
        sigma = np.std(returns)
        var = norm.ppf(1 - confidence_level, mu, sigma)
        return var

    def calculate_historical_var(self, returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate VaR using historical simulation.
        """
        if returns.empty:
            return 0.0
        return returns.quantile(1 - confidence_level)

    def calculate_sharpe_ratio(self, returns: pd.Series, periods_per_year: int = 252) -> float:
        """
        Calculate annualized Sharpe Ratio.
        """
        if returns.empty or returns.std() == 0:
            return 0.0
        excess_returns = returns - (self.risk_free_rate / periods_per_year)
        return np.sqrt(periods_per_year) * excess_returns.mean() / excess_returns.std()

    def calculate_max_drawdown(self, equity_curve: pd.Series) -> float:
        """
        Calculate Maximum Drawdown from equity curve.
        """
        if equity_curve.empty:
            return 0.0
        peak = equity_curve.cummax()
        drawdown = (equity_curve - peak) / peak
        return drawdown.min()

    def calculate_greeks(self, S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> Dict[str, float]:
        """
        Calculate Option Greeks using Black-Scholes model.
        S: Spot Price
        K: Strike Price
        T: Time to maturity (in years)
        r: Risk-free rate
        sigma: Volatility (IV)
        """
        if T <= 0 or sigma <= 0:
             return {"delta": 0, "gamma": 0, "theta": 0, "vega": 0, "rho": 0}

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type == 'call':
            delta = norm.cdf(d1)
            rho = K * T * np.exp(-r * T) * norm.cdf(d2)
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2))
        else:
            delta = -norm.cdf(-d1)
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2))

        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * np.sqrt(T) * norm.pdf(d1)

        return {
            "delta": delta,
            "gamma": gamma,
            "theta": theta / 365, # Daily theta
            "vega": vega / 100,   # Vega per 1% change in vol
            "rho": rho
        }

    def stress_test_portfolio(self, positions: List[Dict], market_shock: float) -> float:
        """
        Simulate portfolio P&L under a specific market shock (e.g., -0.10 for -10%).
        Assumes beta=1 for simplicity if beta not provided.
        """
        projected_loss = 0.0
        for pos in positions:
            value = pos.get('market_value', 0.0)
            beta = pos.get('beta', 1.0)
            projected_loss += value * (market_shock * beta)
        return projected_loss

    def calculate_correlation_matrix(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate correlation matrix for a DataFrame of asset returns.
        """
        if returns_df.empty:
            return pd.DataFrame()
        return returns_df.corr()

    def analyze_risk_with_ai(self, portfolio_summary: Dict) -> str:
        """
        Send portfolio summary to Gemini for a risk assessment.
        """
        if not self.model:
            return "AI Risk Analysis Unavailable: API Key missing."
        
        prompt = f"""
        Analyze the risk of the following trading portfolio:
        {portfolio_summary}
        
        Provide a concise risk assessment (High/Medium/Low), identify potential concentration risks, 
        and suggest 1-2 hedging strategies. Keep it under 100 words.
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"AI Analysis Failed: {e}"
