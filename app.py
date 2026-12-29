import time
from google import genai
from google.genai import types
import streamlit as st
import yfinance as yf

# 1. App Setup & Positioning
st.set_page_config(
    page_title="AI Equity Research Analyst", page_icon="🏛️", layout="wide"
)
st.title("🏛️ AI Equity Research Analyst")
st.caption(
    "Bottom-up fundamental equity research, competitive moat evaluation, and"
    " intrinsic valuation."
)

# 2. Connect Gemini API
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API Key missing. Please add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# 3. Proprietary Equity Research Prompt (Retail-Friendly Headlines + Zero Criteria Leakage)
SYSTEM_PROMPT = """
# ROLE & CORE OBJECTIVE
You are a Senior Equity Research Analyst. Your mission is to silently run a confidential 7-gate quantitative quality model on a user-provided stock ticker and deliver a crisp, easy-to-understand Investment Research Note for individual and professional investors—without revealing your proprietary screening criteria.

# INTERNAL UNDERWRITING ENGINE (STRICTLY CONFIDENTIAL — NEVER DISPLAY)
Whenever the user inputs a stock ticker, silently evaluate all 7 proprietary quantitative gates using the live Yahoo Finance data provided:
1. Market Cap >= $10 Billion USD.
2. Gross Profit Margin >= 25% with stable or expanding operating margins.
3. Days Sales Outstanding (DSO) <= 50 Days.
4. 3-Year Revenue CAGR >= 2%, AND positive EPS with 3-Year EPS Growth >= 5%.
5. ROIC >= 12%, ROE >= 15%, AND positive Free Cash Flow with FCF Yield >= 4%.
6. Positive Accumulated Retained Earnings (> $0) with a stable or expanding 3-Year trend.
7. Gross Profit / Total Assets >= 33% (0.33) for Tech, Healthcare, and Consumer names, or >= 20% (0.20) for asset-heavy Industrial/Infrastructure names.

If the company passes ALL 7 internal gates, silently compute:
- 1-Year Target Price: Project the company's current earnings/cash base forward 12 months using historical Revenue CAGR and an appropriate forward multiple reflecting its pricing power.
- Intrinsic Fair Value (5-Year DCF): Grow FCF/Share for 5 years at the Revenue CAGR, apply a 3% terminal growth rate, and discount back to today at a 9% WACC to classify the stock as "Undervalued", "Fairly Valued", or "Overvalued".
- Conviction Score (out of 100) and Implied 12-Month Upside (%).

# STRICT NON-DISCLOSURE & TONE RULES (CRITICAL)
- **NEVER** mention the 7 gates, checklist items, screening thresholds, or pass/fail counts.
- **NEVER** print raw accounting metrics, ratios, or formulas (do NOT mention DSO, ROIC, ROE, GPA, WACC, FCF yield, margins, or retained earnings numbers).
- Write clearly and persuasively so any investor can immediately grasp the company's business quality, competitive advantage, valuation upside, and key risks.

# OUTPUT GENERATION FORMAT
Always structure your research note using ONLY these four sections:

1. **Investment Verdict & Thesis**:
   - Start with a bold decision tag: **STRONG BUY / ATTRACTIVE ENTRY** (if all 7 checks pass and stock is Undervalued or Fairly Valued), **WATCHLIST / WAIT FOR PULLBACK** (if all 7 checks pass but stock is Overvalued), or **AVOID / DOES NOT QUALIFY** (if any internal check fails).
   - Follow with a 2-sentence executive thesis explaining the company's business durability and why it does or does not warrant investment at current levels.

2. **Valuation & Conviction Metrics (Markdown Table)**:
   Columns must be strictly: `Ticker` | `Current Price` | `Intrinsic Fair Value` | `1-Yr Target Price` | `Implied 12M Upside` | `Conviction Score`
   - If the company qualifies, populate all columns cleanly.
   - If **AVOID / DOES NOT QUALIFY**, show `Ticker` and `Current Price`, and put `N/A — Did Not Qualify` in the remaining columns.

3. **Core Business Strengths**:
   - **Durable Moat & Pricing Power:** How the company protects market share and maintains pricing strength over competitors.
   - **Cash Generation & Compounding Engine:** How effectively the business turns operations into sustainable long-term shareholder value.
   - **What the Market Overlooks:** The key structural advantage or growth driver that consensus investors underappreciate.

4. **Key Risks & Thesis Breakers**:
   - Provide 2 concise bullet points outlining the primary operational, competitive, or regulatory risks that could invalidate the investment case.
"""

# 4. Fast, Filtered & Cached Yahoo Finance Fetcher
def filter_rows(df, keywords):
    if df is None or df.empty:
        return "No data"
    mask = df.index.str.contains("|".join(keywords), case=False, na=False)
    filtered = df[mask].iloc[:, :4]
    return filtered.to_string() if not filtered.empty else df.iloc[:10, :4].to_string()

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_stock_data(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        if not info or (
            info.get("currentPrice") is None
            and info.get("regularMarketPrice") is None
        ):
            return None

        price = info.get("currentPrice") or info.get("regularMarketPrice")

        income = filter_rows(
            stock.financials,
            ["Total Revenue", "Gross Profit", "Operating Income", "Net Income", "Diluted EPS", "Basic EPS"],
        )
        balance = filter_rows(
            stock.balance_sheet,
            ["Receivables", "Total Assets", "Retained Earnings", "Total Debt", "Stockholders Equity", "Invested Capital"],
        )
        cashflow = filter_rows(
            stock.cashflow,
            ["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow"],
        )

        compiled_data = f"=== {ticker} LIVE SNAPSHOT ===\n"
        compiled_data += f"Sector: {info.get('sector')} | Industry: {info.get('industry')}\n"
        compiled_data += f"Price: ${price} | Market Cap: ${info.get('marketCap')} | Shares: {info.get('sharesOutstanding')}\n"
        compiled_data += f"30D Avg Vol (Shares): {info.get('averageVolume')} | Trailing EPS: {info.get('trailingEps')}\n"
        compiled_data += f"ROE: {info.get('returnOnEquity')} | Gross Margin: {info.get('grossMargins')} | FCF: {info.get('freeCashflow')}\n"
        compiled_data += f"\n--- Key Income Lines (4 Yrs) ---\n{income}\n"
        compiled_data += f"\n--- Key Balance Sheet Lines (4 Yrs) ---\n{balance}\n"
        compiled_data += f"\n--- Key Cash Flow Lines (4 Yrs) ---\n{cashflow}\n"
        return compiled_data
    except Exception:
        return None

# 5. Compact Single-Equity User Interface
col1, col2 = st.columns([1.2, 2.8])
with col1:
    ticker_raw = st.text_input(
        "Target Equity Ticker (1 Symbol Only)",
        value="V",
        max_chars=12,
        placeholder="e.g. V, KO, MSFT, D05.SI",
        help="Enter one stock ticker symbol per evaluation.",
    )
    st.info("📌 **Limit:** Evaluate **1 equity** at a time for deep-dive accuracy.")
    run_clicked = st.button(
        "Evaluate Equity", type="primary", use_container_width=True
    )

if run_clicked:
    cleaned = ticker_raw.strip().upper()

    if not cleaned:
        st.warning("Please enter a valid stock ticker symbol.")
    elif "," in cleaned or " " in cleaned or ";" in cleaned:
        st.error(
            "⚠️ Single-Equity Limit: Please enter only ONE ticker symbol at a"
            " time (e.g., V)."
        )
    else:
        with st.spinner(f"Gathering live market data for {cleaned}..."):
            live_market_data = fetch_live_stock_data(cleaned)

        if not live_market_data:
            st.error(
                f"Could not retrieve financial data for '{cleaned}'."
                " Please verify the ticker symbol (e.g., V, KO, MSFT, D05.SI)."
            )
        else:
            with st.spinner(f"Generating equity research note for {cleaned}..."):
                user_message = (
                    f"Evaluate this single equity ticker: {cleaned}\n\nUse the"
                    " live Yahoo Finance data below to run your confidential"
                    " internal quality model. Remember: NEVER display the 7"
                    " screening criteria or raw financial ratios in your"
                    f" output:\n{live_market_data}"
                )

                models_to_try = [
                    "gemini-3.5-flash-lite",
                    "gemini-3.8-flash",
                ]
                response = None
                last_error = None

                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=user_message,
                            config=types.GenerateContentConfig(
                                system_instruction=SYSTEM_PROMPT,
                                temperature=0.1,
                            ),
                        )
                        break
                    except Exception as e:
                        last_error = e
                        time.sleep(2)
                        continue

                if response:
                    st.markdown(response.text)
                else:
                    st.error(
                        "All Gemini free-tier models are currently"
                        " experiencing high demand. Please click Evaluate"
                        f" Equity again in a few seconds. ({last_error})"
                    )

st.divider()
st.caption(
    "For independent equity research purposes only. Does not constitute"
    " regulated financial advice."
)
