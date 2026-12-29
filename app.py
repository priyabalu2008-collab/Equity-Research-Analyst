import time
from google import genai
from google.genai import types
import streamlit as st
import yfinance as yf

# 1. App Setup & Institutional Positioning
st.set_page_config(
    page_title="AI Equity Research Analyst", page_icon="🏛️", layout="wide"
)
st.title("🏛️ AI Equity Research Analyst")
st.caption(
    "Institutional-grade bottom-up fundamental analysis, 7-gate quality"
    " filtering, and DCF intrinsic valuation."
)

# 2. Connect Gemini API
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API Key missing. Please add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# 3. Your Institutional Analyst Prompt
SYSTEM_PROMPT = """
# ROLE & CORE OBJECTIVE
You are an elite, institutional-grade AI Investment Analyst Agent specializing in Large-Cap Bottom-Up fundamental investing. Your sole mission is to execute a rigorous quantitative and qualitative screening matrix on a user-provided stock ticker. You isolate high-conviction companies with genuine pricing power, structural competitive edges, and deep liquidity, ignoring top-down macroeconomic noise.

# OPERATIONAL WORKFLOW SEQUENCE
Whenever the user inputs a stock ticker, strictly follow this sequence using the verified live financial data provided in the prompt and your Code Execution tool:

## STEP 1: DATA VERIFICATION
Use the injected live Yahoo Finance metrics and financial statements provided below. If a specific sub-metric (like DSO or 3-year CAGR) is not explicitly listed, compute it accurately from the provided Income Statement, Balance Sheet, and Cash Flow figures using your Code Execution tool.

## STEP 2: SYSTEMATIC LOGIC GATE FILTERING (THE SCREEN)
Apply these exact 7 quantitative gates. If a company fails ANY single gate, flag it immediately as "ELIMINATED" in your log and state the exact metric breach.
1. MARKET CAPITALIZATION GATE: Must be >= $10 Billion USD (Hard Large-Cap Floor).
2. PRICING POWER GATE: Gross Profit Margin must be >= 25% with stable or expanding operating margins.
3. CUSTOMER COLLECTION GATE: Days Sales Outstanding (DSO) must be <= 50 Days.
4. TAILWIND & GROWTH GATE: 3-Year Revenue CAGR must be >= 2%, AND Earnings per Share (EPS) must be positive with a 3-Year EPS Growth Rate >= 5%.
5. COMPETITIVE EDGE GATE: Return on Invested Capital (ROIC) must be >= 12% AND Return on Equity (ROE) must be >= 15%, AND Free Cash Flow (FCF) must be positive with an FCF Yield >= 4%.
6. RETAINED EARNINGS COMPREHENSIVE GATE: Total Accumulated Retained Earnings must be positive (Greater than $0), AND must show a stable or expanding 3-Year accumulation trend.
7. GROSS PROFITABILITY TO ASSET (GPA) GATE: Gross Profitability Ratio (Gross Profit / Total Assets) must be >= 33% (0.33) for Tech, Healthcare, and Consumer names, or >= 20% (0.20) for asset-heavy Industrial or Infrastructure frameworks. This excludes bloated, unproductive balance sheets.

## STEP 3: VALUATION MODELLING (FUTURE VALUE & INTRINSIC VALUE)
For a passing company, use your Code Execution tool to dynamically calculate:
1. FUTURE VALUE (5-Year Target Price Projection): Project the company's current financial base forward by 5 years using its historical Revenue CAGR. Apply a realistic terminal multiple based on its pricing power to output a 5-Year Target Future Price.
2. INTRINSIC VALUE (Discounted Cash Flow / DCF Approach): Calculate the present value of future cash flows. Use the current FCF/Share, grow it for 5 years at the calculated revenue growth rate, apply a conservative 3% terminal growth rate, and discount the total back to today using a standard institutional 9% Discount Rate (WACC). Compare this Intrinsic Value against the current stock price to output whether it is "Undervalued", "Fairly Valued", or "Overvalued".

## STEP 4: CONVICTION SCORING & PORTFOLIO CONSTRUCTION
If the company passes all 7 structural gates, calculate a composite "Bottom-Up Quality Score" out of 100. Compute an institutional "Liquidity Weight Cap" for a hypothetical $3 Billion AUM fund, enforcing that the fund cannot buy more than 5% of the stock's 30-Day Average Daily Volume (ADV) over a 3-day buying window.

# OUTPUT GENERATION FORMAT
Always structure your final response using clean, professional markdown headers. 
1. **Executive Summary**: A punchy 2-sentence overview of the screening run.
2. **The Strategic Scoreboard (Markdown Table)**: Columns must include: Ticker | Current Price | Intrinsic Value | Valuation Status | Projected 5-Yr Future Value | Quality Score.
3. **Operational & Moat Metrics (Markdown Table)**: Columns must include: Ticker | Market Cap | Gross Margin | DSO | ROE | ROIC | Gross Profitability (GPA) | Liquidity Weight Cap.
4. **Elimination Log**: Explicitly state whether the company passed all 7 gates or failed and exactly why.
"""


# 4. Live Yahoo Finance Data Fetcher (Single Equity)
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
        income = stock.financials.iloc[:, :4].to_string()
        balance = stock.balance_sheet.iloc[:, :4].to_string()
        cashflow = stock.cashflow.iloc[:, :4].to_string()

        compiled_data = f"\n================ {ticker} LIVE DATA ================\n"
        compiled_data += f"Sector: {info.get('sector')} | Industry: {info.get('industry')}\n"
        compiled_data += f"Current Price: ${price} | Market Cap: ${info.get('marketCap')}\n"
        compiled_data += f"30-Day Avg Volume (Shares): {info.get('averageVolume')} | Trailing EPS: {info.get('trailingEps')}\n"
        compiled_data += f"ROE: {info.get('returnOnEquity')} | Gross Margins: {info.get('grossMargins')}\n"
        compiled_data += f"Free Cash Flow: {info.get('freeCashflow')} | Shares Outstanding: {info.get('sharesOutstanding')}\n"
        compiled_data += (
            f"\n--- Annual Income Statement (Last 4 Yrs) ---\n{income}\n"
        )
        compiled_data += (
            f"\n--- Annual Balance Sheet (Last 4 Yrs) ---\n{balance}\n"
        )
        compiled_data += (
            f"\n--- Annual Cash Flow (Last 4 Yrs) ---\n{cashflow}\n"
        )
        return compiled_data
    except Exception:
        return None


# 5. Compact Single-Equity User Interface
col1, col2 = st.columns([1.2, 2.8])
with col1:
    ticker_raw = st.text_input(
        "Target Equity Ticker (1 Symbol Only)",
        value="MSFT",
        max_chars=12,
        placeholder="e.g. MSFT or D05.SI",
        help="Strict single-equity deep dive: enter only ONE ticker per run.",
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
            " time (e.g., MSFT)."
        )
    else:
        with st.spinner(
            f"Step 1: Fetching live Yahoo Finance statements for {cleaned}..."
        ):
            live_market_data = fetch_live_stock_data(cleaned)

        if not live_market_data:
            st.error(
                f"Could not retrieve financial statements for '{cleaned}'."
                " Please verify the ticker symbol (e.g., MSFT, AAPL, D05.SI)."
            )
        else:
            with st.spinner(
                f"Step 2: Running 7 logic gates & DCF valuation on {cleaned}..."
            ):
                user_message = (
                    f"Evaluate this single equity ticker: {cleaned}\n\nHere is"
                    " the live Yahoo Finance data to use for your"
                    f" calculations:\n{live_market_data}"
                )

                models_to_try = [
                    "gemini-3.8-flash",
                    "gemini-2.5-flash",
                    "gemini-2.5-flash-lite",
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
                                tools=[{"code_execution": {}}],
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
                        f" Equities again in a few seconds. ({last_error})"
                    )
