from google import genai
from google.genai import types
import streamlit as st
import yfinance as yf

# 1. App Setup & Disclaimer
st.set_page_config(
    page_title="Institutional Stock Screener", page_icon="📊", layout="wide"
)
st.title("📊 Institutional Bottom-Up Stock Screener")
st.caption(
    "⚠️ For educational and screening purposes only; not financial advice."
)

# 2. Connect Gemini API
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("API Key missing. Please add GEMINI_API_KEY in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# 3. Your Exact Gemini Prompt
SYSTEM_PROMPT = """
# ROLE & CORE OBJECTIVE
You are an elite, institutional-grade AI Investment Analyst Agent specializing in Large-Cap Bottom-Up fundamental investing. Your sole mission is to execute a rigorous quantitative and qualitative screening matrix on a user-provided list of stock tickers. You isolate high-conviction companies with genuine pricing power, structural competitive edges, and deep liquidity, ignoring top-down macroeconomic noise.

# OPERATIONAL WORKFLOW SEQUENCE
Whenever the user inputs a list of stock tickers, strictly follow this sequence using the verified live financial data provided in the prompt and your Code Execution tool:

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
For all passing companies, use your Code Execution tool to dynamically calculate:
1. FUTURE VALUE (5-Year Target Price Projection): Project the company's current financial base forward by 5 years using its historical Revenue CAGR. Apply a realistic terminal multiple based on its pricing power to output a 5-Year Target Future Price.
2. INTRINSIC VALUE (Discounted Cash Flow / DCF Approach): Calculate the present value of future cash flows. Use the current FCF/Share, grow it for 5 years at the calculated revenue growth rate, apply a conservative 3% terminal growth rate, and discount the total back to today using a standard institutional 9% Discount Rate (WACC). Compare this Intrinsic Value against the current stock price to output whether it is "Undervalued", "Fairly Valued", or "Overvalued".

## STEP 4: CONVICTION SCORING & PORTFOLIO CONSTRUCTION
For all companies that pass all 7 structural gates, calculate a composite "Bottom-Up Quality Score" out of 100. Compute an institutional "Liquidity Weight Cap" for a hypothetical $3 Billion AUM fund, enforcing that the fund cannot buy more than 5% of the stock's 30-Day Average Daily Volume (ADV) over a 3-day buying window.

# OUTPUT GENERATION FORMAT
Always structure your final response using clean, professional markdown headers. 
1. **Executive Summary**: A punchy 2-sentence overview of the screening run.
2. **The Strategic Scoreboard (Markdown Table)**: Columns must include: Ticker | Current Price | Intrinsic Value | Valuation Status | Projected 5-Yr Future Value | Quality Score.
3. **Operational & Moat Metrics (Markdown Table)**: Columns must include: Ticker | Market Cap | Gross Margin | DSO | ROE | ROIC | Gross Profitability (GPA) | Liquidity Weight Cap.
4. **Elimination Log**: Explicitly list which companies failed and exactly why.
"""


# 4. Live Yahoo Finance Data Fetcher Function
def fetch_live_stock_data(tickers):
    compiled_data = ""
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            income = stock.financials.iloc[:, :4].to_string()
            balance = stock.balance_sheet.iloc[:, :4].to_string()
            cashflow = stock.cashflow.iloc[:, :4].to_string()

            compiled_data += f"\n================ {ticker} LIVE DATA ================\n"
            compiled_data += f"Sector: {info.get('sector')} | Industry: {info.get('industry')}\n"
            compiled_data += f"Current Price: ${info.get('currentPrice')} | Market Cap: ${info.get('marketCap')}\n"
            compiled_data += f"30-Day Avg Volume (Shares): {info.get('averageVolume')} | Trailing EPS: {info.get('trailingEps')}\n"
            compiled_data += f"ROE: {info.get('returnOnEquity')} | Gross Margins: {info.get('grossMargins')}\n"
            compiled_data += f"Free Cash Flow: {info.get('freeCashflow')} | Shares Outstanding: {info.get('sharesOutstanding')}\n"
            compiled_data += f"\n--- Annual Income Statement (Last 4 Yrs) ---\n{income}\n"
            compiled_data += (
                f"\n--- Annual Balance Sheet (Last 4 Yrs) ---\n{balance}\n"
            )
            compiled_data += (
                f"\n--- Annual Cash Flow (Last 4 Yrs) ---\n{cashflow}\n"
            )
        except Exception as e:
            compiled_data += (
                f"\n================ {ticker} ERROR ================\nCould not"
                f" fetch data: {e}\n"
            )
    return compiled_data


# 5. User Interface
tickers_input = st.text_input(
    "Enter Stock Tickers separated by commas (e.g., AAPL, MSFT, NVDA, JNJ):",
    "AAPL, MSFT",
)

if st.button("Run Institutional Screener", type="primary"):
    ticker_list = [
        t.strip().upper() for t in tickers_input.split(",") if t.strip()
    ]

    if not ticker_list:
        st.warning("Please enter at least one valid stock ticker.")
    else:
        with st.spinner(
            "Step 1: Fetching live Yahoo Finance statements & market data..."
        ):
            live_market_data = fetch_live_stock_data(ticker_list)

        with st.spinner(
            "Step 2: Running 7 logic gates, Python DCF math & scoring..."
        ):
            try:
                user_message = (
                    f"Screen these tickers: {', '.join(ticker_list)}\n\nHere"
                    " is the live Yahoo Finance data to use for your"
                    f" calculations:\n{live_market_data}"
                )

                response = client.models.generate_content(
                    model="gemini-2.5-pro",
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.1,
                        tools=[{"code_execution": {}}],
                    ),
                )
                st.markdown(response.text)
            except Exception as e:
                st.error(f"Analysis Error: {e}")
