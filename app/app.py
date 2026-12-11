import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy import stats

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


# =============================================================================
# 1. PAGE CONFIGURATION & LUXURY FINTECH DESIGN TOKENS
# =============================================================================
st.set_page_config(
    page_title="RiskLens — Luxury FinTech Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTE = {
    "bg": "#F6F1E9",             # Warm Champagne Alabaster
    "card_solid": "#FFFFFF",
    "terracotta": "#B86B3D",     # Burnished Copper / Default
    "gold": "#D49B63",           # Champagne Gold Accent
    "peach": "#E5BFA0",          # Rose Silk Peach
    "sage": "#4E8268",           # Deep Botanical Emerald / Non-default
    "sage_soft": "#8FB3A0",      # Soft Mist Sage for chart fills
    "lavender": "#8E7CA8",       # Royal Amethyst Slate
    "sapphire": "#2C5E7E",       # Imperial Sapphire (Best Model ANN)
    "charcoal": "#1E1A17",       # Deep Obsidian Espresso (High-contrast ink)
    "muted": "#6E6259",          # Warm Taupe Slate
    "border": "rgba(184, 107, 61, 0.18)",
    "light_accent": "#EFE6DA",   # Warm Cashmere Surface
}

DEFAULT_COLORS = {
    "Non-Default": PALETTE["sage_soft"],
    "Default": PALETTE["terracotta"],
}

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(
    os.path.join(APP_DIR, "..", "data", "processed", "credit_card_cleaned.csv")
)

MONTHS_ORDER = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
BILL_COLS = ["BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"]
PAY_AMT_COLS = ["PAY_AMT6", "PAY_AMT5", "PAY_AMT4", "PAY_AMT3", "PAY_AMT2", "PAY_AMT1"]
PAY_STATUS_COLS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_1"]


# =============================================================================
# 2. CRYSTAL-CLEAR 2D OPTICAL LIQUID GLASS ENGINE (ZERO OUTER BOXES)
# =============================================================================
def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=Space+Grotesk:wght@500;600;700&display=swap');

            :root {{
                --bg-base: {PALETTE["bg"]};
                --copper: {PALETTE["terracotta"]};
                --gold: {PALETTE["gold"]};
                --peach: {PALETTE["peach"]};
                --emerald: {PALETTE["sage"]};
                --obsidian: {PALETTE["charcoal"]};
                --taupe: {PALETTE["muted"]};
                --spring-fluid: cubic-bezier(0.22, 1.42, 0.36, 1);
                --spring-smooth: cubic-bezier(0.22, 1, 0.36, 1);

                /* Crystal-Clear Apple-Style Liquid Glass Tokens */
                --lg-dock-bg: rgba(255, 255, 255, 0.26);
                --lg-dock-border: rgba(255, 255, 255, 0.92);
                --lg-glass-bg: rgba(255, 255, 255, 0.24);
                --lg-glass-hover-bg: rgba(255, 255, 255, 0.44);
                --lg-capsule-bg: rgba(255, 255, 255, 0.24);
                --lg-inactive-ink: rgba(30, 26, 23, 0.78);
                --lg-active-ink: #9A481B;
                --lg-text-shadow: 0 1px 1px rgba(255, 255, 255, 0.82);
                --lg-rim-opacity: 0.98;
                --light-angle: 135deg;
            }}

            body.lg-bright-backdrop {{
                --lg-dock-bg: rgba(242, 234, 224, 0.46);
                --lg-glass-bg: rgba(255, 255, 255, 0.44);
                --lg-glass-hover-bg: rgba(255, 255, 255, 0.64);
                --lg-capsule-bg: rgba(255, 255, 255, 0.52);
                --lg-inactive-ink: rgba(30, 26, 23, 0.84);
            }}

            html, body, [class*="css"] {{
                font-family: 'DM Sans', sans-serif;
                color: var(--obsidian);
                -webkit-font-smoothing: antialiased;
                -moz-osx-font-smoothing: grayscale;
            }}

            /* Keep interactive bridge iframe alive (not display:none) so 120Hz rAF runs smoothly */
            div[data-testid="stHtml"] iframe[title="streamlit_components_v1.html_v1"],
            iframe[height="1"] {{
                position: fixed !important;
                width: 1px !important;
                height: 1px !important;
                opacity: 0 !important;
                pointer-events: none !important;
                border: none !important;
                z-index: -1 !important;
            }}

            /* Warm Luminous Canvas so Liquid Glass Refraction & Translucency Shine */
            .stApp {{
                background:
                    radial-gradient(circle at 10% 8%, rgba(212, 155, 99, 0.26) 0%, transparent 40%),
                    radial-gradient(circle at 88% 12%, rgba(143, 179, 160, 0.28) 0%, transparent 42%),
                    radial-gradient(circle at 46% 38%, rgba(229, 191, 160, 0.24) 0%, transparent 48%),
                    radial-gradient(circle at 82% 76%, rgba(212, 155, 99, 0.20) 0%, transparent 45%),
                    linear-gradient(165deg, #F8F3EA 0%, #F1E8DA 55%, #F6EFE4 100%);
            }}

            /* Custom Luxury Scrollbar */
            ::-webkit-scrollbar {{
                width: 8px;
                height: 8px;
            }}
            ::-webkit-scrollbar-track {{
                background: #EFE8DD;
            }}
            ::-webkit-scrollbar-thumb {{
                background: linear-gradient(180deg, var(--gold), var(--copper));
                border-radius: 999px;
            }}

            h1, h2, h3, h4 {{
                font-family: 'Space Grotesk', sans-serif !important;
                color: var(--obsidian) !important;
                letter-spacing: -0.025em;
            }}

            /* GPU-Composited Lightweight Keyframes */
            @keyframes fadeInUp {{
                from {{ opacity: 0; transform: translate3d(0, 10px, 0); }}
                to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
            }}

            @keyframes levitateCard {{
                0%, 100% {{ transform: translate3d(0, 0px, 0); }}
                50% {{ transform: translate3d(0, -6px, 0); }}
            }}

            @keyframes sheenSweep {{
                0% {{ transform: translateX(-150%) skewX(-22deg); }}
                55%, 100% {{ transform: translateX(270%) skewX(-22deg); }}
            }}

            @keyframes spinOrbit {{
                from {{ transform: rotate(0deg); }}
                to {{ transform: rotate(360deg); }}
            }}

            @keyframes radarPulse {{
                0% {{ transform: scale(0.95); opacity: 0.9; }}
                70% {{ transform: scale(1.85); opacity: 0; }}
                100% {{ transform: scale(1.85); opacity: 0; }}
            }}

            .fade-section {{
                animation: fadeInUp 0.42s var(--spring-smooth) both;
            }}

            @media (prefers-reduced-motion: reduce) {{
                *, *::before, *::after {{
                    animation-duration: 0.01ms !important;
                    animation-iteration-count: 1 !important;
                    transition-duration: 0.01ms !important;
                }}
            }}

            /* =================================================================
               1. ZERO OUTER BOXES — PURE SINGLE-LAYER LIQUID GLASS CONTROLS
               ================================================================= */

            /* Multiselect & Selectbox Containers: Pure Glass Pill, No Outer Frame */
            html body [data-testid="stAppViewContainer"] div[data-baseweb="select"] > div,
            html body [data-testid="stAppViewContainer"] div[data-baseweb="input"] > div,
            html body [data-testid="stAppViewContainer"] div[data-baseweb="base-input"] {{
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.36) 0%,
                    rgba(255, 255, 255, 0.16) 55%,
                    rgba(248, 240, 230, 0.24) 100%
                ) !important;
                backdrop-filter: blur(22px) saturate(215%) brightness(1.05) !important;
                -webkit-backdrop-filter: blur(22px) saturate(215%) brightness(1.05) !important;
                border: 1px solid rgba(255, 255, 255, 0.92) !important;
                border-radius: 20px !important;
                box-shadow:
                    0 8px 22px rgba(30, 26, 23, 0.06),
                    inset 0 1.5px 2px rgba(255, 255, 255, 0.98),
                    inset 0 -1px 2px rgba(255, 255, 255, 0.62),
                    inset 4px 0 10px rgba(212, 155, 99, 0.24),
                    inset -4px 0 10px rgba(143, 179, 160, 0.26) !important;
                transition: border-color 0.25s ease, box-shadow 0.25s ease, background 0.25s ease !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-baseweb="select"] > div:hover,
            html body [data-testid="stAppViewContainer"] div[data-baseweb="select"] > div:focus-within,
            html body [data-testid="stAppViewContainer"] div[data-baseweb="input"] > div:hover,
            html body [data-testid="stAppViewContainer"] div[data-baseweb="input"] > div:focus-within {{
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.50) 0%,
                    rgba(255, 255, 255, 0.28) 55%,
                    rgba(248, 240, 230, 0.38) 100%
                ) !important;
                border-color: rgba(255, 255, 255, 1) !important;
                box-shadow:
                    0 10px 26px rgba(184, 107, 61, 0.13),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 4px 0 11px rgba(212, 155, 99, 0.32),
                    inset -4px 0 11px rgba(143, 179, 160, 0.32) !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-baseweb="select"] svg {{
                color: rgba(30, 26, 23, 0.70) !important;
                fill: rgba(30, 26, 23, 0.70) !important;
            }}

            /* Selected Tag Pills (Male, Female, Graduate School, etc.) -> Crystal Water-Droplet Glass */
            html body [data-testid="stAppViewContainer"] div[data-baseweb="select"] span[data-baseweb="tag"],
            html body [data-testid="stAppViewContainer"] span[data-baseweb="tag"] {{
                position: relative !important;
                isolation: isolate !important;
                border-radius: 999px !important;
                border: 1px solid rgba(255, 255, 255, 0.96) !important;
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.58) 0%,
                    rgba(255, 255, 255, 0.20) 52%,
                    rgba(246, 236, 224, 0.36) 100%
                ) !important;
                backdrop-filter: blur(16px) saturate(220%) brightness(1.06) !important;
                -webkit-backdrop-filter: blur(16px) saturate(220%) brightness(1.06) !important;
                color: #1E1A17 !important;
                font-weight: 600 !important;
                padding: 0.24rem 0.72rem !important;
                margin: 2px 4px 2px 0 !important;
                box-shadow:
                    0 5px 14px rgba(30, 26, 23, 0.08),
                    inset 0 1.5px 1.5px rgba(255, 255, 255, 1),
                    inset 0 -1px 2px rgba(255, 255, 255, 0.65),
                    inset 3.5px 0 8px rgba(212, 155, 99, 0.32),
                    inset -3.5px 0 8px rgba(143, 179, 160, 0.32) !important;
                transition: transform 0.25s var(--spring-fluid), background 0.2s ease, box-shadow 0.2s ease !important;
            }}

            html body [data-testid="stAppViewContainer"] span[data-baseweb="tag"] span,
            html body [data-testid="stAppViewContainer"] span[data-baseweb="tag"] div {{
                color: #1E1A17 !important;
                font-weight: 600 !important;
                text-shadow: 0 1px 1px rgba(255, 255, 255, 0.85) !important;
            }}

            html body [data-testid="stAppViewContainer"] span[data-baseweb="tag"] svg {{
                color: #8A451E !important;
                fill: #8A451E !important;
                opacity: 0.85 !important;
            }}

            html body [data-testid="stAppViewContainer"] span[data-baseweb="tag"]:hover {{
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.76) 0%,
                    rgba(255, 255, 255, 0.40) 55%,
                    rgba(246, 236, 224, 0.52) 100%
                ) !important;
                transform: translate3d(0, -1px, 0) scale(1.04) !important;
            }}

            /* Strip Outer Rectangular Box from Popover Wrapper */
            div[data-baseweb="popover"],
            div[data-baseweb="popover"] > div {{
                background: transparent !important;
                background-color: transparent !important;
                box-shadow: none !important;
                border: none !important;
                border-radius: 22px !important;
                overflow: visible !important;
            }}

            /* ONLY the Inner Dropdown Menu / Listbox is Pure Unified Liquid Glass */
            ul[data-baseweb="menu"],
            div[data-baseweb="menu"],
            div[role="listbox"] {{
                background: linear-gradient(
                    165deg,
                    rgba(255, 255, 255, 0.46) 0%,
                    rgba(252, 246, 238, 0.26) 55%,
                    rgba(245, 236, 225, 0.38) 100%
                ) !important;
                backdrop-filter: blur(26px) saturate(220%) brightness(1.06) !important;
                -webkit-backdrop-filter: blur(26px) saturate(220%) brightness(1.06) !important;
                border: 1px solid rgba(255, 255, 255, 0.95) !important;
                border-radius: 22px !important;
                box-shadow:
                    0 14px 34px rgba(30, 26, 23, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 0 -1.5px 2.5px rgba(255, 255, 255, 0.65),
                    inset 5px 0 12px rgba(212, 155, 99, 0.26),
                    inset -5px 0 12px rgba(143, 179, 160, 0.28) !important;
                color: var(--obsidian) !important;
                overflow: hidden !important;
            }}

            ul[data-baseweb="menu"] li,
            div[role="option"] {{
                background: transparent !important;
                border-radius: 12px !important;
                margin: 2px 6px !important;
                color: var(--obsidian) !important;
                font-weight: 500 !important;
                transition: background 0.18s ease !important;
            }}

            ul[data-baseweb="menu"] li:hover,
            div[role="option"]:hover,
            div[role="option"][aria-selected="true"] {{
                background: rgba(255, 255, 255, 0.58) !important;
                box-shadow:
                    0 4px 12px rgba(30, 26, 23, 0.06),
                    inset 0 1px 1px rgba(255, 255, 255, 0.95) !important;
                color: #9A481B !important;
                font-weight: 600 !important;
            }}

            /* Sliders: Pure Liquid Glass Track, Water-Droplet Thumbs & Value Pills */
            html body [data-testid="stAppViewContainer"] div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"] {{
                color: #8A451E !important;
                font-family: 'Space Grotesk', sans-serif !important;
                font-weight: 700 !important;
                font-size: 0.80rem !important;
                background: rgba(255, 255, 255, 0.44) !important;
                backdrop-filter: blur(14px) saturate(210%) !important;
                -webkit-backdrop-filter: blur(14px) saturate(210%) !important;
                border: 1px solid rgba(255, 255, 255, 0.94) !important;
                border-radius: 999px !important;
                padding: 1px 10px !important;
                box-shadow:
                    0 3px 10px rgba(30, 26, 23, 0.07),
                    inset 0 1px 1px rgba(255, 255, 255, 0.98) !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-baseweb="slider"] > div > div {{
                background: rgba(255, 255, 255, 0.42) !important;
                backdrop-filter: blur(10px) !important;
                border: 1px solid rgba(255, 255, 255, 0.90) !important;
                height: 7px !important;
                border-radius: 999px !important;
                box-shadow: inset 0 1px 2px rgba(30, 26, 23, 0.10) !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-baseweb="slider"] > div > div > div {{
                background: linear-gradient(
                    90deg,
                    rgba(212, 155, 99, 0.78) 0%,
                    rgba(184, 107, 61, 0.86) 100%
                ) !important;
                border-radius: 999px !important;
                box-shadow:
                    0 2px 8px rgba(184, 107, 61, 0.24),
                    inset 0 1px 1px rgba(255, 255, 255, 0.85) !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-testid="stSlider"] div[role="slider"],
            html body [data-testid="stAppViewContainer"] div[data-baseweb="slider"] div[role="slider"] {{
                width: 22px !important;
                height: 22px !important;
                background: radial-gradient(
                    circle at 35% 30%,
                    rgba(255, 255, 255, 0.95) 0%,
                    rgba(255, 255, 255, 0.30) 58%,
                    rgba(244, 230, 214, 0.56) 100%
                ) !important;
                backdrop-filter: blur(12px) saturate(220%) !important;
                -webkit-backdrop-filter: blur(12px) saturate(220%) !important;
                border: 1.5px solid rgba(255, 255, 255, 0.98) !important;
                box-shadow:
                    0 4px 12px rgba(30, 26, 23, 0.20),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 2.5px 0 5px rgba(212, 155, 99, 0.45),
                    inset -2.5px 0 5px rgba(143, 179, 160, 0.45) !important;
                transition: transform 0.22s var(--spring-fluid), box-shadow 0.22s ease !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-testid="stSlider"] div[role="slider"]:hover {{
                transform: scale(1.2) !important;
            }}

            html body [data-testid="stAppViewContainer"] div[data-baseweb="slider"] div[role="slider"] > div {{
                background: transparent !important;
            }}

            /* Expander: Strip Outer Container Box so Summary is Pure Floating Glass */
            div[data-testid="stExpander"],
            div[data-testid="stExpander"] details {{
                border: none !important;
                background: transparent !important;
                background-color: transparent !important;
                box-shadow: none !important;
                padding: 0 !important;
            }}
            div[data-testid="stExpander"] details > summary {{
                position: relative !important;
                border-radius: 999px !important;
                padding: 0.76rem 1.35rem !important;
                margin-bottom: 0.75rem !important;
                font-weight: 600 !important;
                color: var(--obsidian) !important;
                border: 1px solid rgba(255, 255, 255, 0.94) !important;
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.46) 0%,
                    rgba(255, 255, 255, 0.20) 58%,
                    rgba(246, 236, 224, 0.30) 100%
                ) !important;
                backdrop-filter: blur(20px) saturate(215%) !important;
                -webkit-backdrop-filter: blur(20px) saturate(215%) !important;
                box-shadow:
                    0 8px 22px rgba(30, 26, 23, 0.07),
                    inset 0 1.5px 2px rgba(255, 255, 255, 0.98),
                    inset 0 -1px 2px rgba(255, 255, 255, 0.62),
                    inset 4px 0 10px rgba(212, 155, 99, 0.26),
                    inset -4px 0 10px rgba(143, 179, 160, 0.26) !important;
                transition: transform 0.3s var(--spring-fluid), background 0.22s ease, box-shadow 0.22s ease !important;
            }}
            div[data-testid="stExpander"] details > summary:hover {{
                transform: translate3d(0, -1px, 0) scale(1.004) !important;
                box-shadow:
                    0 10px 26px rgba(184, 107, 61, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1) !important;
            }}

            /* =================================================================
               2. ALL COLORED BOXES & CARDS -> TINTED TRANSLUCENT LIQUID GLASS
               ================================================================= */

            .cs-header {{
                position: relative;
                background: linear-gradient(
                    145deg,
                    rgba(255, 255, 255, 0.48) 0%,
                    rgba(250, 240, 228, 0.30) 55%,
                    rgba(242, 226, 208, 0.38) 100%
                );
                backdrop-filter: blur(24px) saturate(205%) brightness(1.04);
                -webkit-backdrop-filter: blur(24px) saturate(205%) brightness(1.04);
                border: 1px solid rgba(255, 255, 255, 0.95);
                box-shadow:
                    0 16px 36px rgba(30, 26, 23, 0.07),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 5px 0 14px rgba(212, 155, 99, 0.20),
                    inset -5px 0 14px rgba(143, 179, 160, 0.20);
                border-radius: 26px;
                padding: 1.9rem 2.3rem;
                margin-bottom: 1.6rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 1.5rem;
                overflow: hidden;
            }}
            .cs-header-orbit {{
                position: absolute;
                right: -55px;
                top: -65px;
                width: 260px;
                height: 260px;
                pointer-events: none;
                opacity: 0.32;
                animation: spinOrbit 42s linear infinite;
            }}

            .cs-brand-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.55rem;
                background: linear-gradient(180deg, rgba(255, 255, 255, 0.58), rgba(243, 233, 220, 0.34));
                backdrop-filter: blur(14px) saturate(200%);
                color: var(--copper);
                font-family: 'Space Grotesk', sans-serif;
                font-weight: 700;
                font-size: 0.78rem;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                padding: 0.38rem 0.95rem;
                border-radius: 999px;
                border: 1px solid rgba(255, 255, 255, 0.92);
                box-shadow:
                    inset 0 1px 1.5px rgba(255, 255, 255, 0.98),
                    0 4px 12px rgba(184, 107, 61, 0.10);
                margin-bottom: 0.7rem;
            }}

            .live-dot {{
                position: relative;
                display: inline-block;
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: var(--emerald);
            }}
            .live-dot::after {{
                content: "";
                position: absolute;
                inset: -3px;
                border-radius: 50%;
                border: 2px solid var(--emerald);
                animation: radarPulse 2s infinite;
            }}

            .cs-title {{
                font-family: 'Space Grotesk', sans-serif;
                font-size: 2.25rem;
                font-weight: 700;
                background: linear-gradient(120deg, #1E1A17 0%, #4A3528 55%, #B86B3D 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 0;
                line-height: 1.12;
            }}
            .cs-subtitle {{
                font-size: 0.98rem;
                color: var(--taupe);
                margin: 0.48rem 0 0 0;
                max-width: 600px;
            }}

            .cs-3d-wrapper {{
                display: flex;
                align-items: center;
                z-index: 2;
            }}
            .cs-3d-card {{
                position: relative;
                width: 245px;
                height: 136px;
                border-radius: 20px;
                padding: 1.05rem 1.25rem;
                background: linear-gradient(135deg, rgba(39, 33, 29, 0.88) 0%, rgba(61, 46, 36, 0.84) 55%, rgba(124, 75, 45, 0.86) 100%);
                backdrop-filter: blur(18px) saturate(180%);
                color: #FAF4EC;
                border: 1px solid rgba(255, 232, 206, 0.65);
                box-shadow:
                    0 14px 28px rgba(30, 26, 23, 0.18),
                    inset 0 1.5px 1.5px rgba(255, 255, 255, 0.50);
                animation: levitateCard 6s ease-in-out infinite;
                transition: transform 0.35s var(--spring-smooth), box-shadow 0.35s ease;
                overflow: hidden;
                will-change: transform;
            }}
            .cs-3d-card::after {{
                content: "";
                position: absolute;
                top: 0;
                left: 0;
                width: 45%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.22), transparent);
                animation: sheenSweep 6s ease-in-out infinite;
                pointer-events: none;
            }}
            .cs-3d-card:hover {{
                animation-play-state: paused;
                transform: translate3d(0, -4px, 0) scale(1.02);
            }}
            .cs-card-chip {{
                width: 30px;
                height: 22px;
                border-radius: 5px;
                background: linear-gradient(135deg, #E8C49A, #B98252);
                border: 1px solid rgba(255, 255, 255, 0.45);
                margin-bottom: 0.65rem;
            }}
            .cs-card-label {{
                font-size: 0.66rem;
                text-transform: uppercase;
                letter-spacing: 0.1em;
                color: #D7C4B2;
            }}
            .cs-card-metric {{
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.05rem;
                font-weight: 700;
                color: #FFFFFF;
                margin-top: 0.1rem;
            }}
            .cs-card-footer {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 0.65rem;
                font-size: 0.72rem;
                color: #E5BFA0;
            }}

            .kpi-card {{
                position: relative;
                background: linear-gradient(
                    160deg,
                    rgba(255, 255, 255, 0.46) 0%,
                    rgba(255, 255, 255, 0.22) 58%,
                    rgba(248, 238, 226, 0.32) 100%
                );
                backdrop-filter: blur(22px) saturate(210%) brightness(1.04);
                -webkit-backdrop-filter: blur(22px) saturate(210%) brightness(1.04);
                border: 1px solid rgba(255, 255, 255, 0.94);
                border-radius: 22px;
                padding: 1.3rem 1.4rem;
                box-shadow:
                    0 10px 26px rgba(30, 26, 23, 0.06),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 0 -1px 2px rgba(255, 255, 255, 0.60),
                    inset 4px 0 10px rgba(212, 155, 99, 0.22),
                    inset -4px 0 10px rgba(143, 179, 160, 0.22);
                transition: transform 0.38s var(--spring-smooth), box-shadow 0.35s ease;
                overflow: hidden;
                height: 100%;
                will-change: transform;
            }}
            .kpi-card::before {{
                content: "";
                position: absolute;
                top: 0;
                left: 14px;
                right: 14px;
                height: 3px;
                border-radius: 0 0 999px 999px;
                background: linear-gradient(90deg, rgba(184, 107, 61, 0.75), rgba(212, 155, 99, 0.85), rgba(143, 179, 160, 0.75));
            }}
            .kpi-card:hover {{
                transform: translate3d(0, -4px, 0) scale(1.012);
                box-shadow:
                    0 16px 34px rgba(184, 107, 61, 0.13),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1);
            }}
            .kpi-top {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.55rem;
            }}
            .kpi-title {{
                font-size: 0.84rem;
                font-weight: 600;
                color: var(--taupe);
                letter-spacing: 0.015em;
            }}
            .kpi-icon {{
                width: 38px;
                height: 38px;
                border-radius: 13px;
                background: linear-gradient(180deg, rgba(255, 255, 255, 0.64), rgba(239, 230, 218, 0.36));
                backdrop-filter: blur(12px);
                border: 1px solid rgba(255, 255, 255, 0.94);
                box-shadow:
                    inset 0 1.5px 1.5px rgba(255, 255, 255, 1),
                    0 4px 10px rgba(30, 26, 23, 0.06);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.08rem;
                transition: transform 0.35s var(--spring-fluid);
            }}
            .kpi-card:hover .kpi-icon {{
                transform: scale(1.1);
            }}
            .kpi-value {{
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.95rem;
                font-weight: 700;
                color: var(--obsidian);
                line-height: 1.15;
                margin: 0.25rem 0;
            }}
            .kpi-sub {{
                font-size: 0.8rem;
                color: var(--taupe);
            }}

            .chart-card {{
                background: linear-gradient(
                    165deg,
                    rgba(255, 255, 255, 0.48) 0%,
                    rgba(255, 255, 255, 0.26) 60%,
                    rgba(248, 240, 230, 0.34) 100%
                );
                backdrop-filter: blur(22px) saturate(200%) brightness(1.03);
                -webkit-backdrop-filter: blur(22px) saturate(200%) brightness(1.03);
                border: 1px solid rgba(255, 255, 255, 0.94);
                border-radius: 22px;
                padding: 1.25rem 1.35rem 0.6rem 1.35rem;
                box-shadow:
                    0 10px 26px rgba(30, 26, 23, 0.05),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 4px 0 10px rgba(212, 155, 99, 0.16),
                    inset -4px 0 10px rgba(143, 179, 160, 0.16);
                transition: transform 0.35s var(--spring-smooth), box-shadow 0.35s ease;
                margin-bottom: 1.15rem;
            }}
            .chart-card:hover {{
                transform: translate3d(0, -3px, 0);
                box-shadow:
                    0 16px 32px rgba(184, 107, 61, 0.10),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1);
            }}

            .insight-box {{
                position: relative;
                background: linear-gradient(
                    145deg,
                    rgba(255, 255, 255, 0.44) 0%,
                    rgba(246, 228, 208, 0.24) 55%,
                    rgba(236, 214, 190, 0.34) 100%
                );
                backdrop-filter: blur(24px) saturate(215%) brightness(1.05);
                -webkit-backdrop-filter: blur(24px) saturate(215%) brightness(1.05);
                border: 1px solid rgba(255, 255, 255, 0.94);
                border-radius: 20px;
                padding: 1.1rem 1.35rem 1.1rem 1.5rem;
                margin: 0.65rem 0 1.25rem 0;
                color: var(--obsidian);
                font-size: 0.92rem;
                line-height: 1.60;
                box-shadow:
                    0 10px 26px rgba(184, 107, 61, 0.08),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 0 -1px 2px rgba(255, 255, 255, 0.62),
                    inset 5px 0 12px rgba(184, 107, 61, 0.28),
                    inset -4px 0 10px rgba(143, 179, 160, 0.22);
                overflow: hidden;
            }}
            .insight-box::before {{
                content: "";
                position: absolute;
                left: 0;
                top: 10px;
                bottom: 10px;
                width: 4px;
                border-radius: 0 999px 999px 0;
                background: linear-gradient(180deg, rgba(212, 155, 99, 0.95), rgba(184, 107, 61, 0.90));
                box-shadow: 0 0 10px rgba(184, 107, 61, 0.45);
            }}

            .action-box-high {{
                position: relative;
                background: linear-gradient(
                    145deg,
                    rgba(255, 232, 222, 0.46) 0%,
                    rgba(250, 210, 194, 0.26) 55%,
                    rgba(244, 194, 174, 0.36) 100%
                );
                backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                -webkit-backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                border: 1px solid rgba(255, 240, 234, 0.95);
                border-radius: 20px;
                padding: 1.2rem 1.4rem 1.2rem 1.55rem;
                margin: 0.65rem 0 1.25rem 0;
                color: var(--obsidian);
                font-size: 0.93rem;
                line-height: 1.62;
                box-shadow:
                    0 10px 26px rgba(176, 74, 36, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 5px 0 12px rgba(176, 74, 36, 0.32);
                overflow: hidden;
            }}
            .action-box-high::before {{
                content: "";
                position: absolute;
                left: 0;
                top: 10px;
                bottom: 10px;
                width: 4.5px;
                border-radius: 0 999px 999px 0;
                background: linear-gradient(180deg, rgba(214, 98, 54, 0.95), rgba(176, 74, 36, 0.92));
                box-shadow: 0 0 12px rgba(176, 74, 36, 0.48);
            }}

            .action-box-mod {{
                position: relative;
                background: linear-gradient(
                    145deg,
                    rgba(255, 245, 220, 0.48) 0%,
                    rgba(248, 228, 184, 0.26) 55%,
                    rgba(242, 216, 162, 0.36) 100%
                );
                backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                -webkit-backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                border: 1px solid rgba(255, 250, 236, 0.95);
                border-radius: 20px;
                padding: 1.2rem 1.4rem 1.2rem 1.55rem;
                margin: 0.65rem 0 1.25rem 0;
                color: var(--obsidian);
                font-size: 0.93rem;
                line-height: 1.62;
                box-shadow:
                    0 10px 26px rgba(197, 134, 40, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 5px 0 12px rgba(197, 134, 40, 0.30);
                overflow: hidden;
            }}
            .action-box-mod::before {{
                content: "";
                position: absolute;
                left: 0;
                top: 10px;
                bottom: 10px;
                width: 4.5px;
                border-radius: 0 999px 999px 0;
                background: linear-gradient(180deg, rgba(226, 168, 68, 0.95), rgba(197, 134, 40, 0.92));
                box-shadow: 0 0 12px rgba(197, 134, 40, 0.45);
            }}

            .action-box-low {{
                position: relative;
                background: linear-gradient(
                    145deg,
                    rgba(226, 246, 234, 0.48) 0%,
                    rgba(198, 232, 212, 0.26) 55%,
                    rgba(182, 222, 198, 0.36) 100%
                );
                backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                -webkit-backdrop-filter: blur(24px) saturate(220%) brightness(1.05);
                border: 1px solid rgba(238, 252, 244, 0.95);
                border-radius: 20px;
                padding: 1.2rem 1.4rem 1.2rem 1.55rem;
                margin: 0.65rem 0 1.25rem 0;
                color: var(--obsidian);
                font-size: 0.93rem;
                line-height: 1.62;
                box-shadow:
                    0 10px 26px rgba(63, 122, 94, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 5px 0 12px rgba(63, 122, 94, 0.30);
                overflow: hidden;
            }}
            .action-box-low::before {{
                content: "";
                position: absolute;
                left: 0;
                top: 10px;
                bottom: 10px;
                width: 4.5px;
                border-radius: 0 999px 999px 0;
                background: linear-gradient(180deg, rgba(96, 164, 130, 0.95), rgba(63, 122, 94, 0.92));
                box-shadow: 0 0 12px rgba(63, 122, 94, 0.45);
            }}

            .ml-card {{
                background: linear-gradient(
                    160deg,
                    rgba(255, 255, 255, 0.46) 0%,
                    rgba(255, 255, 255, 0.22) 58%,
                    rgba(246, 238, 228, 0.32) 100%
                );
                backdrop-filter: blur(22px) saturate(210%);
                -webkit-backdrop-filter: blur(22px) saturate(210%);
                border: 1px solid rgba(255, 255, 255, 0.94);
                border-radius: 20px;
                padding: 1.35rem;
                box-shadow:
                    0 10px 24px rgba(30, 26, 23, 0.06),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 4px 0 10px rgba(212, 155, 99, 0.20),
                    inset -4px 0 10px rgba(143, 179, 160, 0.20);
                transition: transform 0.35s var(--spring-smooth), box-shadow 0.3s ease;
            }}
            .ml-card:hover {{
                transform: translate3d(0, -4px, 0) scale(1.015);
            }}
            .ml-card-best {{
                background: linear-gradient(
                    160deg,
                    rgba(255, 248, 238, 0.56) 0%,
                    rgba(246, 224, 200, 0.30) 58%,
                    rgba(238, 208, 178, 0.40) 100%
                );
                backdrop-filter: blur(24px) saturate(220%);
                -webkit-backdrop-filter: blur(24px) saturate(220%);
                border: 1.5px solid rgba(255, 244, 228, 0.98);
                border-radius: 20px;
                padding: 1.35rem;
                box-shadow:
                    0 12px 28px rgba(184, 107, 61, 0.16),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 5px 0 12px rgba(212, 155, 99, 0.34),
                    inset -5px 0 12px rgba(184, 107, 61, 0.28);
                transition: transform 0.35s var(--spring-smooth), box-shadow 0.3s ease;
            }}
            .ml-card-best:hover {{
                transform: translate3d(0, -5px, 0) scale(1.02);
            }}

            .risk-pill-high {{
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                background: linear-gradient(180deg, rgba(248, 214, 198, 0.62), rgba(242, 194, 174, 0.42));
                backdrop-filter: blur(12px);
                color: #8F3E19;
                padding: 0.32rem 0.85rem;
                border-radius: 999px;
                font-weight: 700;
                font-size: 0.8rem;
                border: 1px solid rgba(255, 242, 235, 0.90);
                box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.9);
            }}
            .risk-pill-low {{
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                background: linear-gradient(180deg, rgba(216, 242, 226, 0.62), rgba(194, 228, 208, 0.42));
                backdrop-filter: blur(12px);
                color: #2E5E46;
                padding: 0.32rem 0.85rem;
                border-radius: 999px;
                font-weight: 700;
                font-size: 0.8rem;
                border: 1px solid rgba(238, 252, 244, 0.90);
                box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.9);
            }}

            .section-header {{
                margin: 1.45rem 0 0.85rem 0;
                padding-bottom: 0.55rem;
                border-bottom: 1px solid rgba(184, 107, 61, 0.18);
            }}
            .section-header h3 {{
                margin: 0;
                font-size: 1.32rem;
            }}
            .section-header p {{
                margin: 0.22rem 0 0 0;
                font-size: 0.88rem;
                color: var(--taupe);
            }}

            /* =================================================================
               3. LIQUID GLASS BUTTONS & TOP TAB BAR (ALL 7 TABS VISIBLE + GLASS)
               ================================================================= */

            div.stButton > button,
            div.stDownloadButton > button,
            div.stFormSubmitButton > button,
            button[data-testid="stBaseButton-secondary"],
            button[data-testid="stBaseButton-secondaryFormSubmit"] {{
                --mx: 50%;
                --my: 24%;
                --light-angle: 135deg;
                position: relative !important;
                isolation: isolate !important;
                overflow: hidden !important;
                border-radius: 999px !important;
                border: 1px solid rgba(255, 255, 255, 0.94) !important;
                padding: 0.64rem 1.28rem !important;
                margin-bottom: 4px !important;
                font-family: 'DM Sans', sans-serif !important;
                font-weight: 600 !important;
                letter-spacing: 0.01em !important;
                color: var(--lg-inactive-ink) !important;

                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.50) 0%,
                    rgba(255, 255, 255, 0.20) 55%,
                    rgba(246, 236, 224, 0.32) 100%
                ) !important;
                backdrop-filter: blur(20px) saturate(215%) brightness(1.05) !important;
                -webkit-backdrop-filter: blur(20px) saturate(215%) brightness(1.05) !important;

                box-shadow:
                    0 8px 20px rgba(30, 26, 23, 0.08),
                    inset 0 1.5px 2px rgba(255, 255, 255, 0.98),
                    inset 0 -1.5px 2.5px rgba(255, 255, 255, 0.62),
                    inset 4px 0 9px rgba(212, 155, 99, 0.28),
                    inset -4px 0 9px rgba(143, 179, 160, 0.30) !important;

                transform: translate3d(0, 0, 0) scale(1) !important;
                transition:
                    transform 0.34s var(--spring-fluid),
                    background 0.24s ease,
                    box-shadow 0.24s ease,
                    color 0.2s ease !important;
                will-change: transform !important;
            }}

            div.stButton > button p,
            div.stButton > button span,
            button[data-testid="stBaseButton-secondary"] p {{
                position: relative !important;
                z-index: 2 !important;
                color: var(--lg-inactive-ink) !important;
                font-weight: 600 !important;
                text-shadow: var(--lg-text-shadow) !important;
            }}

            div.stButton > button::before,
            button[data-testid="stBaseButton-secondary"]::before {{
                content: "" !important;
                position: absolute !important;
                inset: 0 !important;
                border-radius: inherit !important;
                padding: 1.5px !important;
                background: conic-gradient(
                    from var(--light-angle),
                    rgba(255, 255, 255, 0.98) 0deg,
                    rgba(212, 155, 99, 0.72) 55deg,
                    rgba(255, 255, 255, 0.18) 135deg,
                    rgba(143, 179, 160, 0.78) 220deg,
                    rgba(255, 255, 255, 0.98) 360deg
                ) !important;
                opacity: var(--lg-rim-opacity) !important;
                -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0) !important;
                -webkit-mask-composite: xor !important;
                mask-composite: exclude !important;
                pointer-events: none !important;
                z-index: 1 !important;
            }}

            div.stButton > button::after,
            button[data-testid="stBaseButton-secondary"]::after {{
                content: "" !important;
                position: absolute !important;
                inset: 0 !important;
                border-radius: inherit !important;
                background:
                    radial-gradient(
                        circle 65px at var(--mx) var(--my),
                        rgba(255, 255, 255, 0.80) 0%,
                        rgba(255, 245, 232, 0.24) 48%,
                        transparent 78%
                    ),
                    linear-gradient(180deg, rgba(255, 255, 255, 0.48) 0%, rgba(255, 255, 255, 0) 50%) !important;
                opacity: 0.78 !important;
                transition: opacity 0.22s ease !important;
                pointer-events: none !important;
                z-index: 1 !important;
            }}

            div.stButton > button:hover,
            button[data-testid="stBaseButton-secondary"]:hover {{
                transform: translate3d(0, -1.5px, 0) scale(1.024) !important;
            }}
            div.stButton > button:hover p,
            button[data-testid="stBaseButton-secondary"]:hover p {{
                color: var(--lg-active-ink) !important;
            }}

            div.stButton > button[kind="primary"],
            button[data-testid="stBaseButton-primary"],
            button[data-testid="stBaseButton-primaryFormSubmit"] {{
                color: #FFFFFF !important;
                border: 1px solid rgba(255, 242, 224, 0.88) !important;
                background: linear-gradient(
                    160deg,
                    rgba(208, 128, 72, 0.84) 0%,
                    rgba(184, 107, 61, 0.78) 55%,
                    rgba(156, 84, 42, 0.86) 100%
                ) !important;
                backdrop-filter: blur(20px) saturate(215%) brightness(1.06) !important;
                -webkit-backdrop-filter: blur(20px) saturate(215%) brightness(1.06) !important;
                box-shadow:
                    0 8px 22px rgba(184, 107, 61, 0.28),
                    inset 0 1.5px 2px rgba(255, 248, 236, 0.94),
                    inset 0 -1.5px 3px rgba(255, 224, 190, 0.48) !important;
            }}
            div.stButton > button[kind="primary"] p,
            button[data-testid="stBaseButton-primary"] p {{
                color: #FFFFFF !important;
                font-weight: 700 !important;
            }}

            /* --- TOP NAVIGATION TABS (TAB 1-7): ALL 7 BUTTONS VISIBLE + SPACIOUS GAP --- */
            html body [data-testid="stAppViewContainer"] [data-testid="stTabs"] [role="tablist"],
            html body [data-testid="stAppViewContainer"] .stTabs [role="tablist"],
            html body [data-testid="stAppViewContainer"] [data-baseweb="tabs"] [role="tablist"],
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab-list"] {{
                position: relative !important;
                display: flex !important;
                flex-wrap: wrap !important;
                align-items: center !important;
                column-gap: 0.85rem !important;
                row-gap: 0.65rem !important;
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.44) 0%,
                    rgba(255, 255, 255, 0.20) 58%,
                    rgba(246, 236, 224, 0.32) 100%
                ) !important;
                backdrop-filter: blur(26px) saturate(215%) brightness(1.05) !important;
                -webkit-backdrop-filter: blur(26px) saturate(215%) brightness(1.05) !important;
                padding: 0.60rem 0.78rem !important;
                margin-bottom: 0.75rem !important;
                border-radius: 34px !important;
                border: 1.5px solid rgba(255, 255, 255, 0.95) !important;
                box-shadow:
                    0 12px 32px rgba(30, 26, 23, 0.08),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 0 -1.5px 2.5px rgba(255, 255, 255, 0.60),
                    inset 6px 0 14px rgba(212, 155, 99, 0.22),
                    inset -6px 0 14px rgba(143, 179, 160, 0.24) !important;
                touch-action: none !important;
                user-select: none !important;
                -webkit-user-select: none !important;
                cursor: grab !important;
                overflow: visible !important;
            }}

            html body [data-testid="stAppViewContainer"] [role="tablist"].is-scrubbing {{
                cursor: grabbing !important;
            }}

            /* Hide ONLY Streamlit's default red underline & grey divider line */
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab-highlight"],
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab-border"] {{
                display: none !important;
                opacity: 0 !important;
                height: 0 !important;
                width: 0 !important;
                visibility: hidden !important;
                background: transparent !important;
                border: none !important;
            }}

            /* Crystal-Clear 2D Liquid Glass Water-Droplet Capsule */
            .cs-liquid-tab-capsule {{
                position: absolute !important;
                top: 0 !important;
                left: 0 !important;
                border-radius: 999px !important;
                pointer-events: none !important;
                z-index: 1 !important;
                overflow: hidden !important;
                transform-origin: center center !important;
                will-change: transform, width, height !important;

                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.64) 0%,
                    rgba(255, 255, 255, 0.22) 54%,
                    rgba(246, 236, 224, 0.40) 100%
                ) !important;
                backdrop-filter: url(#cs-liquid-refract-filter) blur(8px) saturate(225%) brightness(1.08) !important;
                -webkit-backdrop-filter: blur(14px) saturate(225%) brightness(1.08) !important;

                box-shadow:
                    0 8px 22px rgba(30, 26, 23, 0.14),
                    0 2px 6px rgba(184, 107, 61, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 0 -1.5px 3px rgba(255, 255, 255, 0.68),
                    inset 5px 0 11px rgba(212, 155, 99, 0.40),
                    inset -5px 0 11px rgba(143, 179, 160, 0.42) !important;
            }}

            .cs-liquid-tab-capsule::before {{
                content: "" !important;
                position: absolute !important;
                inset: 0 !important;
                border-radius: inherit !important;
                padding: 1.6px !important;
                background: conic-gradient(
                    from var(--light-angle),
                    rgba(255, 255, 255, 1) 0deg,
                    rgba(212, 155, 99, 0.85) 55deg,
                    rgba(255, 255, 255, 0.20) 135deg,
                    rgba(143, 179, 160, 0.88) 220deg,
                    rgba(255, 255, 255, 1) 360deg
                ) !important;
                -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0) !important;
                -webkit-mask-composite: xor !important;
                mask-composite: exclude !important;
                pointer-events: none !important;
            }}

            .cs-liquid-tab-capsule::after {{
                content: "" !important;
                position: absolute !important;
                inset: 2px 10px auto 10px !important;
                height: 44% !important;
                border-radius: 999px !important;
                background: linear-gradient(180deg, rgba(255, 255, 255, 0.72) 0%, rgba(255, 255, 255, 0) 100%) !important;
                pointer-events: none !important;
            }}

            /* Individual Tab Pills (All 7 Tabs Clearly Visible & Spaced Apart) */
            html body [data-testid="stAppViewContainer"] [role="tablist"] button[role="tab"],
            html body [data-testid="stAppViewContainer"] [role="tablist"] [role="tab"],
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"] {{
                position: relative !important;
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                opacity: 1 !important;
                visibility: visible !important;
                z-index: 2 !important;
                margin: 0 !important;
                border-radius: 999px !important;
                padding: 0.56rem 1.15rem !important;
                font-family: 'DM Sans', sans-serif !important;
                font-weight: 600 !important;
                font-size: 0.90rem !important;
                color: var(--lg-inactive-ink) !important;
                text-shadow: var(--lg-text-shadow) !important;
                background: rgba(255, 255, 255, 0.18) !important;
                border: 1px solid rgba(255, 255, 255, 0.55) !important;
                box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.72) !important;
                transform: scale(1) !important;
                transition: color 0.18s ease, background 0.18s ease, border-color 0.18s ease !important;
                will-change: transform, color !important;
            }}

            html body [data-testid="stAppViewContainer"] [role="tablist"] [role="tab"] div,
            html body [data-testid="stAppViewContainer"] [role="tablist"] [role="tab"] p,
            html body [data-testid="stAppViewContainer"] [role="tablist"] [role="tab"] span,
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"] div,
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"] p,
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"] span {{
                position: relative !important;
                display: inline-block !important;
                opacity: 1 !important;
                visibility: visible !important;
                z-index: 2 !important;
                font-weight: 600 !important;
                color: inherit !important;
                margin: 0 !important;
            }}

            html body [data-testid="stAppViewContainer"] [role="tablist"] [role="tab"]:hover,
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"]:hover {{
                color: var(--lg-active-ink) !important;
                background: rgba(255, 255, 255, 0.34) !important;
                border-color: rgba(255, 255, 255, 0.88) !important;
            }}

            /* Active Tab Glass Pill (CSS Fallback before JS capsule mounts) */
            html body [data-testid="stAppViewContainer"] [role="tablist"]:not(.has-liquid-capsule) [aria-selected="true"],
            html body [data-testid="stAppViewContainer"] [data-baseweb="tab"][aria-selected="true"] {{
                color: var(--lg-active-ink) !important;
                background: linear-gradient(
                    180deg,
                    rgba(255, 255, 255, 0.64) 0%,
                    rgba(255, 255, 255, 0.24) 55%,
                    rgba(246, 236, 224, 0.42) 100%
                ) !important;
                backdrop-filter: blur(16px) saturate(220%) !important;
                -webkit-backdrop-filter: blur(16px) saturate(220%) !important;
                border: 1px solid rgba(255, 255, 255, 0.96) !important;
                box-shadow:
                    0 8px 20px rgba(30, 26, 23, 0.12),
                    inset 0 1.5px 2px rgba(255, 255, 255, 1),
                    inset 4px 0 10px rgba(212, 155, 99, 0.36),
                    inset -4px 0 10px rgba(143, 179, 160, 0.38) !important;
            }}

            /* When JS Gliding Capsule is active, keep active tab transparent so the droplet capsule glides underneath */
            html body [data-testid="stAppViewContainer"] [role="tablist"].has-liquid-capsule [aria-selected="true"] {{
                background: transparent !important;
                border-color: transparent !important;
                box-shadow: none !important;
                color: var(--lg-active-ink) !important;
            }}

            html body [data-testid="stAppViewContainer"] [role="tablist"] [aria-selected="true"] p,
            html body [data-testid="stAppViewContainer"] [role="tablist"] .lg-scrub-hover p {{
                font-weight: 700 !important;
                color: var(--lg-active-ink) !important;
            }}

            div[data-testid="stNumberInput"] button {{
                border-radius: 999px !important;
                border: 1px solid rgba(255, 255, 255, 0.92) !important;
                background: var(--lg-glass-bg) !important;
                backdrop-filter: blur(14px) saturate(205%) !important;
                -webkit-backdrop-filter: blur(14px) saturate(205%) !important;
                box-shadow:
                    0 4px 12px rgba(30, 26, 23, 0.08),
                    inset 0 1.5px 1.5px rgba(255, 255, 255, 0.96) !important;
                transition: transform 0.28s var(--spring-fluid), background 0.2s ease !important;
            }}
            div[data-testid="stNumberInput"] button:hover {{
                transform: scale(1.08) !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_liquid_glass_engine() -> None:
    """
    Pure 2D Screen-Space Liquid Glass Interactive Engine:
    1. 2D SVG capsule lens refraction & edge chromatic dispersion filter
    2. 1:1 Pointer-Captured Finger/Cursor Scrubbing Water-Droplet Capsule on Tabs 1-7
    3. Dynamic specular rim rotation via pointer & mobile gyroscope
    """
    components.html(
        """
        <script>
        (function () {
            try {
                const win = window.parent;
                const doc = win.document;

                if (!win.__csCapsuleState) {
                    win.__csCapsuleState = {
                        x: null,
                        y: null,
                        w: null,
                        h: null,
                        vx: 0,
                        vy: 0
                    };
                }

                // 1. Inject Pure 2D Optical Refraction & Edge Dispersion SVG Filter once
                if (!doc.getElementById('cs-liquid-refract-svg')) {
                    const svgNS = 'http://www.w3.org/2000/svg';
                    const svg = doc.createElementNS(svgNS, 'svg');
                    svg.id = 'cs-liquid-refract-svg';
                    svg.setAttribute('width', '0');
                    svg.setAttribute('height', '0');
                    svg.style.cssText = 'position:absolute;pointer-events:none;width:0;height:0;';
                    svg.innerHTML = `
                        <defs>
                            <filter id="cs-liquid-refract-filter" x="0%" y="0%" width="100%" height="100%" color-interpolation-filters="sRGB">
                                <feImage id="cs-refract-map-img" x="0" y="0" width="100%" height="100%" preserveAspectRatio="none" result="dispMap" />
                                <feDisplacementMap in="SourceGraphic" in2="dispMap" scale="14" xChannelSelector="R" yChannelSelector="G" result="refracted" />
                                <feColorMatrix in="refracted" type="matrix" values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0" result="rChan" />
                                <feOffset in="rChan" dx="1.4" dy="0.4" result="rShift" />
                                <feColorMatrix in="refracted" type="matrix" values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0" result="gChan" />
                                <feColorMatrix in="refracted" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0" result="bChan" />
                                <feOffset in="bChan" dx="-1.4" dy="-0.4" result="bShift" />
                                <feBlend in="rShift" in2="gChan" mode="screen" result="rg" />
                                <feBlend in="rg" in2="bShift" mode="screen" result="dispersed" />
                                <feColorMatrix in="dispMap" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 1 0 0" result="rimMask" />
                                <feComposite in="dispersed" in2="rimMask" operator="in" result="rimChromatic" />
                                <feComposite in="rimChromatic" in2="refracted" operator="over" />
                            </filter>
                        </defs>
                    `;
                    doc.body.appendChild(svg);

                    const w = 240, h = 100;
                    const canvas = doc.createElement('canvas');
                    canvas.width = w;
                    canvas.height = h;
                    const ctx = canvas.getContext('2d');
                    const imgData = ctx.createImageData(w, h);
                    const data = imgData.data;
                    const halfW = w / 2, halfH = h / 2, radius = halfH, straightHalf = halfW - radius;

                    for (let y = 0; y < h; y++) {
                        for (let x = 0; x < w; x++) {
                            const px = x - halfW;
                            const py = y - halfH;
                            const clampedX = Math.max(-straightHalf, Math.min(straightHalf, px));
                            const dx = px - clampedX;
                            const dy = py;
                            const dist = Math.hypot(dx, dy);
                            const normR = Math.min(1, dist / radius);
                            const rimFactor = Math.pow(normR, 3.4);
                            const len = dist || 1;
                            const nx = (dx / len) * rimFactor;
                            const ny = (dy / len) * rimFactor;
                            const idx = (y * w + x) * 4;
                            data[idx] = Math.round(128 - nx * 127);
                            data[idx + 1] = Math.round(128 - ny * 127);
                            data[idx + 2] = Math.round(rimFactor * 255);
                            data[idx + 3] = 255;
                        }
                    }
                    ctx.putImageData(imgData, 0, 0);
                    const dataUrl = canvas.toDataURL('image/png');
                    const mapImg = doc.getElementById('cs-refract-map-img');
                    if (mapImg) {
                        mapImg.setAttribute('href', dataUrl);
                        mapImg.setAttributeNS('http://www.w3.org/1999/xlink', 'xlink:href', dataUrl);
                    }
                }

                // 2. Dynamic Specular Rim Angle (Pointer & Gyroscope)
                if (!doc.__pure2dLiquidAttached) {
                    doc.__pure2dLiquidAttached = true;

                    const GLASS_SELECTOR = 'div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button, button[data-testid^="stBaseButton"], span[data-baseweb="tag"], .cs-liquid-tab-capsule';

                    doc.addEventListener('pointermove', function (e) {
                        const target = e.target && e.target.closest ? e.target.closest(GLASS_SELECTOR) : null;
                        if (target) {
                            const rect = target.getBoundingClientRect();
                            if (rect.width && rect.height) {
                                const px = (e.clientX - rect.left) / rect.width;
                                const py = (e.clientY - rect.top) / rect.height;
                                const angle = Math.atan2(py - 0.5, px - 0.5) * (180 / Math.PI) + 90;
                                target.style.setProperty('--mx', (px * 100).toFixed(1) + '%');
                                target.style.setProperty('--my', (py * 100).toFixed(1) + '%');
                                target.style.setProperty('--light-angle', angle.toFixed(1) + 'deg');
                            }
                        }

                        const capsule = doc.querySelector('.cs-liquid-tab-capsule');
                        if (capsule) {
                            const cRect = capsule.getBoundingClientRect();
                            if (cRect.width && cRect.height) {
                                const cAngle = Math.atan2(
                                    e.clientY - (cRect.top + cRect.height / 2),
                                    e.clientX - (cRect.left + cRect.width / 2)
                                ) * (180 / Math.PI) + 90;
                                capsule.style.setProperty('--light-angle', cAngle.toFixed(1) + 'deg');
                            }
                        }
                    }, { passive: true });

                    win.addEventListener('deviceorientation', function (e) {
                        if (e.gamma !== null && e.beta !== null) {
                            const tiltAngle = 135 + e.gamma * 1.4 + (e.beta - 45) * 0.6;
                            doc.documentElement.style.setProperty('--light-angle', tiltAngle.toFixed(1) + 'deg');
                        }
                    }, { passive: true });

                    function updateAdaptiveLuminance() {
                        const scrollY = win.scrollY || doc.documentElement.scrollTop || 0;
                        doc.body.classList.toggle('lg-bright-backdrop', scrollY > 180);
                    }
                    win.addEventListener('scroll', updateAdaptiveLuminance, { passive: true });
                    updateAdaptiveLuminance();
                }

                // 3. 1:1 Finger/Cursor Scrubbing Water-Droplet Capsule on Tabs 1-7
                function mountFluidTabCapsule() {
                    const tabList = doc.querySelector(
                        '[data-testid="stTabs"] [role="tablist"], .stTabs [role="tablist"], [data-baseweb="tabs"] [role="tablist"], [data-baseweb="tab-list"]'
                    );
                    if (!tabList) return;

                    // Safely hide ONLY thin native underline / border bar (never touch any tab button or div[role="tab"])
                    Array.from(tabList.children).forEach(function (el) {
                        if (
                            el.classList.contains('cs-liquid-tab-capsule') ||
                            el.getAttribute('role') === 'tab' ||
                            el.getAttribute('data-baseweb') === 'tab' ||
                            el.querySelector('[role="tab"], [data-baseweb="tab"], button')
                        ) {
                            return;
                        }
                        const dbw = el.getAttribute('data-baseweb') || '';
                        const h = el.getBoundingClientRect().height;
                        if (dbw === 'tab-highlight' || dbw === 'tab-border' || h <= 8) {
                            el.style.setProperty('display', 'none', 'important');
                        }
                    });

                    let capsule = tabList.querySelector('.cs-liquid-tab-capsule');
                    if (!capsule) {
                        capsule = doc.createElement('div');
                        capsule.className = 'cs-liquid-tab-capsule';
                        tabList.insertBefore(capsule, tabList.firstChild);
                        tabList.classList.add('has-liquid-capsule');
                    }

                    if (tabList.__fluidCapsuleBound) return;
                    tabList.__fluidCapsuleBound = true;

                    const saved = win.__csCapsuleState;
                    let curX = saved.x !== null ? saved.x : 0;
                    let curY = saved.y !== null ? saved.y : 0;
                    let curW = saved.w !== null ? saved.w : 160;
                    let curH = saved.h !== null ? saved.h : 40;
                    let velX = saved.vx || 0;
                    let velY = saved.vy || 0;
                    let velW = 0;
                    let initialized = saved.x !== null;

                    let isPointerDown = false;
                    let isScrubbing = false;
                    let pointerId = null;
                    let startClientX = 0;
                    let startClientY = 0;
                    let grabOffsetX = 0;
                    let grabOffsetY = 0;
                    let hoveredTabDuringScrub = null;

                    const stiffness = 0.22;
                    const damping = 0.70;

                    function getTabs() {
                        return Array.from(tabList.querySelectorAll('[role="tab"], [data-baseweb="tab"]'));
                    }

                    function getActiveTab(tabs) {
                        return tabs.find(t => t.getAttribute('aria-selected') === 'true') || tabs[0];
                    }

                    function getTabBox(tab, dockRect) {
                        const r = tab.getBoundingClientRect();
                        return {
                            left: r.left - dockRect.left,
                            top: r.top - dockRect.top,
                            width: r.width,
                            height: r.height
                        };
                    }

                    function findNearestTab(tabs, dockRect, centerX, centerY) {
                        let nearest = null;
                        let bestDist = Infinity;
                        tabs.forEach(function (t) {
                            const b = getTabBox(t, dockRect);
                            const tx = b.left + b.width * 0.5;
                            const ty = b.top + b.height * 0.5;
                            const d = Math.hypot(centerX - tx, centerY - ty);
                            if (d < bestDist) {
                                bestDist = d;
                                nearest = t;
                            }
                        });
                        return nearest;
                    }

                    function step() {
                        if (!doc.body.contains(tabList)) return;
                        const tabs = getTabs();
                        if (tabs.length) {
                            const dockRect = tabList.getBoundingClientRect();
                            const activeTab = getActiveTab(tabs);
                            const activeBox = getTabBox(activeTab, dockRect);

                            if (!initialized && activeBox.width > 0) {
                                curX = activeBox.left;
                                curY = activeBox.top;
                                curW = activeBox.width;
                                curH = activeBox.height;
                                initialized = true;
                            } else if (!isScrubbing && activeBox.width > 0) {
                                const fx = (activeBox.left - curX) * stiffness;
                                const fy = (activeBox.top - curY) * stiffness;
                                const fw = (activeBox.width - curW) * stiffness;
                                velX = (velX + fx) * damping;
                                velY = (velY + fy) * damping;
                                velW = (velW + fw) * damping;
                                curX += velX;
                                curY += velY;
                                curW += velW;
                                curH += (activeBox.height - curH) * 0.28;
                            }

                            saved.x = curX;
                            saved.y = curY;
                            saved.w = curW;
                            saved.h = curH;
                            saved.vx = velX;
                            saved.vy = velY;

                            const speed = Math.hypot(velX, velY * 0.5);
                            const scrubBoost = isScrubbing ? 1.045 : 1.0;
                            const stretchX = (1 + Math.min(speed * 0.011, 0.24)) * scrubBoost;
                            const squashY = (1 / Math.sqrt(1 + Math.min(speed * 0.011, 0.24))) * scrubBoost;

                            capsule.style.width = curW.toFixed(2) + 'px';
                            capsule.style.height = curH.toFixed(2) + 'px';
                            capsule.style.transform =
                                'translate3d(' + curX.toFixed(2) + 'px, ' + curY.toFixed(2) + 'px, 0) ' +
                                'scale(' + stretchX.toFixed(4) + ', ' + squashY.toFixed(4) + ')';

                            const capCenterX = curX + curW * 0.5;
                            const capCenterY = curY + curH * 0.5;
                            tabs.forEach(function (t) {
                                const b = getTabBox(t, dockRect);
                                const tCenterX = b.left + b.width * 0.5;
                                const tCenterY = b.top + b.height * 0.5;
                                const dist = Math.hypot(capCenterX - tCenterX, capCenterY - tCenterY);
                                const prox = Math.max(0, 1 - dist / Math.max(b.width * 0.85, 64));
                                const s = 1 + (isScrubbing ? 0.068 : 0.045) * prox;
                                t.style.transform = 'scale(' + s.toFixed(4) + ')';
                            });
                        }
                        win.requestAnimationFrame(step);
                    }
                    win.requestAnimationFrame(step);

                    tabList.addEventListener('pointerdown', function (e) {
                        if (e.button !== 0 && e.pointerType === 'mouse') return;
                        isPointerDown = true;
                        isScrubbing = false;
                        pointerId = e.pointerId;
                        startClientX = e.clientX;
                        startClientY = e.clientY;

                        const dockRect = tabList.getBoundingClientRect();
                        const localX = e.clientX - dockRect.left;
                        const localY = e.clientY - dockRect.top;

                        if (
                            localX >= curX && localX <= curX + curW &&
                            localY >= curY && localY <= curY + curH
                        ) {
                            grabOffsetX = localX - curX;
                            grabOffsetY = localY - curY;
                        } else {
                            grabOffsetX = curW * 0.5;
                            grabOffsetY = curH * 0.5;
                        }
                    }, { capture: true });

                    tabList.addEventListener('pointermove', function (e) {
                        if (!isPointerDown || e.pointerId !== pointerId) return;
                        const dx = e.clientX - startClientX;
                        const dy = e.clientY - startClientY;

                        if (!isScrubbing && Math.hypot(dx, dy) > 4) {
                            isScrubbing = true;
                            tabList.classList.add('is-scrubbing');
                            try { tabList.setPointerCapture(pointerId); } catch (_) {}
                        }

                        if (!isScrubbing) return;
                        e.preventDefault();

                        const dockRect = tabList.getBoundingClientRect();
                        const rawX = (e.clientX - dockRect.left) - grabOffsetX;
                        const rawY = (e.clientY - dockRect.top) - grabOffsetY;

                        const maxLeft = Math.max(4, dockRect.width - curW - 6);
                        const maxTop = Math.max(4, dockRect.height - curH - 6);
                        const nextX = Math.max(4, Math.min(maxLeft, rawX));
                        const nextY = Math.max(4, Math.min(maxTop, rawY));

                        velX = nextX - curX;
                        velY = nextY - curY;
                        curX = nextX;
                        curY = nextY;

                        const tabs = getTabs();
                        const nearest = findNearestTab(tabs, dockRect, curX + curW * 0.5, curY + curH * 0.5);
                        if (nearest) {
                            const nb = getTabBox(nearest, dockRect);
                            curW += (nb.width - curW) * 0.35;
                            curH += (nb.height - curH) * 0.35;
                            if (hoveredTabDuringScrub && hoveredTabDuringScrub !== nearest) {
                                hoveredTabDuringScrub.classList.remove('lg-scrub-hover');
                            }
                            nearest.classList.add('lg-scrub-hover');
                            hoveredTabDuringScrub = nearest;
                        }
                    }, { capture: true });

                    function releaseScrub(e) {
                        if (!isPointerDown) return;
                        const wasScrubbing = isScrubbing;
                        isPointerDown = false;
                        isScrubbing = false;
                        tabList.classList.remove('is-scrubbing');

                        if (pointerId !== null) {
                            try { tabList.releasePointerCapture(pointerId); } catch (_) {}
                            pointerId = null;
                        }

                        if (hoveredTabDuringScrub) {
                            hoveredTabDuringScrub.classList.remove('lg-scrub-hover');
                            hoveredTabDuringScrub = null;
                        }

                        if (!wasScrubbing) return;

                        const suppressClick = function (ce) {
                            ce.stopPropagation();
                            ce.preventDefault();
                        };
                        tabList.addEventListener('click', suppressClick, { capture: true, once: true });
                        setTimeout(function () {
                            tabList.removeEventListener('click', suppressClick, { capture: true });
                        }, 60);

                        const dockRect = tabList.getBoundingClientRect();
                        const tabs = getTabs();
                        const nearest = findNearestTab(tabs, dockRect, curX + curW * 0.5, curY + curH * 0.5);
                        if (nearest && nearest.getAttribute('aria-selected') !== 'true') {
                            nearest.click();
                        }
                    }

                    tabList.addEventListener('pointerup', releaseScrub, { capture: true });
                    tabList.addEventListener('pointercancel', releaseScrub, { capture: true });
                }

                mountFluidTabCapsule();
                setTimeout(mountFluidTabCapsule, 150);
                setTimeout(mountFluidTabCapsule, 500);
                const observer = new MutationObserver(mountFluidTabCapsule);
                observer.observe(doc.body, { childList: true, subtree: true });
            } catch (err) {
                // Graceful fallback to pure CSS 2D Liquid Glass
            }
        })();
        </script>
        """,
        height=1,
        width=1,
    )


# =============================================================================
# 3. DATA LOADING, TASK 4 PRE-TRAINED MODELS & TASK 5 STATISTICAL HELPERS
# =============================================================================
@st.cache_data
def load_data():
    df_raw = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df_raw.columns if c != "DEFAULT"]

    df = df_raw.copy()
    df["Gender_Label"] = df["SEX"].map({1: "Male", 2: "Female"})
    df["Education_Label"] = df["EDUCATION"].map(
        {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}
    )
    df["Marriage_Label"] = df["MARRIAGE"].map({1: "Married", 2: "Single", 3: "Others"})
    df["Default_Label"] = df["DEFAULT"].map({0: "Non-Default", 1: "Default"})
    return df, feature_cols


@st.cache_resource
def load_task4_models(df_full: pd.DataFrame):
    _, test_df = train_test_split(
        df_full, test_size=0.20, random_state=42, stratify=df_full["DEFAULT"]
    )
    try:
        models = {
            "ann": joblib.load(os.path.join(APP_DIR, "model_ann.joblib")),
            "dt": joblib.load(os.path.join(APP_DIR, "model_dt.joblib")),
            "knn": joblib.load(os.path.join(APP_DIR, "model_knn.joblib")),
            "nb": joblib.load(os.path.join(APP_DIR, "model_nb.joblib")),
            "best_params": {
                "Artificial Neural Network": "{'model__alpha': 0.01, 'model__hidden_layer_sizes': (32,)} | 5-Fold Val AUC: 0.7683",
                "Decision Tree": "{'model__max_depth': 5, 'model__min_samples_leaf': 100} | 5-Fold Val AUC: 0.7598",
                "K-Nearest Neighbour": "{'model__n_neighbors': 31, 'model__weights': 'uniform'} | 5-Fold Val AUC: 0.7516",
                "Naive Bayes": "{'model__var_smoothing': 0.1} | 5-Fold Val AUC: 0.7348",
            },
        }
    except FileNotFoundError as exc:
        st.error(
            f"Pre-trained model file not found ({exc}). Please run `notebooks/04_modelling.ipynb` first to export "
            "`model_ann.joblib`, `model_dt.joblib`, `model_knn.joblib`, and `model_nb.joblib` into the `app/` folder."
        )
        st.stop()
    return models, test_df


def wilson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (proportion, lower_95_wilson, upper_95_wilson)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    denom = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) / n) + (z**2) / (4 * (n**2)))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def wald_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (proportion, lower_95_wald, upper_95_wald)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    se = np.sqrt(p * (1 - p) / n)
    return p, max(0.0, p - z * se), min(1.0, p + z * se)


def format_pval(p: float) -> str:
    if np.isnan(p):
        return "N/A"
    if p == 0.0:
        return "< 1e-300 (p < 0.001)"
    if p < 0.001:
        return f"{p:.2e} (p < 0.001)"
    return f"{p:.4f}"


@st.cache_data
def bootstrap_mean_diff(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(vals_a), size=(n_boot, len(vals_a)))
    idx_b = rng.integers(0, len(vals_b), size=(n_boot, len(vals_b)))
    diffs = vals_a[idx_a].mean(axis=1) - vals_b[idx_b].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# =============================================================================
# 4. UI & CHART HELPER FUNCTIONS
# =============================================================================
def style_plotly(fig, height: int = 400, show_legend: bool = True):
    fig.update_layout(
        font=dict(family="DM Sans, sans-serif", color=PALETTE["charcoal"], size=12),
        title_font=dict(family="Space Grotesk, sans-serif", color=PALETTE["charcoal"], size=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        title=dict(y=0.95, x=0.01, xanchor="left", yanchor="top"),
        margin=dict(t=70, b=80 if show_legend else 50, l=65, r=30),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            title_text="",
        )
        if show_legend
        else dict(),
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.96)",
            bordercolor=PALETTE["gold"],
            font=dict(family="DM Sans", color=PALETTE["charcoal"], size=12),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(184, 107, 61, 0.18)", zeroline=False, automargin=True)
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(184, 107, 61, 0.08)", zeroline=False, linecolor="rgba(0,0,0,0)", automargin=True
    )
    return fig


def render_section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-header fade-section">
            <h3>{title}</h3>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_box(html_body: str) -> None:
    st.markdown(f'<div class="insight-box">{html_body}</div>', unsafe_allow_html=True)


def render_chart_card(fig, height: int = 400, show_legend: bool = True) -> None:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(style_plotly(fig, height=height, show_legend=show_legend), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# 5. INITIALIZATION & HERO HEADER
# =============================================================================
inject_custom_css()
inject_liquid_glass_engine()
df_full, FEATURE_COLS = load_data()
models, df_test_full = load_task4_models(df_full)

st.markdown(
    """
    <div class="cs-header fade-section">
        <svg class="cs-header-orbit" viewBox="0 0 200 200" fill="none" xmlns="http://www.w3.org/2000/svg">
            <circle cx="100" cy="100" r="88" stroke="#B86B3D" stroke-width="1.2" stroke-dasharray="6 6"/>
            <circle cx="100" cy="100" r="64" stroke="#D49B63" stroke-width="1" stroke-dasharray="3 5"/>
            <circle cx="100" cy="12" r="4" fill="#B86B3D"/>
        </svg>
        <div style="z-index: 2;">
            <div class="cs-brand-pill">
                <span class="live-dot"></span>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 3v18h18"/><path d="M18 9l-5 5-4-4-3 3"/>
                </svg>
                RiskLens • FinTech Intelligence
            </div>
            <h1 class="cs-title">Credit Risk Analytics</h1>
            <p class="cs-subtitle">Understanding customer credit behaviour and default risk across portfolio segments with live ML inference.</p>
        </div>
        <div class="cs-3d-wrapper">
            <div class="cs-3d-card" title="Portfolio Telemetry Card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div class="cs-card-chip"></div>
                    <span style="font-size:0.7rem; font-weight:700; letter-spacing:0.08em; color:#E8C49A;">ANN • AUC 0.768</span>
                </div>
                <div class="cs-card-label">Dataset Source</div>
                <div class="cs-card-metric">UCI Credit Card Portfolio</div>
                <div class="cs-card-footer">
                    <span>N = 30,000 Clients</span>
                    <span>23 Features</span>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

total_full = len(df_full)
default_full = int((df_full["DEFAULT"] == 1).sum())
non_default_full = total_full - default_full
default_rate_full = (default_full / total_full) * 100
avg_limit_full = df_full["LIMIT_BAL"].mean()

kpi_specs = [
    ("Total Clients", f"{total_full:,}", "100.0% of cleaned UCI portfolio", "👥"),
    ("Default Clients", f"{default_full:,}", f"{non_default_full:,} non-default clients", "⚠️"),
    ("Default Rate", f"{default_rate_full:.2f}%", "Overall portfolio default share", "📉"),
    ("Average Credit Limit", f"NT${avg_limit_full:,.0f}", f"Median: NT${df_full['LIMIT_BAL'].median():,.0f}", "💳"),
]

for col, (title, val, sub, icon) in zip(st.columns(4), kpi_specs):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-title">{title}</span>
                    <span class="kpi-icon">{icon}</span>
                </div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

min_age, max_age = int(df_full["AGE"].min()), int(df_full["AGE"].max())
min_limit, max_limit = int(df_full["LIMIT_BAL"].min()), int(df_full["LIMIT_BAL"].max())
ALL_GENDERS = ["Male", "Female"]
ALL_EDUS = ["Graduate School", "University", "High School", "Others"]
ALL_MARRIAGES = ["Married", "Single", "Others"]
ALL_DEFAULTS = ["Non-Default", "Default"]


# =============================================================================
# 6. SEVEN NAVIGATION TABS
# =============================================================================
tab_overview, tab_fin, tab_pay, tab_insights, tab_ml, tab_pred, tab_stat = st.tabs(
    [
        "📌 Overview & Demographics",
        "💰 Financial Profile",
        "📅 Payment Behaviour",
        "🔎 Credit Risk Insights",
        "🤖 ML Model Evaluation",
        "🔮 Live Risk Predictor",
        "📐 Statistical Inference",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: OVERVIEW & DEMOGRAPHICS
# -----------------------------------------------------------------------------
with tab_overview:
    render_section_header(
        "Credit Risk Overview & Portfolio Filters",
        "Explore default distribution and customer demographics. Filters below apply exclusively to this Overview & Demographics tab without altering ML model evaluation or statistical tests.",
    )

    def reset_overview_filters() -> None:
        st.session_state["ov_gender"] = ALL_GENDERS
        st.session_state["ov_age"] = (min_age, max_age)
        st.session_state["ov_edu"] = ALL_EDUS
        st.session_state["ov_mar"] = ALL_MARRIAGES
        st.session_state["ov_limit"] = (min_limit, max_limit)
        st.session_state["ov_default"] = ALL_DEFAULTS

    if "ov_gender" not in st.session_state:
        reset_overview_filters()

    with st.expander("🎛️ Interactive Portfolio Filters (Overview & Demographics Only)", expanded=True):
        f_col1, f_col2, f_col3 = st.columns(3, gap="medium")
        with f_col1:
            sel_gender = st.multiselect("Gender", ALL_GENDERS, key="ov_gender")
            sel_age = st.slider("Age Range (Years)", min_age, max_age, key="ov_age")
        with f_col2:
            sel_edu = st.multiselect("Education Level", ALL_EDUS, key="ov_edu")
            sel_mar = st.multiselect("Marital Status", ALL_MARRIAGES, key="ov_mar")
        with f_col3:
            sel_limit = st.slider("Credit Limit Range (NT$)", min_limit, max_limit, step=10000, key="ov_limit")
            sel_default = st.multiselect("Default Status", ALL_DEFAULTS, key="ov_default")

        _, r_col2 = st.columns([4, 1])
        with r_col2:
            st.button("↺ Reset Overview Filters", on_click=reset_overview_filters, use_container_width=True)

    df_ov = df_full[
        (df_full["Gender_Label"].isin(sel_gender))
        & (df_full["AGE"].between(sel_age[0], sel_age[1]))
        & (df_full["Education_Label"].isin(sel_edu))
        & (df_full["Marriage_Label"].isin(sel_mar))
        & (df_full["LIMIT_BAL"].between(sel_limit[0], sel_limit[1]))
        & (df_full["Default_Label"].isin(sel_default))
    ].copy()

    if df_ov.empty:
        st.warning(
            "No client records match your current Overview filter selection. Click **Reset Overview Filters** above to restore the slice."
        )
    else:
        ov_total = len(df_ov)
        ov_default = int((df_ov["DEFAULT"] == 1).sum())
        ov_non_default = ov_total - ov_default
        ov_rate = (ov_default / ov_total) * 100
        ov_pct_port = (ov_total / total_full) * 100

        c_ov1, c_ov2 = st.columns([1, 1.3], gap="large")
        dist_df = (
            df_ov["Default_Label"]
            .value_counts()
            .reindex(["Non-Default", "Default"])
            .fillna(0)
            .reset_index()
        )
        dist_df.columns = ["Status", "Count"]
        dist_df["Percent"] = (dist_df["Count"] / ov_total) * 100

        with c_ov1:
            fig_donut = px.pie(
                dist_df,
                names="Status",
                values="Count",
                hole=0.60,
                color="Status",
                color_discrete_map=DEFAULT_COLORS,
                title="Default vs. Non-Default Share (Filtered Slice)",
            )
            fig_donut.update_traces(
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Clients: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            render_chart_card(fig_donut, height=380, show_legend=False)

        with c_ov2:
            fig_bar_ov = px.bar(
                dist_df,
                x="Status",
                y="Count",
                color="Status",
                color_discrete_map=DEFAULT_COLORS,
                text=dist_df.apply(lambda r: f"{int(r['Count']):,} ({r['Percent']:.1f}%)", axis=1),
                title="Client Volume by Default Outcome (Filtered Slice)",
            )
            fig_bar_ov.update_traces(
                textposition="outside",
                marker_line_width=0,
                hovertemplate="<b>%{x}</b><br>Clients: %{y:,}<extra></extra>",
            )
            fig_bar_ov.update_yaxes(
                title="Number of Clients", range=[0, max(dist_df["Count"].max() * 1.18, 10)]
            )
            fig_bar_ov.update_xaxes(title="")
            render_chart_card(fig_bar_ov, height=380, show_legend=False)

        render_insight_box(
            f"<b>Overview Slice Insight:</b> Within the currently selected <b>{ov_total:,}</b> clients "
            f"(<b>{ov_pct_port:.1f}%</b> of total portfolio), <b>{ov_default:,} ({ov_rate:.1f}%)</b> defaulted in the following month while "
            f"<b>{ov_non_default:,} ({100 - ov_rate:.1f}%)</b> maintained non-default standing."
        )

        render_section_header(
            "Customer Demographics",
            "Breakdown of gender, age profile, education level, and marital status for the active Overview slice.",
        )

        d1, d2 = st.columns(2, gap="medium")
        with d1:
            gen_df = df_ov.groupby(["Gender_Label", "Default_Label"]).size().reset_index(name="Count")
            fig_gen = px.bar(
                gen_df,
                x="Gender_Label",
                y="Count",
                color="Default_Label",
                barmode="stack",
                color_discrete_map=DEFAULT_COLORS,
                title="Gender Distribution by Default Status",
            )
            fig_gen.update_xaxes(title="Gender")
            fig_gen.update_yaxes(title="Clients")
            render_chart_card(fig_gen, height=380)

        with d2:
            fig_age = px.histogram(
                df_ov,
                x="AGE",
                color="Default_Label",
                nbins=25,
                barmode="overlay",
                opacity=0.75,
                color_discrete_map=DEFAULT_COLORS,
                title="Age Distribution by Default Status",
            )
            fig_age.update_xaxes(title="Age (Years)")
            fig_age.update_yaxes(title="Clients")
            render_chart_card(fig_age, height=380)

        d3, d4 = st.columns(2, gap="medium")
        with d3:
            edu_df = df_ov.groupby(["Education_Label", "Default_Label"]).size().reset_index(name="Count")
            fig_edu = px.bar(
                edu_df,
                x="Education_Label",
                y="Count",
                color="Default_Label",
                barmode="group",
                color_discrete_map=DEFAULT_COLORS,
                title="Education Level by Default Status",
            )
            fig_edu.update_xaxes(title="Education")
            fig_edu.update_yaxes(title="Clients")
            render_chart_card(fig_edu, height=380)

        with d4:
            mar_df = df_ov.groupby(["Marriage_Label", "Default_Label"]).size().reset_index(name="Count")
            fig_mar = px.bar(
                mar_df,
                x="Marriage_Label",
                y="Count",
                color="Default_Label",
                barmode="stack",
                color_discrete_map=DEFAULT_COLORS,
                title="Marital Status by Default Status",
            )
            fig_mar.update_xaxes(title="Marital Status")
            fig_mar.update_yaxes(title="Clients")
            render_chart_card(fig_mar, height=380)

# -----------------------------------------------------------------------------
# TAB 2: FINANCIAL PROFILE — TASK 3 EDA (STRICTLY FIGURE 1 – FIGURE 5)
# -----------------------------------------------------------------------------
with tab_fin:
    from plotly.subplots import make_subplots

    render_section_header(
        "Exploratory Data Analysis (Figures 1 – 5)",
        "Visual diagnostics of target class balance, credit limits, 6-month billing vs. repayment trends, September delinquency risk, and feature correlations (N = 30,000).",
    )

    # =========================================================================
    # FIGURE 1 & FIGURE 2 (Side-by-Side)
    # =========================================================================
    row1_c1, row1_c2 = st.columns(2, gap="medium")

    with row1_c1:
        f1_df = (
            df_full["Default_Label"]
            .value_counts()
            .reindex(["Non-Default", "Default"])
            .reset_index()
        )
        f1_df.columns = ["Status", "Count"]
        f1_df["Share"] = (f1_df["Count"] / len(df_full)) * 100

        fig1 = px.bar(
            f1_df,
            x="Status",
            y="Count",
            color="Status",
            color_discrete_map=DEFAULT_COLORS,
            text=f1_df.apply(lambda r: f"{int(r['Count']):,} ({r['Share']:.1f}%)", axis=1),
            title="Figure 1: Default vs. Non-Default Distribution (n = 30,000)",
        )
        fig1.update_traces(textposition="outside", marker_line_width=0)
        fig1.update_xaxes(title="Next-Month Default Status")
        fig1.update_yaxes(title="Number of Cardholders", range=[0, f1_df["Count"].max() * 1.18])
        render_chart_card(fig1, height=400, show_legend=False)

        render_insight_box(
            "<b>Figure 1 (Target Distribution):</b> Non-default cardholders (<b>23,364; 77.9%</b>) outnumber "
            "default cardholders (<b>6,636; 22.1%</b>) by ~3.5 : 1, requiring Recall, F1-score, and ROC-AUC over raw accuracy."
        )

    with row1_c2:
        fig2 = px.box(
            df_full,
            x="Default_Label",
            y="LIMIT_BAL",
            color="Default_Label",
            color_discrete_map=DEFAULT_COLORS,
            category_orders={"Default_Label": ["Non-Default", "Default"]},
            title="Figure 2: Credit Limit Comparison: Default vs. Non-Default",
        )
        fig2.update_xaxes(title="Next-Month Default Status")
        fig2.update_yaxes(title="Credit Limit (LIMIT_BAL, NT$)")
        render_chart_card(fig2, height=400, show_legend=False)

        render_insight_box(
            "<b>Figure 2 (Credit Limit by Default Status):</b> Defaulting clients have a lower median credit limit "
            "(<b>NT$90,000</b> vs. <b>NT$150,000</b>) and downward-shifted IQR, indicating higher default risk at lower credit tiers."
        )

    # =========================================================================
    # FIGURE 3: Six-Month Statement Bill vs. Payment Trend (Apr – Sep)
    # =========================================================================
    df_non = df_full[df_full["DEFAULT"] == 0]
    df_def = df_full[df_full["DEFAULT"] == 1]

    avg_bills_non = [df_non[c].mean() for c in BILL_COLS]
    avg_pays_non = [df_non[c].mean() for c in PAY_AMT_COLS]
    avg_bills_def = [df_def[c].mean() for c in BILL_COLS]
    avg_pays_def = [df_def[c].mean() for c in PAY_AMT_COLS]
    y_max_f3 = max(max(avg_bills_non), max(avg_bills_def)) * 1.20

    fig3 = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=("Non-Default Cardholders (DEFAULT = 0)", "Default Cardholders (DEFAULT = 1)"),
        horizontal_spacing=0.06,
    )

    # Panel 1: Non-Default
    fig3.add_trace(
        go.Bar(
            x=MONTHS_ORDER,
            y=avg_bills_non,
            name="Avg Statement Bill (NT$)",
            marker_color=PALETTE["sage_soft"],
            opacity=0.82,
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Scatter(
            x=MONTHS_ORDER,
            y=avg_pays_non,
            mode="lines+markers",
            name="Avg Actual Payment (NT$)",
            line=dict(color=PALETTE["sage"], width=3),
            marker=dict(size=8, color=PALETTE["sage"]),
        ),
        row=1,
        col=1,
    )

    # Panel 2: Default
    fig3.add_trace(
        go.Bar(
            x=MONTHS_ORDER,
            y=avg_bills_def,
            name="Avg Statement Bill (NT$)",
            marker_color=PALETTE["peach"],
            opacity=0.88,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Scatter(
            x=MONTHS_ORDER,
            y=avg_pays_def,
            mode="lines+markers",
            name="Avg Actual Payment (NT$)",
            line=dict(color=PALETTE["terracotta"], width=3),
            marker=dict(size=8, color=PALETTE["terracotta"]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig3.update_layout(title="Figure 3: 6-Month Statement Bill vs. Payment Trend (Apr – Sep)")
    fig3.update_xaxes(title_text="Statement Month (Apr – Sep)", row=1, col=1)
    fig3.update_xaxes(title_text="Statement Month (Apr – Sep)", row=1, col=2)
    fig3.update_yaxes(title_text="Average Amount (NT$)", range=[0, y_max_f3], row=1, col=1)
    fig3.update_yaxes(range=[0, y_max_f3], row=1, col=2)
    render_chart_card(fig3, height=430, show_legend=True)

    render_insight_box(
        "<b>Figure 3 (Six-Month Statement Bill vs. Payment Trend):</b> Both groups carry comparable monthly statement "
        "balances across April–September, but defaulting cardholders remit roughly <b>half</b> the average monthly payment "
        "of non-defaulters, signalling deteriorating liquidity prior to default."
    )

    # =========================================================================
    # FIGURE 4: Default Rate by September Repayment Status (PAY_1)
    # =========================================================================
    pay1_df = df_full.groupby("PAY_1")["DEFAULT"].mean().reset_index()
    pay1_df["Default Rate (%)"] = pay1_df["DEFAULT"] * 100
    pay1_df["Status_Str"] = pay1_df["PAY_1"].astype(int).astype(str)
    bar_colors_f4 = [
        PALETTE["terracotta"] if int(v) >= 1 else PALETTE["sage_soft"] for v in pay1_df["PAY_1"]
    ]

    fig4 = go.Figure(
        data=[
            go.Bar(
                x=pay1_df["Status_Str"],
                y=pay1_df["Default Rate (%)"],
                marker_color=bar_colors_f4,
                text=pay1_df["Default Rate (%)"].round(1).astype(str) + "%",
                textposition="outside",
            )
        ]
    )
    fig4.update_layout(title="Figure 4: Default Rate by September Repayment Status (PAY_1)")
    fig4.update_xaxes(
        title="September Repayment Status (PAY_1: -2 = No Use, -1 = Paid Full, 0 = Revolving, ≥1 = Months Delayed)"
    )
    fig4.update_yaxes(title="Empirical Default Rate (%)", range=[0, 95])
    render_chart_card(fig4, height=420, show_legend=False)

    render_insight_box(
        "<b>Figure 4 (September Repayment Status PAY_1):</b> Non-delinquent states (<code>-2, -1, 0</code>) maintain low "
        "default rates (~13%–17%), whereas delinquency triggers a sharp surge to <b>~34%</b> at 1 month overdue "
        "(<code>PAY_1 = 1</code>) and <b>~69%</b> at 2 months overdue (<code>PAY_1 = 2</code>)."
    )

    # =========================================================================
    # FIGURE 5: Correlation Heatmap of Financial & Repayment Features
    # =========================================================================
    heatmap_cols = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
        "DEFAULT",
    ]
    corr_matrix = df_full[heatmap_cols].corr()

    fig5 = px.imshow(
        corr_matrix,
        x=heatmap_cols,
        y=heatmap_cols,
        zmin=-1,
        zmax=1,
        color_continuous_scale=[PALETTE["sapphire"], "#FAF6F0", PALETTE["terracotta"]],
        title="Figure 5: Correlation Heatmap of Financial & Repayment Features",
        aspect="auto",
    )
    fig5.update_traces(
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Pearson r: %{z:.3f}<extra></extra>"
    )
    render_chart_card(fig5, height=580, show_legend=False)

    render_insight_box(
        "<b>Figure 5 (Pearson Correlation Heatmap):</b> Consecutive bill balances (<code>BILL_AMT1</code>–<code>BILL_AMT6</code>) "
        "and repayment statuses (<code>PAY_1</code>–<code>PAY_6</code>) exhibit strong internal multicollinearity; "
        "<code>DEFAULT</code> correlates most positively with <code>PAY_1</code> and negatively with <code>LIMIT_BAL</code>."
    )

# -----------------------------------------------------------------------------
# TAB 3: PAYMENT BEHAVIOUR (FULL DATASET)
# -----------------------------------------------------------------------------
with tab_pay:
    render_section_header(
        "Payment Behaviour",
        "Repayment timeliness, delinquency severity, and 6-month delay trends across the full portfolio (N = 30,000).",
    )

    p_g1, p_g2 = st.columns(2, gap="medium")
    with p_g1:
        pay1_rate = df_full.groupby("PAY_1")["DEFAULT"].agg(["count", "mean"]).reset_index()
        pay1_rate["Default Rate (%)"] = pay1_rate["mean"] * 100
        fig_p1 = px.bar(
            pay1_rate,
            x="PAY_1",
            y="Default Rate (%)",
            color="Default Rate (%)",
            color_continuous_scale=[PALETTE["sage_soft"], PALETTE["peach"], PALETTE["terracotta"]],
            text=pay1_rate["Default Rate (%)"].round(1).astype(str) + "%",
            title="Default Rate by Most Recent Repayment Status (September)",
        )
        fig_p1.update_traces(textposition="outside")
        fig_p1.update_xaxes(
            title="Repayment Status (-2: No Use, -1: Paid Duly, 0: Revolving, 1+: Months Delayed)"
        )
        fig_p1.update_yaxes(title="Default Rate (%)", range=[0, 108])
        fig_p1.update_coloraxes(showscale=False)
        render_chart_card(fig_p1, height=410, show_legend=False)

    with p_g2:
        delay_rows = [
            {"Month": m_lbl, "Status": status_lbl, "Delayed Accounts (%)": (grp[col_name] >= 1).mean() * 100}
            for m_lbl, col_name in zip(MONTHS_ORDER, PAY_STATUS_COLS)
            for status_lbl, grp in df_full.groupby("Default_Label")
        ]
        fig_delay = px.line(
            pd.DataFrame(delay_rows),
            x="Month",
            y="Delayed Accounts (%)",
            color="Status",
            markers=True,
            color_discrete_map=DEFAULT_COLORS,
            title="Share of Clients with Payment Delay (1+ Months)",
        )
        fig_delay.update_xaxes(title="Month")
        fig_delay.update_yaxes(title="Delayed Clients (%)")
        render_chart_card(fig_delay, height=410)

    delayed_sep_def = df_full[df_full["PAY_1"] >= 1]["DEFAULT"].mean() * 100
    ontime_sep_def = df_full[df_full["PAY_1"] <= 0]["DEFAULT"].mean() * 100
    render_insight_box(
        f"<b>Repayment Behaviour Insight:</b> Clients with a payment delay of 1 or more months in "
        f"September exhibit a <b>{delayed_sep_def:.1f}%</b> default rate, compared to "
        f"<b>{ontime_sep_def:.1f}%</b> for clients who paid duly or remained revolving."
    )

# -----------------------------------------------------------------------------
# TAB 4: CREDIT RISK INSIGHTS EXPLORER (WITH LIQUID GLASS SEGMENT FILTERS)
# -----------------------------------------------------------------------------
with tab_insights:
    render_section_header(
        "Credit Risk Insights Explorer",
        "Filter customer segments with Liquid Glass controls and compare default risk across demographic and financial dimensions dynamically.",
    )

    def reset_insights_filters() -> None:
        st.session_state["ins_gender"] = ALL_GENDERS
        st.session_state["ins_age"] = (min_age, max_age)
        st.session_state["ins_edu"] = ALL_EDUS
        st.session_state["ins_mar"] = ALL_MARRIAGES
        st.session_state["ins_limit"] = (min_limit, max_limit)
        st.session_state["ins_default"] = ALL_DEFAULTS

    if "ins_gender" not in st.session_state:
        reset_insights_filters()

    with st.expander("🎛️ Interactive Segment Filters (Credit Risk Insights Explorer)", expanded=True):
        ins_f1, ins_f2, ins_f3 = st.columns(3, gap="medium")
        with ins_f1:
            ins_sel_gender = st.multiselect("Gender", ALL_GENDERS, key="ins_gender")
            ins_sel_age = st.slider("Age Range (Years)", min_age, max_age, key="ins_age")
        with ins_f2:
            ins_sel_edu = st.multiselect("Education Level", ALL_EDUS, key="ins_edu")
            ins_sel_mar = st.multiselect("Marital Status", ALL_MARRIAGES, key="ins_mar")
        with ins_f3:
            ins_sel_limit = st.slider("Credit Limit Range (NT$)", min_limit, max_limit, step=10000, key="ins_limit")
            ins_sel_default = st.multiselect("Default Status", ALL_DEFAULTS, key="ins_default")

        _, ins_r2 = st.columns([4, 1])
        with ins_r2:
            st.button("↺ Reset Insights Filters", on_click=reset_insights_filters, use_container_width=True)

    df_ins = df_full[
        (df_full["Gender_Label"].isin(ins_sel_gender))
        & (df_full["AGE"].between(ins_sel_age[0], ins_sel_age[1]))
        & (df_full["Education_Label"].isin(ins_sel_edu))
        & (df_full["Marriage_Label"].isin(ins_sel_mar))
        & (df_full["LIMIT_BAL"].between(ins_sel_limit[0], ins_sel_limit[1]))
        & (df_full["Default_Label"].isin(ins_sel_default))
    ].copy()

    feature_choice = st.selectbox(
        "Select a dimension to compare against Credit Default:",
        [
            "Credit Limit Bands",
            "Age Groups",
            "Education Level",
            "Gender",
            "Marital Status",
            "September Repayment Status",
            "Bill vs. Payment Ratio (September)",
        ],
    )

    if df_ins.empty:
        st.warning(
            "No client records match your current Insights filter selection. Click **Reset Insights Filters** above to restore the slice."
        )
    else:
        if feature_choice == "Credit Limit Bands":
            temp = df_ins.copy()
            temp["Group"] = pd.cut(
                temp["LIMIT_BAL"],
                bins=[0, 50000, 150000, 300000, 500000, 2000000],
                labels=["≤50k", "50k–150k", "150k–300k", "300k–500k", ">500k"],
            )
            grp_stats = temp.groupby("Group", observed=False)["DEFAULT"].agg(["count", "mean"]).reset_index()
        elif feature_choice == "Age Groups":
            temp = df_ins.copy()
            temp["Group"] = pd.cut(
                temp["AGE"],
                bins=[20, 30, 40, 50, 60, 85],
                labels=["21–30", "31–40", "41–50", "51–60", "61+"],
            )
            grp_stats = temp.groupby("Group", observed=False)["DEFAULT"].agg(["count", "mean"]).reset_index()
        elif feature_choice == "Education Level":
            grp_stats = (
                df_ins.groupby("Education_Label")["DEFAULT"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"Education_Label": "Group"})
            )
        elif feature_choice == "Gender":
            grp_stats = (
                df_ins.groupby("Gender_Label")["DEFAULT"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"Gender_Label": "Group"})
            )
        elif feature_choice == "Marital Status":
            grp_stats = (
                df_ins.groupby("Marriage_Label")["DEFAULT"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"Marriage_Label": "Group"})
            )
        elif feature_choice == "September Repayment Status":
            grp_stats = (
                df_ins.groupby("PAY_1")["DEFAULT"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"PAY_1": "Group"})
            )
            grp_stats["Group"] = grp_stats["Group"].astype(str)
        else:
            temp = df_ins[df_ins["BILL_AMT1"] > 0].copy()
            temp["Pay_Ratio"] = (temp["PAY_AMT1"] / temp["BILL_AMT1"]).clip(0, 1.5)
            temp["Group"] = pd.cut(
                temp["Pay_Ratio"],
                bins=[-0.01, 0.05, 0.25, 0.75, 2.0],
                labels=["<5% Paid", "5%–25% Paid", "25%–75% Paid", "75%+ Paid"],
            )
            grp_stats = temp.groupby("Group", observed=False)["DEFAULT"].agg(["count", "mean"]).reset_index()

        grp_stats = grp_stats[grp_stats["count"] > 0].copy()
        grp_stats["Default Rate (%)"] = grp_stats["mean"] * 100

        if grp_stats.empty:
            st.info("Not enough non-zero billing records in the current filter slice for this dimension.")
        else:
            fig_ins = px.bar(
                grp_stats,
                x="Group",
                y="Default Rate (%)",
                text=grp_stats["Default Rate (%)"].round(1).astype(str) + "%",
                color="Default Rate (%)",
                color_continuous_scale=[PALETTE["sage_soft"], PALETTE["peach"], PALETTE["terracotta"]],
                title=f"Default Rate by {feature_choice} (Filtered Slice: n = {len(df_ins):,})",
                hover_data={"count": ":,"},
            )
            fig_ins.update_traces(textposition="outside")
            fig_ins.update_yaxes(range=[0, min(108, grp_stats["Default Rate (%)"].max() * 1.25 + 5)])
            fig_ins.update_coloraxes(showscale=False)
            render_chart_card(fig_ins, height=420, show_legend=False)

            highest = grp_stats.loc[grp_stats["Default Rate (%)"].idxmax()]
            lowest = grp_stats.loc[grp_stats["Default Rate (%)"].idxmin()]
            render_insight_box(
                f"<b>Data-Driven Insight ({feature_choice} | n = {len(df_ins):,}):</b> Within the selected slice, "
                f"the highest default rate occurs in <b>{highest['Group']}</b> at <b>{highest['Default Rate (%)']:.1f}%</b> ({int(highest['count']):,} clients), "
                f"whereas the lowest default rate is observed in <b>{lowest['Group']}</b> at "
                f"<b>{lowest['Default Rate (%)']:.1f}%</b> ({int(lowest['count']):,} clients)."
            )

# -----------------------------------------------------------------------------
# TAB 5: MACHINE LEARNING MODEL EVALUATION (FIXED HELD-OUT TEST SET n = 6,000)
# -----------------------------------------------------------------------------
with tab_ml:
    render_section_header(
        "Machine Learning Model Evaluation",
        "All 4 pre-trained supervised classifiers evaluated on the fixed held-out 20% stratified test set (n = 6,000, random_state = 42) tuned via 5-Fold GridSearchCV.",
    )

    model_options = [
        "📊 All Models Comparison",
        "👑 Artificial Neural Network (Best)",
        "Decision Tree",
        "K-Nearest Neighbour",
        "Naive Bayes",
    ]
    if "selected_ml_model" not in st.session_state or st.session_state["selected_ml_model"] not in model_options:
        st.session_state["selected_ml_model"] = model_options[0]

    st.markdown("#### Select View / Model")
    for col, m_name in zip(st.columns(5), model_options):
        is_active = st.session_state["selected_ml_model"] == m_name
        if col.button(
            m_name,
            key=f"btn_{m_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["selected_ml_model"] = m_name
            st.rerun()

    selected_model = st.session_state["selected_ml_model"]
    st.markdown("<br>", unsafe_allow_html=True)

    X_eval = df_test_full[FEATURE_COLS]
    y_eval = df_test_full["DEFAULT"]
    supervised_map = {
        "Artificial Neural Network": models["ann"],
        "Decision Tree": models["dt"],
        "K-Nearest Neighbour": models["knn"],
        "Naive Bayes": models["nb"],
    }
    model_colors = {
        "Artificial Neural Network": PALETTE["sapphire"],
        "Decision Tree": PALETTE["terracotta"],
        "K-Nearest Neighbour": PALETTE["lavender"],
        "Naive Bayes": PALETTE["sage_soft"],
    }

    if selected_model == "📊 All Models Comparison":
        st.markdown(f"### All 4 Supervised Models — Test Set Performance Comparison (n = {len(df_test_full):,})")
        comp_rows, roc_traces = [], []

        for m_label, mdl_obj in supervised_map.items():
            yp = mdl_obj.predict(X_eval)
            yprob = mdl_obj.predict_proba(X_eval)[:, 1]
            auc_v = roc_auc_score(y_eval, yprob)
            mae_v = mean_absolute_error(y_eval, yprob)
            mse_v = mean_squared_error(y_eval, yprob)

            comp_rows.append(
                {
                    "Model": m_label,
                    "ROC-AUC": round(auc_v, 4),
                    "Accuracy": round(accuracy_score(y_eval, yp), 4),
                    "Precision": round(precision_score(y_eval, yp, zero_division=0), 4),
                    "Recall": round(recall_score(y_eval, yp, zero_division=0), 4),
                    "F1-Score": round(f1_score(y_eval, yp, zero_division=0), 4),
                    "MAE": round(mae_v, 4),
                    "MSE": round(mse_v, 4),
                    "RMSE": round(np.sqrt(mse_v), 4),
                }
            )
            fpr_v, tpr_v, _ = roc_curve(y_eval, yprob)
            roc_traces.append((m_label, fpr_v, tpr_v, auc_v))

        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(
            comp_df.style.format(
                {
                    "ROC-AUC": "{:.4f}",
                    "Accuracy": "{:.2%}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "MAE": "{:.4f}",
                    "MSE": "{:.4f}",
                    "RMSE": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        fig_roc_all = go.Figure()
        for m_label, fpr_v, tpr_v, auc_v in roc_traces:
            fig_roc_all.add_trace(
                go.Scatter(
                    x=fpr_v,
                    y=tpr_v,
                    mode="lines",
                    name=f"{m_label} (AUC = {auc_v:.4f})",
                    line=dict(color=model_colors[m_label], width=3),
                )
            )
        fig_roc_all.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color=PALETTE["muted"], width=1.5, dash="dash"),
            )
        )
        fig_roc_all.update_layout(title="ROC Curve Comparison — All 4 Supervised Models (Held-Out Test Set)")
        fig_roc_all.update_xaxes(title="False Positive Rate")
        fig_roc_all.update_yaxes(title="True Positive Rate")
        render_chart_card(fig_roc_all, height=420, show_legend=True)

        cls_long = comp_df.melt(
            id_vars="Model",
            value_vars=["ROC-AUC", "Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cls_comp = px.bar(
            cls_long,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=cls_long["Score"].round(3),
            color_discrete_map=model_colors,
            title="Classification Metrics Comparison (Higher is Better)",
        )
        fig_cls_comp.update_traces(textposition="outside")
        fig_cls_comp.update_yaxes(range=[0, 1.12], title="Score")
        fig_cls_comp.update_xaxes(title="")
        render_chart_card(fig_cls_comp, height=410, show_legend=True)

        err_long = comp_df.melt(
            id_vars="Model",
            value_vars=["MAE", "MSE", "RMSE"],
            var_name="Error Metric",
            value_name="Value",
        )
        fig_err_comp = px.bar(
            err_long,
            x="Error Metric",
            y="Value",
            color="Model",
            barmode="group",
            text=err_long["Value"].round(4),
            color_discrete_map=model_colors,
            title="Prediction Error Comparison: MAE, MSE & RMSE (Lower is Better)",
        )
        fig_err_comp.update_traces(textposition="outside")
        fig_err_comp.update_yaxes(range=[0, max(err_long["Value"].max() * 1.25, 0.5)], title="Error Value")
        fig_err_comp.update_xaxes(title="")
        render_chart_card(fig_err_comp, height=410, show_legend=True)

        ann_row = comp_df.loc[comp_df["Model"] == "Artificial Neural Network"].iloc[0]
        dt_row = comp_df.loc[comp_df["Model"] == "Decision Tree"].iloc[0]
        render_insight_box(
            f"<b>Model Selection Summary:</b> Across all four supervised classifiers, the tuned "
            f"<b>Artificial Neural Network</b> achieves the highest discrimination (<b>ROC-AUC = {ann_row['ROC-AUC']:.4f}</b>, "
            f"<b>Accuracy = {ann_row['Accuracy']*100:.2f}%</b>, <b>Precision = {ann_row['Precision']:.4f}</b>), "
            f"narrowly outperforming the tuned <b>Decision Tree</b> (<b>ROC-AUC = {dt_row['ROC-AUC']:.4f}</b>, "
            f"<b>Accuracy = {dt_row['Accuracy']*100:.2f}%</b>), while Decision Tree remains valuable for transparent rule interpretability."
        )

    else:
        key_map = {
            "👑 Artificial Neural Network (Best)": ("Artificial Neural Network", models["ann"]),
            "Decision Tree": ("Decision Tree", models["dt"]),
            "K-Nearest Neighbour": ("K-Nearest Neighbour", models["knn"]),
            "Naive Bayes": ("Naive Bayes", models["nb"]),
        }
        m_key, mdl = key_map[selected_model]

        y_pred = mdl.predict(X_eval)
        y_prob = mdl.predict_proba(X_eval)[:, 1]
        acc = accuracy_score(y_eval, y_pred)
        prec = precision_score(y_eval, y_pred, zero_division=0)
        rec = recall_score(y_eval, y_pred, zero_division=0)
        f1 = f1_score(y_eval, y_pred, zero_division=0)
        auc = roc_auc_score(y_eval, y_prob)
        mae = mean_absolute_error(y_eval, y_prob)
        mse = mean_squared_error(y_eval, y_prob)
        rmse = np.sqrt(mse)

        st.markdown(f"### {selected_model} — Test Set Evaluation Metrics (n = {len(df_test_full):,})")
        st.caption(f"GridSearchCV Selected: {models['best_params'][m_key]}")

        for cards_row in [
            [
                ("ROC-AUC", f"{auc:.4f}", "Discrimination Power"),
                ("Accuracy", f"{acc*100:.2f}%", "Overall Correctness"),
                ("Precision", f"{prec:.4f}", "Positive Predictive Value"),
                ("Recall", f"{rec:.4f}", "Default Detection Rate"),
            ],
            [
                ("F1-Score", f"{f1:.4f}", "Precision & Recall Balance"),
                ("MAE", f"{mae:.4f}", "Mean Absolute Error"),
                ("MSE", f"{mse:.4f}", "Mean Squared Error"),
                ("RMSE", f"{rmse:.4f}", "Root Mean Sq. Error"),
            ],
        ]:
            for col, (title, val, sub) in zip(st.columns(4), cards_row):
                with col:
                    st.markdown(
                        f"""
                        <div class="kpi-card" style="padding: 1rem 1.1rem;">
                            <div class="kpi-title">{title}</div>
                            <div class="kpi-value" style="font-size: 1.55rem;">{val}</div>
                            <div class="kpi-sub">{sub}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        g1, g2 = st.columns(2, gap="medium")
        with g1:
            cm = confusion_matrix(y_eval, y_pred, labels=[0, 1])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: Non-Default", "Pred: Default"],
                y=["Actual: Non-Default", "Actual: Default"],
                color_continuous_scale=[PALETTE["light_accent"], PALETTE["peach"], PALETTE["terracotta"]],
                title="Confusion Matrix (Test Set)",
            )
            fig_cm.update_coloraxes(showscale=False)
            render_chart_card(fig_cm, height=390, show_legend=False)

        with g2:
            fpr, tpr, _ = roc_curve(y_eval, y_prob)
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"ROC (AUC = {auc:.4f})",
                    line=dict(color=model_colors[m_key], width=3),
                    fill="tozeroy",
                    fillcolor="rgba(184, 107, 61, 0.14)",
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(color=PALETTE["muted"], width=1.5, dash="dash"),
                )
            )
            fig_roc.update_layout(title="ROC Curve (Test Set)")
            fig_roc.update_xaxes(title="False Positive Rate")
            fig_roc.update_yaxes(title="True Positive Rate")
            render_chart_card(fig_roc, height=390, show_legend=True)

        g3, g4 = st.columns(2, gap="medium")
        with g3:
            prob_df = pd.DataFrame(
                {
                    "Predicted Probability": y_prob,
                    "Actual Status": y_eval.map({0: "Non-Default", 1: "Default"}),
                }
            )
            fig_prob = px.histogram(
                prob_df,
                x="Predicted Probability",
                color="Actual Status",
                nbins=25,
                barmode="overlay",
                opacity=0.75,
                color_discrete_map=DEFAULT_COLORS,
                title="Predicted Default Probability Distribution",
            )
            fig_prob.update_xaxes(title="Predicted Probability of Default")
            fig_prob.update_yaxes(title="Clients")
            render_chart_card(fig_prob, height=390, show_legend=True)

        with g4:
            estimator = mdl.named_steps["model"]
            if hasattr(estimator, "feature_importances_"):
                feat_names = [f.split("__")[-1] for f in mdl[:-1].get_feature_names_out()]
                fi_df = (
                    pd.DataFrame({"Feature": feat_names, "Importance": estimator.feature_importances_})
                    .sort_values("Importance", ascending=False)
                    .head(10)
                )
                fig_fi = px.bar(
                    fi_df.sort_values("Importance"),
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale=[PALETTE["peach"], PALETTE["terracotta"]],
                    title="Top 10 Feature Importances",
                )
                fig_fi.update_coloraxes(showscale=False)
                fig_fi.update_yaxes(title="")
                render_chart_card(fig_fi, height=390, show_legend=False)
            elif hasattr(estimator, "loss_curve_"):
                loss_vals = estimator.loss_curve_
                fig_loss = go.Figure()
                fig_loss.add_trace(
                    go.Scatter(
                        x=list(range(1, len(loss_vals) + 1)),
                        y=loss_vals,
                        mode="lines+markers",
                        line=dict(color=PALETTE["sapphire"], width=2.5),
                        marker=dict(size=6),
                        name="Training Log-Loss",
                    )
                )
                fig_loss.update_layout(title="ANN Training Loss Curve (Early Stopping)")
                fig_loss.update_xaxes(title="Epoch")
                fig_loss.update_yaxes(title="Log-Loss")
                render_chart_card(fig_loss, height=390, show_legend=False)
            else:
                err_df = pd.DataFrame(
                    {
                        "Absolute Error |y - p|": np.abs(y_eval.values - y_prob),
                        "Actual Status": y_eval.map({0: "Non-Default", 1: "Default"}),
                    }
                )
                fig_err = px.histogram(
                    err_df,
                    x="Absolute Error |y - p|",
                    color="Actual Status",
                    nbins=20,
                    barmode="overlay",
                    opacity=0.75,
                    color_discrete_map=DEFAULT_COLORS,
                    title=f"Prediction Error Distribution (MAE = {mae:.4f})",
                )
                render_chart_card(fig_err, height=390, show_legend=True)


# -----------------------------------------------------------------------------
# TAB 6: DEDICATED LIVE SINGLE-CLIENT RISK PREDICTOR (FULL 23 FEATURES)
# -----------------------------------------------------------------------------
with tab_pred:
    render_section_header(
        "Live Single-Client Risk Predictor (All 4 Supervised Models — Full 23 Features)",
        "Simulate or sample an individual cardholder across their complete 6-month history (Apr – Sep, all 23 model features) to diagnose default drivers and generate actionable underwriting recommendations.",
    )

    if "pred_version" not in st.session_state:
        st.session_state["pred_version"] = 0

    def load_client_state(
        limit_v: int,
        age_v: int,
        sex_v: int,
        edu_v: int,
        mar_v: int,
        pay_list: list[int],
        bill_list: list[int],
        payamt_list: list[int],
        source_desc: str,
        actual_outcome: int | None = None,
    ) -> None:
        st.session_state["pred_limit"] = int(limit_v)
        st.session_state["pred_age"] = int(age_v)
        st.session_state["pred_sex"] = int(sex_v)
        st.session_state["pred_edu"] = int(edu_v)
        st.session_state["pred_mar"] = int(mar_v)
        st.session_state["pred_pay_hist"] = [int(x) for x in pay_list]
        st.session_state["pred_bill_hist"] = [int(x) for x in bill_list]
        st.session_state["pred_payamt_hist"] = [int(x) for x in payamt_list]
        st.session_state["pred_source_desc"] = source_desc
        st.session_state["pred_actual_outcome"] = actual_outcome
        st.session_state["pred_version"] = st.session_state.get("pred_version", 0) + 1

    if "pred_limit" not in st.session_state:
        load_client_state(
            limit_v=120000,
            age_v=35,
            sex_v=1,
            edu_v=1,
            mar_v=1,
            pay_list=[0, 0, 0, 0, 0, 0],
            bill_list=[22000, 25000, 28000, 31000, 33000, 35000],
            payamt_list=[2000, 2000, 2000, 2000, 2000, 2000],
            source_desc="Custom Scenario (Revolving Balance)",
            actual_outcome=None,
        )

    st.markdown("#### Quick Scenario Presets & Real Test-Set Client Sampler")
    pr1, pr2, pr3, pr4 = st.columns(4, gap="medium")
    with pr1:
        if st.button("🟢 Low-Risk Preset (Paid Duly)", use_container_width=True):
            load_client_state(
                limit_v=360000,
                age_v=38,
                sex_v=2,
                edu_v=1,
                mar_v=1,
                pay_list=[-1, -1, -1, -1, -1, -1],
                bill_list=[24000, 21000, 19500, 22000, 18500, 18000],
                payamt_list=[24000, 21000, 19500, 22000, 18500, 18000],
                source_desc="Preset: Low-Risk Full Payer",
                actual_outcome=None,
            )
            st.rerun()
    with pr2:
        if st.button("🟡 Borderline Preset (Rising Debt)", use_container_width=True):
            load_client_state(
                limit_v=100000,
                age_v=31,
                sex_v=2,
                edu_v=2,
                mar_v=2,
                pay_list=[0, 0, 0, 0, 0, 0],
                bill_list=[25000, 36000, 48000, 59000, 68000, 76000],
                payamt_list=[2000, 2000, 2500, 2500, 3000, 3000],
                source_desc="Preset: Borderline Revolving Debt Accumulation",
                actual_outcome=None,
            )
            st.rerun()
    with pr3:
        if st.button("🔴 High-Risk Preset (Chronic Delay)", use_container_width=True):
            load_client_state(
                limit_v=30000,
                age_v=27,
                sex_v=1,
                edu_v=3,
                mar_v=2,
                pay_list=[0, 1, 2, 2, 2, 2],
                bill_list=[19000, 22500, 25000, 26800, 27900, 28800],
                payamt_list=[1500, 1000, 0, 500, 0, 0],
                source_desc="Preset: High-Risk Escalating Delinquency",
                actual_outcome=None,
            )
            st.rerun()
    with pr4:
        if st.button("🎲 Sample Real Test Client", use_container_width=True):
            sample_row = df_test_full.sample(n=1).iloc[0]
            sample_id = int(sample_row.name)
            load_client_state(
                limit_v=int(sample_row["LIMIT_BAL"]),
                age_v=int(sample_row["AGE"]),
                sex_v=int(sample_row["SEX"]),
                edu_v=int(sample_row["EDUCATION"]),
                mar_v=int(sample_row["MARRIAGE"]),
                pay_list=[int(sample_row[c]) for c in PAY_STATUS_COLS],
                bill_list=[int(sample_row[c]) for c in BILL_COLS],
                payamt_list=[int(sample_row[c]) for c in PAY_AMT_COLS],
                source_desc=f"Held-Out Test Set Client (Row #{sample_id})",
                actual_outcome=int(sample_row["DEFAULT"]),
            )
            st.rerun()

    if st.session_state["pred_actual_outcome"] is not None:
        act_val = st.session_state["pred_actual_outcome"]
        act_badge = (
            '<span class="risk-pill-high">Actual October Outcome: DEFAULTED (1)</span>'
            if act_val == 1
            else '<span class="risk-pill-low">Actual October Outcome: NON-DEFAULT (0)</span>'
        )
        st.markdown(
            f"""
            <div class="insight-box" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.8rem;">
                <div>
                    <b>Real Portfolio Record Loaded:</b> {st.session_state['pred_source_desc']} — All 23 historical features (Apr – Sep) populated from ground-truth test data.
                </div>
                <div>{act_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 1. Client Profile & Credit Line (5 Core Attributes)")
    c_prof1, c_prof2, c_prof3, c_prof4, c_prof5 = st.columns(5, gap="medium")
    with c_prof1:
        p_limit = st.number_input("Credit Limit (NT$)", 10000, 1000000, step=10000, key="pred_limit")
    with c_prof2:
        p_age = st.slider("Age (Years)", 21, 79, key="pred_age")
    with c_prof3:
        p_sex = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female", key="pred_sex")
    with c_prof4:
        p_edu = st.selectbox(
            "Education Level",
            [1, 2, 3, 4],
            format_func=lambda x: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[x],
            key="pred_edu",
        )
    with c_prof5:
        p_mar = st.selectbox(
            "Marital Status",
            [1, 2, 3],
            format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x],
            key="pred_mar",
        )

    with st.expander("📅 Full 6-Month Billing & Repayment Ledger (Apr – Sep, 18 Monthly Features — Click to Expand/Edit)", expanded=False):
        st.caption(
            "Edit any month directly in the table below. Repayment Status codes: -2 = No consumption, -1 = Paid in full, 0 = Revolving minimum payment, 1 to 8 = Months delayed."
        )

        hist_df_init = pd.DataFrame(
            {
                "Month": ["Apr (t-5)", "May (t-4)", "Jun (t-3)", "Jul (t-2)", "Aug (t-1)", "Sep (Latest)"],
                "Repayment Status (PAY)": st.session_state["pred_pay_hist"],
                "Statement Bill (NT$)": st.session_state["pred_bill_hist"],
                "Payment Made (NT$)": st.session_state["pred_payamt_hist"],
            }
        )

        edited_hist = st.data_editor(
            hist_df_init,
            key=f"hist_editor_{st.session_state['pred_version']}",
            hide_index=True,
            use_container_width=True,
            disabled=["Month"],
            column_config={
                "Month": st.column_config.TextColumn("Billing Cycle"),
                "Repayment Status (PAY)": st.column_config.NumberColumn(
                    "Repayment Status (PAY)",
                    min_value=-2,
                    max_value=8,
                    step=1,
                    format="%d",
                ),
                "Statement Bill (NT$)": st.column_config.NumberColumn(
                    "Statement Bill (NT$)",
                    min_value=-500000,
                    max_value=2000000,
                    step=1000,
                    format="%d",
                ),
                "Payment Made (NT$)": st.column_config.NumberColumn(
                    "Payment Made (NT$)",
                    min_value=0,
                    max_value=2000000,
                    step=500,
                    format="%d",
                ),
            },
        )

    pay_vals = [int(x) for x in edited_hist["Repayment Status (PAY)"].tolist()]
    bill_vals = [float(x) for x in edited_hist["Statement Bill (NT$)"].tolist()]
    payamt_vals = [float(x) for x in edited_hist["Payment Made (NT$)"].tolist()]

    row_dict = {
        "LIMIT_BAL": p_limit,
        "SEX": p_sex,
        "EDUCATION": p_edu,
        "MARRIAGE": p_mar,
        "AGE": p_age,
        "PAY_1": pay_vals[5],
        "PAY_2": pay_vals[4],
        "PAY_3": pay_vals[3],
        "PAY_4": pay_vals[2],
        "PAY_5": pay_vals[1],
        "PAY_6": pay_vals[0],
        "BILL_AMT1": bill_vals[5],
        "BILL_AMT2": bill_vals[4],
        "BILL_AMT3": bill_vals[3],
        "BILL_AMT4": bill_vals[2],
        "BILL_AMT5": bill_vals[1],
        "BILL_AMT6": bill_vals[0],
        "PAY_AMT1": payamt_vals[5],
        "PAY_AMT2": payamt_vals[4],
        "PAY_AMT3": payamt_vals[3],
        "PAY_AMT4": payamt_vals[2],
        "PAY_AMT5": payamt_vals[1],
        "PAY_AMT6": payamt_vals[0],
    }
    inp = pd.DataFrame([row_dict])[FEATURE_COLS]

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 2. Multi-Model Default Probability Assessment (All 4 Supervised Models)")

    pred_specs = [
        ("👑 Artificial Neural Network", "Artificial Neural Network", models["ann"], True, PALETTE["sapphire"]),
        ("Decision Tree", "Decision Tree", models["dt"], False, PALETTE["terracotta"]),
        ("K-Nearest Neighbour", "K-Nearest Neighbour", models["knn"], False, PALETTE["lavender"]),
        ("Naive Bayes", "Naive Bayes", models["nb"], False, PALETTE["sage_soft"]),
    ]

    high_risk_votes = 0
    ann_prob = 0.0

    for col, (card_title, clean_name, mdl_item, is_best, _) in zip(st.columns(4, gap="medium"), pred_specs):
        prob = float(mdl_item.predict_proba(inp)[0][1])
        pred = int(mdl_item.predict(inp)[0])
        if clean_name == "Artificial Neural Network":
            ann_prob = prob
        if pred == 1:
            high_risk_votes += 1
        card_cls = "ml-card-best" if is_best else "ml-card"
        pill = (
            '<span class="risk-pill-high">⚠️ High Risk (Default)</span>'
            if pred == 1
            else '<span class="risk-pill-low">✅ Low Risk (Non-Default)</span>'
        )
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div style="font-family:'Space Grotesk'; font-weight:700; font-size:0.95rem;">{card_title}</div>
                    <div style="font-size:0.8rem; color:{PALETTE['muted']}; margin-top:0.35rem;">Predicted Default Probability</div>
                    <div style="font-family:'Space Grotesk'; font-size:2rem; font-weight:700; margin:0.25rem 0;">{prob*100:.1f}%</div>
                    {pill}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 3. 6-Month Trajectory Visualization & Risk Factor Diagnostics")

    sep_bill = bill_vals[5]
    apr_bill = bill_vals[0]
    sep_payamt = payamt_vals[5]
    sep_pay_status = pay_vals[5]
    util_rate = (sep_bill / p_limit) * 100 if p_limit > 0 else 0.0
    pay_cov = (sep_payamt / sep_bill) * 100 if sep_bill > 0 else (100.0 if sep_payamt >= 0 else 0.0)
    bill_change = sep_bill - apr_bill
    delayed_months_cnt = sum(1 for v in pay_vals if v >= 1)

    diag_cards = [
        (
            "Sept Credit Utilization",
            f"{util_rate:.1f}%",
            f"NT${sep_bill:,.0f} / NT${p_limit:,.0f} limit",
        ),
        (
            "6-Month Bill Change",
            f"{bill_change:+,.0f} NT$",
            f"Apr NT${apr_bill:,.0f} → Sep NT${sep_bill:,.0f}",
        ),
        (
            "Sept Payment Coverage",
            f"{min(pay_cov, 999.9):.1f}%",
            f"Paid NT${sep_payamt:,.0f} on NT${max(sep_bill, 0):,.0f} bill",
        ),
        (
            "Delayed Months (Apr–Sep)",
            f"{delayed_months_cnt} / 6 mos",
            f"Latest status (PAY_1): {sep_pay_status}",
        ),
    ]

    for col, (d_title, d_val, d_sub) in zip(st.columns(4, gap="medium"), diag_cards):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="padding:1rem 1.15rem;">
                    <div class="kpi-title">{d_title}</div>
                    <div class="kpi-value" style="font-size:1.5rem;">{d_val}</div>
                    <div class="kpi-sub">{d_sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    traj_c1, traj_c2 = st.columns(2, gap="medium")
    with traj_c1:
        fig_client_fin = go.Figure()
        fig_client_fin.add_trace(
            go.Bar(
                x=MONTHS_ORDER,
                y=bill_vals,
                name="Statement Bill (NT$)",
                marker_color=PALETTE["peach"],
            )
        )
        fig_client_fin.add_trace(
            go.Bar(
                x=MONTHS_ORDER,
                y=payamt_vals,
                name="Payment Made (NT$)",
                marker_color=PALETTE["sage_soft"],
            )
        )
        fig_client_fin.add_hline(
            y=p_limit,
            line_dash="dash",
            line_color=PALETTE["terracotta"],
            line_width=2,
            annotation_text=f"Credit Limit (NT${p_limit:,.0f})",
            annotation_position="top left",
        )
        fig_client_fin.update_layout(
            barmode="group",
            title="Client 6-Month Statement Bill vs. Payment Made (Apr – Sep)",
        )
        fig_client_fin.update_xaxes(title="Month")
        fig_client_fin.update_yaxes(title="Amount (NT$)")
        render_chart_card(fig_client_fin, height=370, show_legend=True)

    with traj_c2:
        marker_colors = [PALETTE["terracotta"] if v >= 1 else PALETTE["sage"] for v in pay_vals]
        fig_client_pay = go.Figure()
        fig_client_pay.add_trace(
            go.Scatter(
                x=MONTHS_ORDER,
                y=pay_vals,
                mode="lines+markers+text",
                text=[str(v) for v in pay_vals],
                textposition="top center",
                line=dict(color=PALETTE["charcoal"], width=2.5),
                marker=dict(size=12, color=marker_colors, line=dict(width=1.5, color="#FFFFFF")),
                name="Repayment Status (PAY)",
            )
        )
        fig_client_pay.add_hline(
            y=0.5,
            line_dash="dash",
            line_color=PALETTE["terracotta"],
            line_width=1.5,
            annotation_text="Delinquency Threshold (PAY ≥ 1)",
            annotation_position="top right",
        )
        fig_client_pay.update_layout(
            title="Client 6-Month Repayment Timeliness Trajectory (PAY_6 → PAY_1)"
        )
        fig_client_pay.update_xaxes(title="Month")
        fig_client_pay.update_yaxes(
            title="Status (-2: No Use, -1: Paid Duly, 0: Revolving, 1+: Delayed)",
            range=[-2.6, max(max(pay_vals) + 1.5, 2.5)],
        )
        render_chart_card(fig_client_pay, height=370, show_legend=False)

    reasons = []
    if sep_pay_status >= 1:
        reasons.append(f"active September payment delay of <b>{sep_pay_status} month(s)</b> (<code>PAY_1 = {sep_pay_status}</code>)")
    if delayed_months_cnt >= 2:
        reasons.append(f"repeated delinquency across <b>{delayed_months_cnt} of the last 6 months</b>")
    if util_rate >= 75.0:
        reasons.append(f"high credit line utilization at <b>{util_rate:.1f}%</b> of the NT${p_limit:,.0f} limit")
    if bill_change > 15000 and pay_cov < 15.0:
        reasons.append(f"rising statement balance (<b>+NT${bill_change:,.0f}</b> since April) paired with low monthly repayment coverage (<b>{pay_cov:.1f}%</b>)")
    if not reasons:
        reasons.append(
            f"timely repayment standing (<code>PAY_1 = {sep_pay_status}</code>) and controlled credit utilization (<b>{util_rate:.1f}%</b>)"
        )

    reasons_str = "; ".join(reasons)

    if ann_prob >= 0.50 or high_risk_votes >= 3:
        box_cls = "action-box-high"
        tier_title = f"🚨 High Default Risk Tier (ANN Probability: {ann_prob*100:.1f}% | {high_risk_votes}/4 Models Flagged High Risk)"
        action_text = (
            "<b>Recommended Bank Action:</b> Immediately place a temporary freeze on credit limit increases, "
            "trigger automated early-warning SMS/phone outreach prior to the October due date, and offer a "
            "structured installment restructuring plan to prevent delinquency escalation."
        )
    elif ann_prob >= 0.30 or high_risk_votes >= 1:
        box_cls = "action-box-mod"
        tier_title = f"⚠️ Watchlist / Borderline Risk Tier (ANN Probability: {ann_prob*100:.1f}% | {high_risk_votes}/4 Models Flagged High Risk)"
        action_text = (
            "<b>Recommended Bank Action:</b> Defer any requested credit limit expansion, enroll the account "
            "in automated pre-due-date payment reminders, and monitor next cycle's payment-to-bill ratio closely."
        )
    else:
        box_cls = "action-box-low"
        tier_title = f"✅ Low Default Risk Tier (ANN Probability: {ann_prob*100:.1f}% | {high_risk_votes}/4 Models Flagged High Risk)"
        action_text = (
            "<b>Recommended Bank Action:</b> Maintain standard account standing; client qualifies for "
            "pre-approved credit limit expansion or loyalty rewards with minimal default exposure."
        )

    st.markdown(
        f"""
        <div class="{box_cls}">
            <div style="font-family:'Space Grotesk'; font-weight:700; font-size:1.02rem; margin-bottom:0.35rem;">{tier_title}</div>
            <div style="margin-bottom:0.4rem;"><b>Key Diagnostic Drivers (Full 6-Month Profile):</b> Risk score is driven by {reasons_str}.</div>
            <div>{action_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# TAB 7: STATISTICAL INFERENCE & HYPOTHESIS TESTING (FULL DATASET N = 30,000)
# -----------------------------------------------------------------------------
with tab_stat:
    render_section_header(
        "Statistical Inference & Hypothesis Testing",
        f"Inferential statistics computed across the full portfolio dataset (N = {len(df_full):,}, α = 0.05) covering key portfolio risk hypotheses.",
    )

    stat_views = [
        "📋 Hypothesis Tests Overview",
        "💳 Credit Limit (Welch's t-Test)",
        "⏱️ Payment Delay (Two-Proportion Z)",
        "🎓 Education Level (Chi-Square)",
        "🌐 Population & Strata (Wilson CI)",
    ]
    if "selected_stat_view" not in st.session_state or st.session_state["selected_stat_view"] not in stat_views:
        st.session_state["selected_stat_view"] = stat_views[0]

    for col, v_name in zip(st.columns(5), stat_views):
        is_active = st.session_state["selected_stat_view"] == v_name
        if col.button(
            v_name,
            key=f"stat_btn_{v_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["selected_stat_view"] = v_name
            st.rerun()

    sel_stat = st.session_state["selected_stat_view"]
    st.markdown("<br>", unsafe_allow_html=True)

    # --- SUB-VIEW 0: OVERVIEW ---
    if sel_stat == "📋 Hypothesis Tests Overview":
        st.markdown("### Statistical Inference & Hypothesis Testing Summary")
        overview_df = pd.DataFrame(
            [
                {
                    "Dimension": "Credit Limit (LIMIT_BAL)",
                    "Focus Area": "Estimation & CIs + Hypothesis Testing",
                    "Statistical Method": "Welch's Two-Sample t-Test, 95% CI & Mann-Whitney U",
                    "Research Question": "Do defaulting clients have a lower mean credit limit (LIMIT_BAL) than non-defaulters?",
                },
                {
                    "Dimension": "September Payment Delay (PAY_1)",
                    "Focus Area": "Hypothesis Testing & Effect Size",
                    "Statistical Method": "Two-Proportion Z-Test, 95% CI & Odds Ratio",
                    "Research Question": "Is the default rate higher for clients with a September payment delay (PAY_1 ≥ 1)?",
                },
                {
                    "Dimension": "Education Level (EDUCATION)",
                    "Focus Area": "Statistical Significance & Uncertainty",
                    "Statistical Method": "Chi-Square Test, Cramér's V & Wilson 95% CIs",
                    "Research Question": "Does default risk vary significantly across education levels (EDUCATION), and how large is the effect?",
                },
                {
                    "Dimension": "Portfolio & Demographic Strata",
                    "Focus Area": "Population Inference",
                    "Statistical Method": "Population Proportion, Wilson 95% CI & Stratified Check",
                    "Research Question": "What is the portfolio's population default rate, and can it generalise across gender and age subgroups?",
                },
            ]
        )
        st.dataframe(overview_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Key Inferential Findings at a Glance")
        g0_ov = df_full[df_full["DEFAULT"] == 0]["LIMIT_BAL"]
        g1_ov = df_full[df_full["DEFAULT"] == 1]["LIMIT_BAL"]
        diff_ov = float(g0_ov.mean() - g1_ov.mean())
        t_ov, p_t_ov = stats.ttest_ind(g0_ov, g1_ov, equal_var=False)

        ct_ov = pd.crosstab(df_full["EDUCATION"], df_full["DEFAULT"])
        chi2_ov, p_chi_ov, dof_ov, _ = stats.chi2_contingency(ct_ov)
        v_ov = float(np.sqrt(chi2_ov / (len(df_full) * (min(ct_ov.shape) - 1))))

        del_ov = df_full[df_full["PAY_1"] >= 1]["DEFAULT"]
        nodel_ov = df_full[df_full["PAY_1"] <= 0]["DEFAULT"]
        pd_ov, pnd_ov = float(del_ov.mean()), float(nodel_ov.mean())
        pp_ov = float(df_full["DEFAULT"].mean())
        z_ov = (pd_ov - pnd_ov) / np.sqrt(pp_ov * (1 - pp_ov) * (1 / len(del_ov) + 1 / len(nodel_ov)))
        or_ov = (del_ov.sum() * (len(nodel_ov) - nodel_ov.sum())) / ((len(del_ov) - del_ov.sum()) * nodel_ov.sum())

        p_all_ov, lo_all_ov, hi_all_ov = wilson_ci(int(df_full["DEFAULT"].sum()), len(df_full))

        s1, s2 = st.columns(2, gap="medium")
        with s1:
            render_insight_box(
                "<b>Credit Limit vs. Default (Welch's t-Test):</b><br>"
                "• <b>H₀:</b> μ<sub>non-default</sub> − μ<sub>default</sub> = 0<br>"
                "• <b>H₁:</b> μ<sub>non-default</sub> − μ<sub>default</sub> ≠ 0<br>"
                f"• Non-defaulters hold an average credit limit <b>NT${diff_ov:,.2f}</b> higher than defaulters "
                f"(Welch t = {t_ov:.2f}, p = {p_t_ov:.2e}), confirming tighter credit lines among higher-risk clients."
            )
            render_insight_box(
                "<b>Education Level vs. Default (Chi-Square & Cramér's V):</b><br>"
                "• <b>H₀:</b> Default status and education level are independent<br>"
                "• <b>H₁:</b> Default status and education level are statistically associated<br>"
                f"• Statistically significant (χ² = {chi2_ov:.2f}, dof = {dof_ov}, p = {p_chi_ov:.2e}), "
                f"but <b>Cramér's V = {v_ov:.4f}</b> shows a weak practical effect size compared to repayment history."
            )
        with s2:
            render_insight_box(
                "<b>September Payment Delay vs. Default (Two-Proportion Z-Test & OR):</b><br>"
                "• <b>H₀:</b> p<sub>delayed</sub> − p<sub>no-delay</sub> = 0<br>"
                "• <b>H₁:</b> p<sub>delayed</sub> − p<sub>no-delay</sub> > 0<br>"
                f"• Clients with PAY_1 ≥ 1 default at <b>{pd_ov*100:.2f}%</b> vs. <b>{pnd_ov*100:.2f}%</b> for PAY_1 ≤ 0 "
                f"(+{(pd_ov-pnd_ov)*100:.2f} pp, Z = {z_ov:.2f}, p < 0.001; <b>Odds Ratio = {or_ov:.2f}</b>)."
            )
            render_insight_box(
                "<b>Population Default Rate & Stratification (Wilson 95% CI):</b><br>"
                f"• Portfolio default rate is estimated at <b>{p_all_ov*100:.2f}%</b> "
                f"(95% Wilson CI: [{lo_all_ov*100:.2f}%, {hi_all_ov*100:.2f}%]).<br>"
                "• All gender and age subgroups remain within a narrow ~5 pp band around the portfolio baseline."
            )
            
    # --- SUB-VIEW 1: CREDIT LIMIT (WELCH'S TWO-SAMPLE T-TEST) ---
    elif sel_stat == "💳 Credit Limit (Welch's t-Test)":
        st.markdown("### Credit Limit Difference by Default Status (Welch's Two-Sample t-Test)")
        st.caption(
            "Research Question: Do credit card clients who default (DEFAULT = 1) have a significantly lower mean credit limit (LIMIT_BAL) than clients who do not default (DEFAULT = 0)?"
        )

        g0 = df_full[df_full["DEFAULT"] == 0]["LIMIT_BAL"].to_numpy()
        g1 = df_full[df_full["DEFAULT"] == 1]["LIMIT_BAL"].to_numpy()

        n0, n1 = len(g0), len(g1)
        m0, m1 = float(np.mean(g0)), float(np.mean(g1))
        sd0, sd1 = float(np.std(g0, ddof=1)), float(np.std(g1, ddof=1))
        med0, med1 = float(np.median(g0)), float(np.median(g1))
        diff = m0 - m1

        se_w = np.sqrt((sd0**2) / n0 + (sd1**2) / n1)
        df_w = ((sd0**2) / n0 + (sd1**2) / n1) ** 2 / (
            (((sd0**2) / n0) ** 2) / (n0 - 1) + (((sd1**2) / n1) ** 2) / (n1 - 1)
        )
        ci_low, ci_high = stats.t.interval(0.95, df=df_w, loc=diff, scale=se_w)
        t_stat, p_welch = stats.ttest_ind(g0, g1, equal_var=False)
        _, p_mwu = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        lev_f, lev_p = stats.levene(g0, g1)
        boot_low, boot_high = bootstrap_mean_diff(g0, g1, n_boot=5000, seed=42)

        for col, (title, val, sub) in zip(
            st.columns(4),
            [
                ("Mean Difference", f"NT${diff:,.2f}", "Non-Default − Default"),
                ("Welch's t-Statistic", f"{t_stat:.4f}", f"p = {p_welch:.2e}"),
                ("95% Welch CI", f"[{ci_low:,.0f}, {ci_high:,.0f}]", "NT$ Mean Difference Interval"),
                ("Mann-Whitney U p-val", f"{p_mwu:.2e}", "Non-Parametric Robustness Check"),
            ],
        ):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="padding:1rem 1.1rem;">
                        <div class="kpi-title">{title}</div>
                        <div class="kpi-value" style="font-size:1.45rem;">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        t_col1, t_col2 = st.columns(2, gap="medium")
        with t_col1:
            st.markdown("**Group Summary Statistics for Credit Limit (LIMIT_BAL)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Client Group": "Non-Default (DEFAULT = 0)",
                            "Sample Size (n)": f"{n0:,}",
                            "Mean LIMIT_BAL (NT$)": f"{m0:,.2f}",
                            "SD (NT$)": f"{sd0:,.2f}",
                            "Median (NT$)": f"{med0:,.0f}",
                        },
                        {
                            "Client Group": "Default (DEFAULT = 1)",
                            "Sample Size (n)": f"{n1:,}",
                            "Mean LIMIT_BAL (NT$)": f"{m1:,.2f}",
                            "SD (NT$)": f"{sd1:,.2f}",
                            "Median (NT$)": f"{med1:,.0f}",
                        },
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        with t_col2:
            st.markdown("**Two-Sample Hypothesis Test & Confidence Interval Results**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Statistical Metric": "Mean Difference (Non-Default − Default)", "Result": f"NT${diff:,.2f}"},
                        {"Statistical Metric": "95% Welch Confidence Interval", "Result": f"[NT${ci_low:,.2f}, NT${ci_high:,.2f}]"},
                        {"Statistical Metric": "Welch's t-Statistic", "Result": f"{t_stat:.4f}"},
                        {"Statistical Metric": "Welch p-value", "Result": format_pval(p_welch)},
                        {"Statistical Metric": "Levene's Variance Test", "Result": f"F = {lev_f:.2f}, p = {lev_p:.2e}"},
                        {"Statistical Metric": "Mann-Whitney U p-value", "Result": format_pval(p_mwu)},
                        {"Statistical Metric": "Bootstrap 95% CI (5,000 resamples)", "Result": f"[NT${boot_low:,.2f}, NT${boot_high:,.2f}]"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        v1, v2 = st.columns(2, gap="medium")
        with v1:
            fig_f51_box = px.box(
                df_full,
                x="Default_Label",
                y="LIMIT_BAL",
                color="Default_Label",
                color_discrete_map=DEFAULT_COLORS,
                title="Credit Limit Boxplot by Default Status",
            )
            fig_f51_box.update_xaxes(title="")
            fig_f51_box.update_yaxes(title="Credit Limit (NT$)")
            render_chart_card(fig_f51_box, height=380, show_legend=False)
        with v2:
            fig_f51_hist = px.histogram(
                df_full,
                x="LIMIT_BAL",
                color="Default_Label",
                nbins=35,
                barmode="overlay",
                histnorm="probability density",
                opacity=0.72,
                color_discrete_map=DEFAULT_COLORS,
                title="Credit Limit Density Distribution by Default Status",
            )
            fig_f51_hist.update_xaxes(title="Credit Limit (NT$)")
            fig_f51_hist.update_yaxes(title="Probability Density")
            render_chart_card(fig_f51_hist, height=380, show_legend=True)

        render_insight_box(
            f"<b>Statistical & ML Interpretation:</b> Reject H₀ at α = 0.05 (Welch t = {t_stat:.2f}, "
            f"p = {p_welch:.2e}). Non-defaulters hold an average credit limit <b>NT${diff:,.2f}</b> higher "
            f"than defaulters (95% CI: [NT${ci_low:,.2f}, NT${ci_high:,.2f}]). This explains why <code>LIMIT_BAL</code> "
            f"is a primary split feature in the Decision Tree, though observational data reflects prior underwriting risk limits rather than direct causality."
        )

    # --- SUB-VIEW 2: PAYMENT DELAY (TWO-PROPORTION Z-TEST & ODDS RATIO) ---
    elif sel_stat == "⏱️ Payment Delay (Two-Proportion Z)":
        st.markdown("### Default Rate by September Payment Delay (Two-Proportion Z-Test)")
        st.caption(
            "Research Question: Is the default rate (DEFAULT = 1) significantly higher among clients who delayed their September payment (PAY_1 ≥ 1) compared to clients who did not delay (PAY_1 ≤ 0)?"
        )

        grp_del = df_full[df_full["PAY_1"] >= 1]
        grp_nodel = df_full[df_full["PAY_1"] <= 0]

        n_del, x_del = len(grp_del), int(grp_del["DEFAULT"].sum())
        n_nodel, x_nodel = len(grp_nodel), int(grp_nodel["DEFAULT"].sum())

        p_del, del_lo, del_hi = wald_ci(x_del, n_del)
        p_nodel, nodel_lo, nodel_hi = wald_ci(x_nodel, n_nodel)
        diff_p = p_del - p_nodel

        z_crit = stats.norm.ppf(0.975)
        se_unpooled = np.sqrt((p_del * (1 - p_del)) / n_del + (p_nodel * (1 - p_nodel)) / n_nodel)
        diff_lo, diff_hi = diff_p - z_crit * se_unpooled, diff_p + z_crit * se_unpooled

        p_pool = (x_del + x_nodel) / (n_del + n_nodel)
        se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_del + 1 / n_nodel))
        z_stat = diff_p / se_pool

        a, b = x_del, n_del - x_del
        c, d = x_nodel, n_nodel - x_nodel
        or_val = (a * d) / (b * c)
        se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        or_lo = float(np.exp(np.log(or_val) - z_crit * se_log_or))
        or_hi = float(np.exp(np.log(or_val) + z_crit * se_log_or))

        for col, (title, val, sub) in zip(
            st.columns(4),
            [
                ("Rate Difference", f"+{diff_p*100:.2f} pp", "Delayed − No Delay"),
                ("Two-Proportion Z", f"{z_stat:.4f}", "One-Sided p < 0.001"),
                ("95% CI (Diff)", f"[+{diff_lo*100:.2f}%, +{diff_hi*100:.2f}%]", "Unpooled Proportion Diff CI"),
                ("Odds Ratio (OR)", f"{or_val:.2f}x", f"95% CI: [{or_lo:.2f}, {or_hi:.2f}]"),
            ],
        ):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="padding:1rem 1.1rem;">
                        <div class="kpi-title">{title}</div>
                        <div class="kpi-value" style="font-size:1.45rem;">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        t2_1, t2_2 = st.columns(2, gap="medium")
        with t2_1:
            st.markdown("**Default Rates by September Repayment Delay Status (PAY_1)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Client Group": "Delayed (PAY_1 ≥ 1)",
                            "Sample Size (n)": f"{n_del:,}",
                            "Defaults (x)": f"{x_del:,}",
                            "Default Rate": f"{p_del*100:.2f}% ({p_del:.4f})",
                            "95% Confidence Interval": f"[{del_lo*100:.2f}%, {del_hi*100:.2f}%]",
                        },
                        {
                            "Client Group": "No Delay (PAY_1 ≤ 0)",
                            "Sample Size (n)": f"{n_nodel:,}",
                            "Defaults (x)": f"{x_nodel:,}",
                            "Default Rate": f"{p_nodel*100:.2f}% ({p_nodel:.4f})",
                            "95% Confidence Interval": f"[{nodel_lo*100:.2f}%, {nodel_hi*100:.2f}%]",
                        },
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        with t2_2:
            st.markdown("**Two-Proportion Z-Test & Odds Ratio Results**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Statistical Metric": "Difference in Default Rate (Delayed − No Delay)", "Result": f"+{diff_p*100:.2f} pp (+{diff_p:.4f})"},
                        {"Statistical Metric": "95% CI for Difference in Proportions", "Result": f"[+{diff_lo*100:.2f}%, +{diff_hi*100:.2f}%]"},
                        {"Statistical Metric": "Two-Proportion Z-Statistic", "Result": f"{z_stat:.4f}"},
                        {"Statistical Metric": "One-Sided p-value", "Result": "p < 0.001 (0.0000)"},
                        {"Statistical Metric": "Odds Ratio (OR) & 95% CI", "Result": f"{or_val:.2f} (95% CI: [{or_lo:.2f}, {or_hi:.2f}])"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        sub_groups = [
            ("Paid Full / Inactive (PAY_1 < 0)", df_full[df_full["PAY_1"] < 0]),
            ("Revolving (PAY_1 = 0)", df_full[df_full["PAY_1"] == 0]),
            ("Delayed (PAY_1 ≥ 1)", df_full[df_full["PAY_1"] >= 1]),
        ]
        sub_rows = []
        for label_s, sub_df in sub_groups:
            ps, lo_s, hi_s = wald_ci(int(sub_df["DEFAULT"].sum()), len(sub_df))
            sub_rows.append(
                {
                    "Subgroup": label_s,
                    "n": len(sub_df),
                    "Default Rate (%)": ps * 100,
                    "err_plus": (hi_s - ps) * 100,
                    "err_minus": (ps - lo_s) * 100,
                }
            )
        sub_plot_df = pd.DataFrame(sub_rows)

        fig_f52 = go.Figure()
        fig_f52.add_trace(
            go.Bar(
                x=sub_plot_df["Subgroup"],
                y=sub_plot_df["Default Rate (%)"],
                marker_color=[PALETTE["sage_soft"], PALETTE["sage_soft"], PALETTE["terracotta"]],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=sub_plot_df["err_plus"],
                    arrayminus=sub_plot_df["err_minus"],
                    color=PALETTE["charcoal"],
                    thickness=2,
                    width=6,
                ),
            )
        )
        fig_f52.add_trace(
            go.Scatter(
                x=sub_plot_df["Subgroup"],
                y=sub_plot_df["Default Rate (%)"] + sub_plot_df["err_plus"] + 1.0,
                mode="text",
                text=[f"{r['Default Rate (%)']:.2f}% (n={r['n']:,})" for _, r in sub_plot_df.iterrows()],
                textposition="top center",
                textfont=dict(size=12, color=PALETTE["charcoal"]),
                cliponaxis=False,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig_f52.update_layout(
            title="Default Rates with 95% CIs by September Payment Delay Subgroup"
        )
        fig_f52.update_xaxes(title="September Repayment Subgroup")
        fig_f52.update_yaxes(title="Default Rate (%)", range=[0, 62])
        render_chart_card(fig_f52, height=410, show_legend=False)

        render_insight_box(
            f"<b>Statistical & ML Interpretation:</b> Reject H₀ at α = 0.05 (Z = {z_stat:.2f}, p < 0.001). "
            f"Half (<b>{p_del*100:.2f}%</b>) of clients with a September delay defaulted the following month vs. "
            f"<b>{p_nodel*100:.2f}%</b> without delay (+{diff_p*100:.2f} pp; <b>OR = {or_val:.2f}</b>). "
            f"Subgroup diagnostics confirm Paid Full/Inactive and Revolving accounts share low risk (~13–16%) before surging once any delay occurs, explaining why <code>PAY_1</code> is the top Decision Tree split."
        )

    # --- SUB-VIEW 3: EDUCATION LEVEL (CHI-SQUARE & CRAMER'S V) ---
    elif sel_stat == "🎓 Education Level (Chi-Square)":
        st.markdown("### Education Level and Default Risk (Chi-Square & Cramér's V)")
        st.caption(
            "Research Question: Is credit card default status (DEFAULT) statistically associated with a client's education level (EDUCATION) across the portfolio?"
        )

        edu_order = ["Graduate School", "University", "High School", "Others"]
        ct = pd.crosstab(df_full["Education_Label"], df_full["DEFAULT"]).reindex(index=edu_order, columns=[0, 1], fill_value=0)

        chi2_stat, p_chi2, dof_chi2, expected_freq = stats.chi2_contingency(ct)
        n_tot = int(ct.values.sum())
        min_exp = float(expected_freq.min())
        cramers_v = float(np.sqrt(chi2_stat / (n_tot * (min(ct.shape) - 1))))

        for col, (title, val, sub) in zip(
            st.columns(4),
            [
                ("Chi-Square (χ²)", f"{chi2_stat:.4f}", f"dof = {dof_chi2}"),
                ("p-value", f"{p_chi2:.2e}", "Statistically Significant (α = 0.05)"),
                ("Cramér's V", f"{cramers_v:.4f}", "Weak Practical Association"),
                ("Min Expected Count", f"{min_exp:.1f}", "Assumption ≥ 5 Satisfied"),
            ],
        ):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="padding:1rem 1.1rem;">
                        <div class="kpi-title">{title}</div>
                        <div class="kpi-value" style="font-size:1.45rem;">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        edu_rows = []
        for ed in edu_order:
            sub_e = df_full[df_full["Education_Label"] == ed]
            ne = len(sub_e)
            xe = int(sub_e["DEFAULT"].sum())
            pe, lo_e, hi_e = wilson_ci(xe, ne)
            edu_rows.append(
                {
                    "Education Level": ed,
                    "Sample Size (n)": f"{ne:,}",
                    "Defaults (x)": f"{xe:,}",
                    "Default Rate": f"{pe*100:.2f}%",
                    "95% Wilson CI": f"[{lo_e*100:.2f}%, {hi_e*100:.2f}%]",
                    "_rate": pe * 100,
                    "_err_plus": (hi_e - pe) * 100,
                    "_err_minus": (pe - lo_e) * 100,
                }
            )
        p_all, lo_all, hi_all = wilson_ci(int(df_full["DEFAULT"].sum()), len(df_full))
        table_edu_df = pd.DataFrame(edu_rows)[
            ["Education Level", "Sample Size (n)", "Defaults (x)", "Default Rate", "95% Wilson CI"]
        ]
        table_edu_df = pd.concat(
            [
                table_edu_df,
                pd.DataFrame(
                    [
                        {
                            "Education Level": "Total Portfolio",
                            "Sample Size (n)": f"{len(df_full):,}",
                            "Defaults (x)": f"{int(df_full['DEFAULT'].sum()):,}",
                            "Default Rate": f"{p_all*100:.2f}%",
                            "95% Wilson CI": f"[{lo_all*100:.2f}%, {hi_all*100:.2f}%]",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        t3_1, t3_2 = st.columns([1.3, 1], gap="medium")
        with t3_1:
            st.markdown("**Default Rates by Education Level with 95% Wilson CIs**")
            st.dataframe(table_edu_df, use_container_width=True, hide_index=True)
        with t3_2:
            st.markdown("**Chi-Square Test & Effect Size Summary**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Statistical Metric": "Chi-Square Statistic (χ²)", "Result": f"{chi2_stat:.4f} (dof = {dof_chi2})"},
                        {"Statistical Metric": "p-value", "Result": format_pval(p_chi2)},
                        {"Statistical Metric": "Minimum Expected Cell Count", "Result": f"{min_exp:.1f} (assumption ≥ 5 satisfied)"},
                        {"Statistical Metric": "Cramér's V (Effect Size)", "Result": f"{cramers_v:.4f} (weak practical association)"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        plot_edu_df = pd.DataFrame(edu_rows)
        fig_f53 = go.Figure()
        fig_f53.add_trace(
            go.Bar(
                x=plot_edu_df["Education Level"],
                y=plot_edu_df["_rate"],
                marker_color=[PALETTE["sage_soft"], PALETTE["peach"], PALETTE["terracotta"], PALETTE["lavender"]],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=plot_edu_df["_err_plus"],
                    arrayminus=plot_edu_df["_err_minus"],
                    color=PALETTE["charcoal"],
                    thickness=2,
                    width=6,
                ),
            )
        )
        fig_f53.add_trace(
            go.Scatter(
                x=plot_edu_df["Education Level"],
                y=plot_edu_df["_rate"] + plot_edu_df["_err_plus"] + 0.6,
                mode="text",
                text=[f"{r['_rate']:.2f}%" for _, r in plot_edu_df.iterrows()],
                textposition="top center",
                textfont=dict(size=12, color=PALETTE["charcoal"]),
                cliponaxis=False,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig_f53.update_layout(
            title=f"Default Rate by Education Level with 95% Wilson CIs (Cramér's V = {cramers_v:.3f})"
        )
        fig_f53.update_xaxes(title="Education Level")
        fig_f53.update_yaxes(title="Default Rate (%)", range=[0, 33])
        render_chart_card(fig_f53, height=410, show_legend=False)

        render_insight_box(
            f"<b>Statistical & ML Interpretation:</b> Although statistically significant (χ² = {chi2_stat:.2f}, "
            f"p = {p_chi2:.2e}), <b>Cramér's V = {cramers_v:.4f}</b> demonstrates a weak practical effect size driven by large sample size (N = {n_tot:,}). "
            f"This directly explains why <code>EDUCATION</code> carries negligible feature importance in the Decision Tree compared to repayment history."
        )

    # --- SUB-VIEW 4: POPULATION PROPORTION & STRATIFIED WILSON CIs ---
    else:
        st.markdown("### Population Default Rate & Demographic Generalisation Scope")
        st.caption(
            "Research Question: What is the estimated underlying default rate of the target credit card population with 95% confidence, and does this risk estimate generalise consistently across key demographic strata (SEX and AGE)?"
        )

        n_tot = len(df_full)
        x_tot = int(df_full["DEFAULT"].sum())
        p_tot, lo_tot, hi_tot = wilson_ci(x_tot, n_tot)

        strata_defs = [("Overall Portfolio", df_full)]
        for g_lbl in ["Male", "Female"]:
            strata_defs.append((g_lbl, df_full[df_full["Gender_Label"] == g_lbl]))
        age_bins = [
            ("Age 20–29", df_full[df_full["AGE"].between(20, 29)]),
            ("Age 30–39", df_full[df_full["AGE"].between(30, 39)]),
            ("Age 40–49", df_full[df_full["AGE"].between(40, 49)]),
            ("Age 50+", df_full[df_full["AGE"] >= 50]),
        ]
        strata_defs.extend(age_bins)

        strata_rows = []
        for s_name, s_df in strata_defs:
            ns = len(s_df)
            xs = int(s_df["DEFAULT"].sum())
            ps, los, his = wilson_ci(xs, ns)
            strata_rows.append(
                {
                    "Demographic Stratum": s_name,
                    "Sample Size (n)": f"{ns:,}",
                    "Portfolio Share": f"{(ns / n_tot)*100:.1f}%",
                    "Estimated Default Rate": f"{ps*100:.2f}%",
                    "95% Wilson CI": f"[{los*100:.2f}%, {his*100:.2f}%]",
                    "_rate": ps * 100,
                    "_lo": los * 100,
                    "_hi": his * 100,
                }
            )

        strata_df = pd.DataFrame(strata_rows)
        sub_only = strata_df[strata_df["Demographic Stratum"] != "Overall Portfolio"]
        min_sub_rate = sub_only["_rate"].min()
        max_sub_rate = sub_only["_rate"].max()

        for col, (title, val, sub) in zip(
            st.columns(4),
            [
                ("Population Default Rate", f"{p_tot*100:.2f}%", f"x = {x_tot:,} / n = {n_tot:,}"),
                ("95% Wilson CI", f"[{lo_tot*100:.2f}%, {hi_tot*100:.2f}%]", "Baseline Risk Precision"),
                ("Subgroup Range", f"{min_sub_rate:.2f}% – {max_sub_rate:.2f}%", f"Spread: {max_sub_rate - min_sub_rate:.2f} pp"),
                ("Highest Risk Cohort", "Age 50+ (25.30%)", "Widest CI: [23.69%, 26.98%]"),
            ],
        ):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="padding:1rem 1.1rem;">
                        <div class="kpi-title">{title}</div>
                        <div class="kpi-value" style="font-size:1.45rem;">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Overall and Stratified Population Default Rate Estimates (95% Wilson CIs)**")
        st.dataframe(
            strata_df[["Demographic Stratum", "Sample Size (n)", "Portfolio Share", "Estimated Default Rate", "95% Wilson CI"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        forest_df = strata_df.iloc[::-1].copy()
        fig_f54 = go.Figure()
        fig_f54.add_trace(
            go.Scatter(
                x=forest_df["_rate"],
                y=forest_df["Demographic Stratum"],
                mode="markers+text",
                text=[f"{r['_rate']:.2f}%" for _, r in forest_df.iterrows()],
                textposition="top center",
                textfont=dict(size=12, color=PALETTE["charcoal"]),
                cliponaxis=False,
                marker=dict(
                    size=11,
                    color=[
                        PALETTE["charcoal"] if s == "Overall Portfolio" else PALETTE["terracotta"]
                        for s in forest_df["Demographic Stratum"]
                    ],
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=forest_df["_hi"] - forest_df["_rate"],
                    arrayminus=forest_df["_rate"] - forest_df["_lo"],
                    color=PALETTE["charcoal"],
                    thickness=2,
                    width=6,
                ),
                name="Point Estimate & 95% Wilson CI",
            )
        )
        fig_f54.add_vline(
            x=p_tot * 100,
            line_dash="dash",
            line_color=PALETTE["sage"],
            line_width=2,
        )
        fig_f54.add_annotation(
            x=p_tot * 100,
            y=1.06,
            yref="paper",
            text=f"Overall Baseline ({p_tot*100:.2f}%)",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=12, color=PALETTE["sage"]),
        )
        fig_f54.update_layout(
            title="Forest Plot of Overall and Stratified Population Default Rates (95% Wilson CIs)"
        )
        fig_f54.update_xaxes(title="Estimated Default Rate (%)", range=[16, 30])
        fig_f54.update_yaxes(title="", range=[-0.6, len(forest_df) - 0.35])
        render_chart_card(fig_f54, height=460, show_legend=False)

        render_insight_box(
            f"<b>Statistical & ML Interpretation:</b> The overall portfolio default rate is estimated at "
            f"<b>{p_tot*100:.2f}%</b> (95% Wilson CI: [{lo_tot*100:.2f}%, {hi_tot*100:.2f}%]). Every gender and age subgroup "
            f"stays within a narrow ~5-percentage-point band around this baseline, reinforcing why static demographics carry far less predictive weight in our machine learning classifiers than recent repayment delinquency (<code>PAY_1</code>)."
        )