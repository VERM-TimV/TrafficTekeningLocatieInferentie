"""
app.py — Traffic Detour Location Tool (Streamlit UI)
=====================================================
Web interface for pipeline.py, styled to match vermeulengroep.com.

Run:
    streamlit run app.py

Requirements:
    pip install streamlit easyocr pillow pypdf geopy moondream anthropic
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

import pipeline as pl

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Locatiebepaling | Vermeulen Groep",
    page_icon="📍",
    layout="centered",
)

# ---------------------------------------------------------------------------
# CSS — Vermeulengroep style
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif !important;
    color: #333333;
}
.stApp { background-color: #f5f6f7; }
#MainMenu, footer { visibility: hidden; }
header { visibility: hidden; }
[data-testid="collapsedControl"] { visibility: visible; }

/* Nav */
.vg-nav {
    background: #ffffff;
    border-bottom: 1px solid #e2e5e9;
    padding: 13px 0 11px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.vg-nav-brand { font-size: 13px; font-weight: 700; color: #1a1a1a; letter-spacing: 0.02em; }
.vg-sep       { color: #e2e5e9; }
.vg-crumb     { font-size: 13px; color: #6b7280; }

/* Cards */
.vg-card {
    background: #ffffff;
    border: 1px solid #e2e5e9;
    border-radius: 6px;
    padding: 18px 20px;
    margin-bottom: 14px;
}
.vg-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #e2e5e9;
    padding-bottom: 10px;
    margin-bottom: 16px;
}
.vg-card-title { font-size: 13px; font-weight: 600; color: #1a1a1a; }

/* Typography helpers */
.vg-label { font-size: 11px; font-weight: 600; color: #6b7280; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 4px; }
.vg-value { font-size: 16px; font-weight: 600; color: #1a1a1a; line-height: 1.4; }

/* Confidence pills */
.pill-high   { background:#f0fdf4; color:#16803c; border-radius:3px; padding:3px 9px; font-size:11px; font-weight:600; }
.pill-medium { background:#fff3e0; color:#c2670e; border-radius:3px; padding:3px 9px; font-size:11px; font-weight:600; }
.pill-low    { background:#fef2f2; color:#b91c1c; border-radius:3px; padding:3px 9px; font-size:11px; font-weight:600; }

/* Feature tags */
.vg-tag { display:inline-block; background:#e8f2f9; color:#1d6fa4; border-radius:3px; padding:2px 8px; font-size:12px; font-weight:500; margin:2px; }

/* Reasoning block */
.vg-reasoning { font-size:13px; color:#6b7280; line-height:1.7; padding:10px 14px; background:#f5f6f7; border-radius:4px; border-left:3px solid #1d6fa4; }

/* Banners */
.vg-warn { background:#fff7ed; border:1px solid #fed7aa; border-radius:5px; padding:11px 16px; color:#c2670e; font-size:13px; margin-bottom:14px; }
.vg-ok   { background:#f0fdf4; border:1px solid #bbf7d0; border-radius:5px; padding:11px 16px; color:#16803c; font-size:13px; margin-bottom:14px; }

/* Footer note */
.vg-note { background:#ffffff; border:1px solid #e2e5e9; border-radius:5px; padding:11px 14px; font-size:12px; color:#6b7280; line-height:1.65; margin-top:20px; }

/* Streamlit button */
.stButton > button {
    background-color: #1d6fa4 !important;
    color: white !important;
    border: none !important;
    border-radius: 5px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    width: 100% !important;
}
.stButton > button:hover    { background-color: #155d8c !important; }
.stButton > button:disabled { background-color: #e2e5e9 !important; color: #6b7280 !important; }

/* File uploader */
[data-testid="stFileUploader"] { background:white; border:2px dashed #e2e5e9; border-radius:6px; padding:8px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:0; border-bottom:1px solid #e2e5e9; }
.stTabs [data-baseweb="tab"]      { font-size:13px !important; font-weight:500 !important; color:#6b7280 !important; border-radius:0 !important; padding:8px 16px !important; }
.stTabs [aria-selected="true"]    { color:#1d6fa4 !important; border-bottom:2px solid #1d6fa4 !important; font-weight:600 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Nav bar
# ---------------------------------------------------------------------------

st.markdown("""
<div class="vg-nav">
  <span class="vg-nav-brand">VERMEULEN GROEP</span>
  <span class="vg-sep">|</span>
  <span class="vg-crumb">Traffic</span>
  <span class="vg-sep">›</span>
  <span class="vg-crumb">Locatiebepaling</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("## Locatie uit omleidingstekening")
st.markdown(
    "<p style='font-size:13px;color:#6b7280;line-height:1.65;margin-bottom:24px'>"
    "Upload een PDF of afbeelding van een verkeersomleggingstekening. "
    "Het systeem bepaalt de locatie via OCR &amp; geocodering, "
    "met een terugval op AI-beeldanalyse (moondream2) wanneer dat onvoldoende resultaat geeft."
    "</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Settings sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Instellingen")

    api_key = st.text_input(
        "Anthropic API-sleutel",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        type="password",
        help="Optioneel. Gebruikt als Claude-terugval wanneer moondream2 faalt.",
    )
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key
        pl.ANTHROPIC_API_KEY = api_key

    pl.DISCREPANCY_THRESHOLD_KM = st.slider(
        "Afwijkingsdrempel (km)",
        min_value=0.1, max_value=20.0,
        value=pl.DISCREPANCY_THRESHOLD_KM,
        step=0.1,
        help="Afstand waarbij OCR en vision als tegenstrijdig worden beschouwd.",
    )

    always_vision = st.checkbox(
        "Altijd vision model uitvoeren",
        value=False,
        help="Voert beide methoden altijd uit, ook bij succesvolle OCR.",
    )

    st.markdown("---")
    st.markdown(
        "<small style='color:#6b7280'>"
        "moondream2 draait volledig lokaal — geen API-sleutel nodig.<br>"
        "Het model wordt automatisch gedownload bij eerste gebruik."
        "</small>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

uploaded_files = st.file_uploader(
    "Sleep bestanden hierheen of klik om te kiezen",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

run = st.button(
    f"Locatie bepalen ({len(uploaded_files)} bestand{'en' if len(uploaded_files) != 1 else ''})"
    if uploaded_files else "Locatie bepalen",
    disabled=not uploaded_files,
)

# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

_PILL = {
    "high":   ("pill-high",   "Hoge betrouwbaarheid"),
    "medium": ("pill-medium", "Gemiddelde betrouwbaarheid"),
    "low":    ("pill-low",    "Lage betrouwbaarheid"),
}


def render_result(title: str, r: pl.LocationResult) -> None:
    """Render a LocationResult inside a styled card."""
    pill_cls, pill_label = _PILL.get(r.confidence, _PILL["medium"])

    st.markdown(
        f'<div class="vg-card-header">'
        f'<span class="vg-card-title">📍 {title}</span>'
        f'<span class="{pill_cls}">{pill_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if r.location:
        st.markdown('<div class="vg-label">Locatie</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="vg-value">{r.location}</div><br>', unsafe_allow_html=True)

    if r.coordinates:
        st.markdown('<div class="vg-label">Coördinaten</div>', unsafe_allow_html=True)
        col_code, col_link = st.columns([3, 1])
        with col_code:
            st.code(f"{r.coordinates.lat:.6f}, {r.coordinates.lng:.6f}", language=None)
        with col_link:
            url = f"https://www.google.com/maps?q={r.coordinates.lat},{r.coordinates.lng}"
            st.markdown(
                f'<a href="{url}" target="_blank" style="display:inline-flex;align-items:center;'
                f'gap:5px;background:#1d6fa4;color:#fff;border-radius:4px;padding:7px 12px;'
                f'font-size:12px;font-weight:600;text-decoration:none;margin-top:4px">'
                f'Maps ↗</a>',
                unsafe_allow_html=True,
            )

    if r.features:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="vg-label">Herkende kenmerken</div>', unsafe_allow_html=True)
        tags = "".join(f'<span class="vg-tag">{f}</span>' for f in r.features)
        st.markdown(f'<div style="margin-top:5px">{tags}</div>', unsafe_allow_html=True)

    if r.reasoning:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="vg-label">Toelichting</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="vg-reasoning">{r.reasoning}</div>', unsafe_allow_html=True)

    if r.alternatives:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="vg-label">Alternatieve locaties</div>', unsafe_allow_html=True)
        for i, alt in enumerate(r.alternatives, 1):
            st.markdown(
                f'<div style="font-size:13px;color:#6b7280;padding:4px 0;'
                f'border-bottom:1px solid #e2e5e9">{i}. {alt}</div>',
                unsafe_allow_html=True,
            )

    if r.raw_ocr_text:
        with st.expander("Ruwe OCR-tekst"):
            st.text(r.raw_ocr_text[:2000])


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

if run and uploaded_files:
    for upload in uploaded_files:
        st.markdown(f"### {upload.name}")

        suffix = Path(upload.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.read())
            tmp_path = tmp.name

        with st.spinner("Analyseren…"):
            try:
                result = pl.process_file(tmp_path, always_run_vision=always_vision)
            except Exception as exc:
                st.error(f"Fout bij verwerking: {exc}")
                continue
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        # Discrepancy banner
        if result.discrepancy_km is not None:
            t = pl.DISCREPANCY_THRESHOLD_KM
            if result.discrepancy_flagged:
                st.markdown(
                    f'<div class="vg-warn">⚠️ <strong>Grote afwijking:</strong> '
                    f'{result.discrepancy_km:.2f} km verschil (drempel: {t:.1f} km). '
                    f'Valideer handmatig.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="vg-ok">✓ Methoden komen overeen — '
                    f'{result.discrepancy_km:.2f} km (onder drempel van {t:.1f} km).</div>',
                    unsafe_allow_html=True,
                )

        # Tabs
        tab_labels = ["Eindresultaat"]
        if result.ocr_result:
            tab_labels.append("OCR + Geocodering")
        if result.vision_result:
            tab_labels.append("AI-beeldanalyse")

        tabs = st.tabs(tab_labels)

        with tabs[0]:
            st.markdown('<div class="vg-card">', unsafe_allow_html=True)
            if result.final_result:
                render_result("Eindresultaat", result.final_result)
            else:
                st.warning("Geen locatie bepaald. Controleer de bestandskwaliteit.")
            st.markdown('</div>', unsafe_allow_html=True)

        for tab, (attr, title) in zip(
            tabs[1:],
            [("ocr_result", "OCR + Geocodering"), ("vision_result", "AI-beeldanalyse")],
        ):
            res = getattr(result, attr)
            if res:
                with tab:
                    st.markdown('<div class="vg-card">', unsafe_allow_html=True)
                    render_result(title, res)
                    st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")

    st.markdown(
        '<div class="vg-note"><strong style="color:#333">Werkwijze:</strong> '
        "EasyOCR extraheert straatnamen en adressen; Nominatim zet deze om naar coördinaten. "
        "Bij onvoldoende OCR-resultaat analyseert moondream2 de satellietbeelden lokaal. "
        "Coördinaten zijn schattingen — valideer met uw GIS-systeem.</div>",
        unsafe_allow_html=True,
    )
