# Traffic Locatie Inferentie Tekeningen

Automatische bepaling van verkeersomleggingslocaties via OCR, geocodering en AI-beeldanalyse.

## Overzicht

Dit project analyseert verkeersomleggingstekeningen (PDF of afbeelding) en bepaalt de geografische locatie via:

1. **OCR** → Tekst wordt uit de tekening gehaald met EasyOCR
2. **Geocodering** → Adressen worden omgezet naar coördinaten (Nominatim)
3. **AI-Beeldanalyse** → Kunstmatige intelligentie analyseert de afbeelding wanneer OCR onvoldoende resultaat geeft
4. **Vergelijking** → Loggen wanneer OCR en vision-resultaten sterk afwijken

## Functies

- Ondersteunt PDF en afbeeldingsformaten (PNG, JPG, WEBP)
- Geen Tesseract-installatie vereist (pure pip-afhankelijkheden)
- Locale vision-modellen (geen API-sleutel nodig)
- Fallback op Claude Sonnet (optioneel, met API-sleutel)
- Web UI via Streamlit
- Batch-verwerking via CLI
- JSON-outputexport voor verdere verwerking
- Herkenning van Nederlandse adressen, postcodes en steden

## Vereisten

### Systeemvereisten
- Python 3.8+
- pip (Python package manager)

### Python-afhankelijkheden
```bash
pip install easyocr pillow pypdf geopy transformers torch torchvision streamlit anthropic
```