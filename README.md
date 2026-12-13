# Tommy-like AI Chatbot

This is an advanced AI chatbot inspired by Jarvis from Iron Man. It uses speech recognition with Whisper (supports multiple languages), NLP with spaCy, and can control your laptop system and access the internet.

## Features
- Speech recognition in multiple languages (auto-detected)
- Text-to-speech responses with female voice (Zira)
- NLP for command understanding
- System control: open apps, shutdown, restart
- Internet access: web search and search-result comparison
- Smart screen automation: mouse/keyboard control, auto form filling, WhatsApp messaging, screenshot with OCR analysis
- Real-time data: weather, news, stock prices, cryptocurrency prices
- Local conversation fallback using spaCy; no paid AI API calls
- Optional Anthropic Claude conversation mode
- No-key online weather (Open-Meteo) and news headlines (BBC World RSS)
- Free/community data sources for stock and cryptocurrency lookups
- GUI interface with chat display and controls (Send, Text, Voice, Conversation/Command Mode)
- Database learning for custom commands
- Multilingual support (English, Hindi, Bengali)

## Requirements
- Python 3.13 (tested)
- Microphone
- Internet for speech recognition and searches

## Installation
1. Install dependencies: `pip install -r requirements.txt`
2. Download spaCy model: `python -m spacy download en_core_web_sm`
3. Install Tesseract OCR: Download from https://github.com/UB-Mannheim/tesseract/wiki and add to PATH
4. Run: `python main.py`

## Free online data

- Weather uses Open-Meteo geocoding and forecast endpoints; no API key is required.
- Headlines come from the BBC World News RSS feed; no API key is required. Follow the publisher's RSS reuse terms.
- Stock lookup uses the community-maintained `yfinance` package; it is not an official Yahoo Finance API and availability or terms may change.
- Cryptocurrency lookup uses CoinGecko's public endpoint, which may be rate-limited.
- Search results use the `googlesearch-python` package, not an official Google Search API.
- General chat uses local spaCy rules unless Anthropic Claude is configured.

Free endpoints have usage limits and are not guaranteed production services. Check each provider's current terms before commercial deployment.

## Anthropic Claude API

1. Copy `.env.example` to `.env`.
2. Set `ANTHROPIC_API_KEY` to your Anthropic API key.
3. Optionally set `ANTHROPIC_MODEL` and `ANTHROPIC_MAX_TOKENS`.
4. Install dependencies and run `python main.py`.

Use **Conversation Mode** to ask Claude questions. If no key is configured or the API fails, the chatbot falls back to its local spaCy responses and clearly reports that Claude is unavailable.

## Usage
- Speak commands in English, Hindi and Bengali:
  - English: "What is the time?", "Open Calculator", "Search for Python", "Shutdown", "Move mouse to 100 200", "Click", "Type hello world", "Fill form", "Send WhatsApp to 1234567890 message Hello", "Take screenshot", "Analyze screenshot", "Weather in London", "Latest news", "Stock price of AAPL", "What's Bitcoin price?", "Tell me a joke"
  - Hindi: "समय बताओ", "नोटपैड खोलो", "कैलकुलेटर खोलो", "खोजो"
  - Bengali: "সময় বলো", "নোটপ্যাড খুলো", "ক্যালকুলেটর খুলো", "অনুসন্ধান করুন"
- UI mode buttons:
  - use **Conversation Mode** for local spaCy responses
  - use **Command Mode** for deterministic system operations
  - you can also say "switch to conversation mode" or "switch to command mode"
- Say "Exit" to quit.

## Emotion Detector

The `emotion_detector.py` module trains a 1D CNN on RAVDESS emotion audio files.

1. Install ML dependencies: `pip install -r requirements.txt`
2. Download and verify RAVDESS speech audio: `python prepare_emotion_training.py`
3. Train: `python emotion_detector.py train --dataset emotion_training --epochs 200`
4. Predict: `python emotion_detector.py predict --folder TestFiles`
5. Record and predict: `python emotion_detector.py record --duration 0.5`

Training creates `best_initial_model.weights.h5`, `classes.npy`, `feature_mean.npy`, and `feature_std.npy`. The three NumPy feature files are required for prediction; the model files should be distributed through Git LFS or GitHub Releases if they exceed repository size limits.

## Note
For system commands, ensure permissions. Unknown online queries open a Google search in the browser. The app does not require paid API keys.