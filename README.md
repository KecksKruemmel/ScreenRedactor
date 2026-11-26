# ScreenRedactor

[![Discord](https://img.shields.io/badge/Discord-Support-e0a458?style=flat&logo=discord&logoColor=white)](https://discord.gg/bPB3p9ranD)
![Windows 10 | 11](https://img.shields.io/badge/Windows-10%20%7C%2011-4c8df6?style=flat)
![Runs locally](https://img.shields.io/badge/OCR-runs%20locally-3fcf8e?style=flat)

**Stream and share your screen without leaking passwords, tokens or personal data.**
ScreenRedactor captures your screen, reads it with local text recognition and sends a censored copy to a virtual camera. In OBS, Discord, Teams or Zoom you pick that camera instead of the raw screen.

## What gets hidden

| Type | Examples |
| --- | --- |
| Passwords and tokens | `Password`, `Token`, `API key`, `Bearer`, `PIN` – **and the value next to or below the label** |
| API keys | OpenAI / Anthropic `sk-…`, GitHub `ghp_…`, Slack `xox…`, AWS `AKIA…`, Google `AIza…`, Discord bot tokens, JWTs |
| Contact data | e-mail addresses, phone numbers |
| Money | IBANs (also when the text recognition misreads a digit), credit card numbers (Luhn check) |
| Network | IPv4 addresses |
| Your own terms | your real name, street, city … (settings field *Eigene Begriffe*, tolerant to small OCR errors) |

Misspelled or leetspeak versions such as `Pa55w0rd` or `t0ken` are caught as well.

## Safety delay

Text recognition takes 100–500 ms. Without a delay, new text would be visible for that long before the black box appears. ScreenRedactor therefore holds the stream back by a configurable **safety delay** (default 400 ms): every frame is checked before it goes out. If text scrolls during that time, every position it had stays covered.

The window shows the measured OCR time. If it gets longer than the delay, a warning appears – raise the delay or pick a smaller model.

## Curtain

The **Vorhang** switch turns the whole output black instantly, for example while you open a password manager.

## Installation

You need Windows 10 or 11, Python 3.10+ and a virtual camera driver (the **OBS Virtual Camera** that comes with OBS Studio is enough).

```bat
git clone https://github.com/KecksKruemmel/ScreenRedactor.git
cd ScreenRedactor
start_screen_redactor.bat
```

The batch file installs the packages (with DirectML for GPU acceleration), checks the GPU and starts the app.
Then select **OBS Virtual Camera** as your camera in Discord, Teams or Zoom, or add it as a *Video Capture Device* in OBS.

### Standalone EXE

```bat
build_screen_redactor_exe.bat
```

The app is then in `dist\ScreenRedactor\ScreenRedactor.exe`; the target PC needs no Python.

## Settings

| Setting | Meaning |
| --- | --- |
| Monitor | which screen is captured (1 = primary) |
| FPS | frames per second of the virtual camera |
| OCR max. Breite | image width used for text recognition; smaller is faster, larger finds smaller text |
| OCR alle N Frames | how often text recognition runs; unchanged screens are skipped automatically |
| Modus | `black` box or `blur` |
| Modell | `tiny`, `small`, `medium` – speed versus accuracy |
| GPU-Beschleunigung | DirectML on any DirectX 12 GPU, falls back to CPU |
| Sicherheitsverzögerung | see above, 0–2000 ms |
| Eigene Begriffe | comma-separated words that are always hidden |

Settings are saved in `%APPDATA%\ScreenRedactor\settings.json`.

## Privacy

Everything runs on your PC. Screen content is never saved or sent anywhere; the OCR models are downloaded once on first start.

ScreenRedactor lowers the risk of leaking data on stream – it is not a guarantee. Text the recognition cannot read (very small, rotated, inside images) is not hidden. For anything critical, use the curtain.

## Development

```bat
python tests\test_core.py
python -m pip install numpy opencv-python-headless
python tests\test_pipeline.py
```

`test_core` covers the detection rules, label/value pairing and the safety delay. `test_pipeline` runs the real capture loop with a simulated screen and camera and checks that nothing sensitive leaves before the OCR has seen it.

**Tech:** Python, OpenCV, RapidOCR (ONNX Runtime / DirectML), mss, pyvirtualcam, CustomTkinter, PyInstaller.

## Support

Questions, bugs or ideas? Join the [Kecks Support Discord](https://discord.gg/bPB3p9ranD). ScreenRedactor has its own forum there, plus update notifications for new versions and private tickets.
