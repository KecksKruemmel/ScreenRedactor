<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/brand/banner-still.webp">
  <img src="docs/brand/banner.webp" width="100%" alt="ScreenRedactor">
</picture>


![Windows 10 | 11](https://img.shields.io/badge/Windows-10%20%7C%2011-1fc98a?style=flat-square&labelColor=0c0b10&logoColor=white)
![Runs locally](https://img.shields.io/badge/OCR-runs%20locally-1fc98a?style=flat-square&labelColor=0c0b10&logoColor=white)

Hides passwords, tokens and personal data while you stream or share your screen.
ScreenRedactor captures your screen, reads it with local text recognition and sends a censored copy to a virtual camera. In OBS, Discord, Teams or Zoom you pick that camera instead of the raw screen.

<p align="center">
  <a href="https://github.com/KecksKruemmel/ScreenRedactor/archive/refs/heads/main.zip"><img src="docs/brand/dl_mint.webp" height="46" alt="Download"></a>
  <a href="https://discord.gg/bPB3p9ranD"><img src="docs/brand/discord.webp" height="46" alt="Discord"></a>
</p>

## What gets hidden

| Type | Examples |
| --- | --- |
| Passwords and tokens | `Password`, `Token`, `API key`, `Bearer`, `PIN`, and the value next to or below the label |
| API keys | OpenAI / Anthropic `sk-…`, GitHub `ghp_…`, Slack `xox…`, AWS `AKIA…`, Google `AIza…`, Discord bot tokens, JWTs (also when the OCR misreads a character) and any long random token mixing letters and digits |
| Contact data | e-mail addresses, phone numbers |
| Money | IBANs (also when the text recognition misreads a digit), credit card numbers (Luhn check) |
| Network | IPv4 addresses |
| Your own terms | your real name, street, city … (settings field *Eigene Begriffe*, tolerant to small OCR errors) |

Misspelled or leetspeak versions such as `Pa55w0rd` or `t0ken` are caught as well.

## Safety delay

Without a delay, new text would be visible until the recognition has read it. ScreenRedactor holds the stream back by a configurable safety delay (default 400 ms), so every frame is checked before it goes out. If text scrolls during that time, every position it had stays covered.

The window shows how long it takes from a change on screen until it is recognised. If that gets longer than the delay, a warning appears. Raise the delay then, or pick a smaller model.

## Performance

- Only the parts of the screen that changed are read, at full resolution. Typing in a field is recognised in about 10 to 50 ms. A full scan runs every 4 seconds as a safety net.
- Text recognition runs in its own process, so it never makes the stream stutter.
- Capturing and sending run in parallel.
- The ScreenRedactor window hides itself from screen capture. Viewers do not see it, and its own log cannot trigger new detections.

Measured on a 2560×1440 screen (Ryzen 7 7800X3D): 25 to 30 FPS, typical recognition 10 to 50 ms, full scan about 250 ms.

## Curtain

The *Vorhang* switch turns the whole output black instantly, for example while you open a password manager.

## Installation

You need Windows 10 or 11, Python 3.10+ and OBS Studio installed (it brings the *OBS Virtual Camera* driver; OBS itself does not have to run).

```bat
git clone https://github.com/KecksKruemmel/ScreenRedactor.git
cd ScreenRedactor
start_screen_redactor.bat
```

The batch file creates its own Python environment in `.venv`, installs the pinned packages from `requirements.txt` and starts the app. Your global Python stays untouched.
Then select *OBS Virtual Camera* as your camera in Discord, Teams or Zoom, or add it as a *Video Capture Device* in OBS.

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
| OCR max. Breite | image width for the full scan; changed areas are always read at full resolution |
| OCR alle N Frames | how often the screen is checked for changes |
| Modus | `black` box or `blur` |
| Modell | `tiny` (default, fastest), `small`, `medium`. Larger models are slower and only rarely more accurate on screen text |
| Stil, Theme | *Normal* with 12 color themes or *Retro* with 6 housings |
| Sprache der App | German, English, French, Spanish, Polish, Turkish, or the language of Windows |
| Lesesprache | language code of the text, e.g. `de` or `en`; the model reads all Latin-script languages |
| GPU (DirectML) | off by default: on many PCs the CPU is faster for these small models (measured: AMD RX 7900 XTX 2× slower than the CPU) |
| Sicherheitsverzögerung | see above, 0 to 2000 ms |
| Eigene Begriffe | comma-separated words that are always hidden |

Settings are saved in `%APPDATA%\ScreenRedactor\settings.json`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Orange warning *OBS Virtual Camera ist kaputt* / no picture in Discord or OBS | The camera driver points to an uninstalled OBS. Reinstall OBS Studio. |
| Status *fehler* right after start | Delete `.venv` and run `start_screen_redactor.bat` again. |
| Recognition slower than the safety delay | Use model `tiny`, turn GPU off, or raise the delay. |

## Privacy

Everything runs on your PC. Screen content is never saved or sent anywhere; the OCR models are downloaded once on first start.

ScreenRedactor lowers the risk of leaking data on stream, but it cannot guarantee that nothing slips through. Text the recognition cannot read (very small, rotated, inside images) is not hidden. For anything critical, use the curtain.

## Development

```bat
.venv\Scripts\python tests\test_core.py
.venv\Scripts\python tests\test_pipeline.py
```

`test_core` covers the detection rules, label/value pairing, change areas and the safety delay. `test_pipeline` runs the real capture loop with a simulated screen, camera and OCR: an API key that appears mid-stream must never reach the camera, and a small change must be read from a crop instead of a full scan.

Built with Python, OpenCV, RapidOCR (ONNX Runtime / DirectML), mss, pyvirtualcam, CustomTkinter, PyInstaller.

## License

ScreenRedactor is free software under the [GNU General Public License v2](LICENSE), the license of its dependency pyvirtualcam.

## Support

Questions, bugs or ideas? Join the [Kecks Support Discord](https://discord.gg/bPB3p9ranD). ScreenRedactor has its own forum there, plus update notifications for new versions and private tickets.
