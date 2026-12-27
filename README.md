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

Only pictures the recognition has read go out. When something on screen changes, the stream keeps showing the last checked picture until the changed area has been read, so new text never appears uncovered while the recognition is still working. If the recognition hangs, the picture freezes. If it fails, the output turns black.

On top of that every checked picture waits for the safety delay (default 400 ms), so a hit found a moment later still covers the pictures before it.

The price is smoothness: large moving areas such as videos, games or fast scrolling only update as often as the recognition can read them, which can mean one picture per second or less. ScreenRedactor is made for desktop, code and browser work, not for streaming games. The window shows how long recognition takes and tells you when it takes longer than the delay.

## Performance

- Only the changed parts of the screen are read, with a wide margin so that labels and whole lines are included. Everything is read at full resolution.
- As a safety net, a static screen is re-read in strips, one strip every 4 seconds.
- Text recognition runs in its own process.
- Capturing and sending run in parallel.
- The ScreenRedactor window hides itself from screen capture. Viewers do not see it, and its own log cannot trigger new detections.

## Curtain

The *Vorhang* switch turns the whole output black instantly, for example while you open a password manager. After you open it again, the output stays black until a new picture has been read. Nothing from the time behind the curtain is sent.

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
| Monitor | which screen is captured (1 = primary, 0 = all). A screen that is not connected gives an error |
| FPS | frames per second of the virtual camera |
| OCR alle N Frames | how often the screen is checked for changes; 1 is smoothest, higher values save CPU and lower the picture rate |
| Modus | `black` box or `blur` |
| Modell | `tiny` (default, fastest), `small`, `medium`. Larger models are slower and only rarely more accurate on screen text |
| Theme | 12 color themes, light and dark |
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
| The picture stutters | Large moving areas take time to read. Use model `tiny`, turn GPU off, or close videos and animations on the captured screen. |

## Privacy

Everything runs on your PC. Screen content is never saved or sent anywhere; the OCR models are downloaded once on first start.

ScreenRedactor lowers the risk of leaking data on stream, but it cannot guarantee that nothing slips through. Text the recognition cannot read (very small, rotated, inside images) is not hidden. For anything critical, use the curtain.

## Development

```bat
.venv\Scripts\python tests\test_core.py
.venv\Scripts\python tests\test_pipeline.py
```

`test_core` covers the detection rules, label/value pairing, change areas and the safety delay. `test_pipeline` runs the real capture loop with a simulated screen, camera and OCR: an API key that appears mid-stream must never reach the camera, even with slow recognition, a mirrored picture or right after the curtain.

Built with Python, OpenCV, RapidOCR (ONNX Runtime / DirectML), mss, pyvirtualcam, CustomTkinter, PyInstaller.

## License

ScreenRedactor is free software under the [GNU General Public License v2](LICENSE), the license of its dependency pyvirtualcam.

## Support

Questions, bugs or ideas? Join the [Kecks Support Discord](https://discord.gg/bPB3p9ranD). ScreenRedactor has its own forum there, plus update notifications for new versions and private tickets.
