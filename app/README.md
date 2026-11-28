# SteadyStep mobile web prototype

Run `python app/server.py --open` from the repository root with Python 3.11 or later. The application uses the browser and the Python standard library for the check-in, fictional examples, source library and assessment-capacity explorer. A recent browser with speech synthesis support can read cards aloud. The packaged screenshots use the wide-screen device preview.

For optional local English microphone recognition, run `python app/setup_voice.py` from the active Python environment. It installs Vosk and downloads the model specified in that script. Then restart the server and grant browser microphone permission. Browsers usually require a secure context for microphone access. The loopback URL qualifies in supported browsers. Optional cloud features may be configured via the environment variable names in `server.py` or the interactive `--keys` command. Keep such credentials in the server process, outside the repository. The cloud endpoints process a predefined help topic or fixed library text. Raw microphone audio is sent only to this local instance.

The walkthrough uses a fictional case and aggregate research results. Use the instance locally for research demonstration.
