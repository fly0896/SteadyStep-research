"""Run a local HTTP smoke test with no external services."""
import importlib.util
import json
import sys
import threading
from pathlib import Path
from urllib.request import Request, urlopen

APP = Path(__file__).resolve().parents[1] / "app"


def main():
    sys.path.insert(0, str(APP))
    spec = importlib.util.spec_from_file_location("steadystep_app", APP / "server.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.KEYS.update({key: "" for key in app.SECRET_NAMES})
    with app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(origin, timeout=5) as response:
                assert b"SteadyStep" in response.read()
            with urlopen(origin + "/research.json", timeout=5) as response:
                aggregate = json.load(response)
                row, = [row for row in aggregate if row["capacity"] == 20]
                assert round(row["frozen"], 2) == 31.33
                assert round(row["updated"], 2) == 38.10
            with urlopen(origin + "/sw.js", timeout=5) as response:
                cache = response.read().decode()
            assets = json.loads(cache.split("const ASSETS = ", 1)[1].split(";", 1)[0])
            for asset in assets:
                with urlopen(origin + asset, timeout=5) as response:
                    assert response.status == 200
            example = next(iter(app.EXAMPLES))
            request = Request(origin + "/api/topic", json.dumps({"example": example}).encode(),
                              {"Content-Type": "application/json", "Origin": origin})
            with urlopen(request, timeout=5) as response:
                assert json.load(response) == {"topic": example, "provider": "Local library"}
        finally:
            server.shutdown()
            thread.join()
    print("SteadyStep homepage, aggregate data, offline assets and local topic endpoint passed.")


if __name__ == "__main__":
    main()
