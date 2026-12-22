"""HealthVision AI launcher.

Run the app from the project root:

    .\\.venv\\Scripts\\python.exe app.py

The Flask application lives in `backend/app.py`.
"""

from backend.app import app  # noqa: F401  (re-exported for `flask --app app` and tests)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
