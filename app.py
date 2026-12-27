"""Gunicorn entry point: `gunicorn app:app` on Render."""

import os

from real_estate.web import create_app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
