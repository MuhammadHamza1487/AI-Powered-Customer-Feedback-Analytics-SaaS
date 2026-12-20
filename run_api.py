"""Serve the Flask API with a production WSGI server."""
import logging

from waitress import serve

from feedback_analytics import config
from feedback_analytics.api import create_app

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app = create_app()
    print(f"API listening on http://{config.API_HOST}:{config.API_PORT}", flush=True)
    serve(app, host=config.API_HOST, port=config.API_PORT, threads=8)
