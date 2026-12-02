import threading
import time
import uvicorn
import webview
from main import app

def start_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")

if __name__ == "__main__":
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()
    time.sleep(1.5)

    webview.create_window(
        title="AI 12-Point Student Scorecard & Development System",
        url="http://127.0.0.1:8000",
        width=1360,
        height=820,
        resizable=True
    )
    webview.start()
