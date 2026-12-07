import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

app = FastAPI()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            print("Received data", data)
    except WebSocketDisconnect:
        print("Disconnected gracefully")
    except Exception as e:
        print("Exception:", repr(e))

if __name__ == "__main__":
    import threading
    import time
    def run_server():
        uvicorn.run(app, host="127.0.0.1", port=9999, log_level="critical")
    t = threading.Thread(target=run_server, daemon=True)
    t.start()
    time.sleep(1)

    import websockets
    async def client():
        async with websockets.connect("ws://127.0.0.1:9999/ws") as ws:
            pass # disconnect immediately
    asyncio.run(client())
    time.sleep(1)
