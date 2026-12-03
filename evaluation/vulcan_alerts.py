"""Optional Telegram alerts; credentials never enter the saved run config."""

import argparse
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.request


_CREDENTIALS_PATH = Path(__file__).resolve().parents[1] / ".runtime" / "vulcan-telegram.json"


def _credentials():
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if token is not None or chat is not None:
        return token or "", chat or ""
    try:
        config = json.loads(_CREDENTIALS_PATH.read_text())
        return config["bot_token"], str(config["chat_id"])
    except (OSError, ValueError, KeyError, TypeError):
        return "", ""


def _send(token, chat, message, *, silent=False):
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps({"chat_id": chat, "text": message[:4000],
                         "disable_notification": bool(silent)}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        if not json.load(response).get("ok"):
            raise RuntimeError("Telegram rejected the alert")


class VulcanAlerts:
    def __init__(self, host, job_ids, *, cluster_name="Vulcan"):
        self._token, self._chat = _credentials()
        self._prefix = f"HierDiscover on {socket.gethostname()} — {cluster_name} {host}, jobs {job_ids}"
        self._tag = cluster_name.lower()
        self._lock = threading.Lock()
        self._last_log = {}
        self._last_alert = {}
        self._queue = Queue(maxsize=8)
        self._thread = None
        self._closed = False
        if self._token and self._chat:
            self._thread = threading.Thread(target=self._deliver, daemon=True)
            self._thread.start()
        else:
            print(f"[{self._tag}] Phone alerts disabled; configure Telegram credentials to enable them.",
                  file=sys.stderr, flush=True)

    def bind_run(self, run_dir):
        with self._lock:
            self._prefix += f"\nRun: {Path(run_dir).name}"

    def report(self, category, message, *, error_key=None):
        best = category == "best"
        recovered = category.endswith("_recovered")
        marker = "🟢" if best else ("🔵" if recovered else "🔴")
        silent = best or recovered
        key = (category, error_key)
        now = time.monotonic()
        with self._lock:
            if self._closed:
                return
            if now - self._last_log.get(key, -float("inf")) >= 30:
                print(f"[{self._tag}] {message}", file=sys.stderr, flush=True)
                self._last_log[key] = now
            self._last_log = {key: sent for key, sent in self._last_log.items() if now - sent < 30}
            if self._thread is None:
                return
            self._last_alert = {key: sent for key, sent in self._last_alert.items() if now - sent < 300}
            if not best and key in self._last_alert:
                return
            try:
                self._queue.put_nowait((f"{marker} {self._prefix}\n{message}", silent))
                if not best:
                    self._last_alert[key] = now
            except Full:
                pass

    def _deliver(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            message, silent = item
            try:
                _send(self._token, self._chat, message, silent=silent)
            except Exception as error:
                # Exception URLs can contain the bot token. Never print them.
                status = f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
                print(f"[{self._tag}] Telegram alert delivery failed ({status}); evaluation recovery continues.",
                      file=sys.stderr, flush=True)

    def fatal(self, error):
        """Fatal run errors can arrive after the evaluator queue has closed."""
        if not self._token or not self._chat:
            return
        try:
            _send(self._token, self._chat,
                  f"🔴 {self._prefix}\nRUN FAILED\n{type(error).__name__}: {error}", silent=False)
        except Exception as failure:
            status = f"HTTP {failure.code}" if isinstance(failure, urllib.error.HTTPError) else type(failure).__name__
            print(f"[{self._tag}] Fatal-error Telegram alert delivery failed ({status}).",
                  file=sys.stderr, flush=True)

    def close(self, *, wait=False):
        with self._lock:
            if self._thread is None:
                self._closed = True
                return
            if not self._closed:
                self._closed = True
                try:
                    self._queue.put_nowait(None)
                except Full:
                    try:
                        self._queue.get_nowait()
                    except Empty:
                        pass
                    self._queue.put_nowait(None)
        self._thread.join(timeout=12 if wait else 0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send a Telegram test notification without SSH or a model")
    parser.add_argument("--test", action="store_true", required=True)
    parser.parse_args()
    token, chat = _credentials()
    if not token or not chat:
        raise SystemExit("Configure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or .runtime/vulcan-telegram.json")
    try:
        _send(token, chat, "🔵 HierDiscover: Telegram alerts are connected. This is your test notification.",
              silent=True)
    except Exception as error:
        status = f"HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else type(error).__name__
        raise SystemExit(f"Telegram test failed ({status}); token was not printed") from None
    print("Telegram test notification delivered.")
