"""What song is playing, from MPRIS (the media-player D-Bus interface).

Spotify, browsers, Telegram, VLC, mpv (with mpris) and most Linux players publish their
current track over MPRIS. ``NowPlaying`` polls it once a second in a background thread
using ``busctl`` (part of systemd). No pygame here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from dataclasses import dataclass

MPRIS_PREFIX = "org.mpris.MediaPlayer2."


@dataclass(frozen=True)
class Track:
    title: str
    artist: str
    player: str

    def __str__(self) -> str:
        return f"{self.title} — {self.artist}" if self.artist else self.title or "untitled"


def parse_metadata(metadata: dict, player: str) -> tuple[str, str]:
    """``(title, artist)`` from an MPRIS ``Metadata`` dict as ``busctl --json`` prints it."""

    def value(key, default):
        return metadata.get(key, {}).get("data", default)

    artists = value("xesam:artist", [])
    artist = ", ".join(artists) if isinstance(artists, list) else str(artists)
    title = value("xesam:title", "") or player.removeprefix(MPRIS_PREFIX)
    return title, artist


def _busctl(*args: str):
    out = subprocess.run(["busctl", "--user", "--json=short", *args], capture_output=True, text=True, timeout=2)
    return json.loads(out.stdout)["data"] if out.returncode == 0 and out.stdout else None


def _player_property(player: str, name: str):
    return _busctl("get-property", player, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player", name)


class NowPlaying:
    """Keeps ``track`` up to date with the song playing on this computer.

    A playing player wins over a paused one, and the last song stays current while nothing
    plays, so pausing doesn't wipe the drawing.
    """

    POLL = 1.0  # seconds

    def __init__(self) -> None:
        self.track: Track | None = None
        self.status = "looking for a music player…"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="now-playing", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        if shutil.which("busctl") is None:
            self.status = "needs busctl (systemd) to ask players what's playing"
            return
        while not self._stop.is_set():
            try:
                self._poll()
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                self.status = f"couldn't ask players what's playing: {exc}"
            self._stop.wait(self.POLL)

    def _poll(self) -> None:
        names = _busctl("call", "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "ListNames")
        players = sorted(n for n in (names[0] if names else []) if n.startswith(MPRIS_PREFIX))
        statuses = {p: _player_property(p, "PlaybackStatus") for p in players}
        player = next((p for p in players if statuses[p] == "Playing"), None)
        if player is None:
            if self.track is None:
                self.status = "no music player found" if not players else "nothing playing yet"
            return
        track = Track(*parse_metadata(_player_property(player, "Metadata") or {}, player), player)
        if track != self.track:
            self.track = track
            self.status = ""
