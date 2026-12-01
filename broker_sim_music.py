"""The broker replay's music player: turns a YouTube, YouTube Music or Apple Music link into that service's own embedded player, and remembers the link between sessions (broker_sim_music.json).
It starts with DEFAULT_LINK until another link is pasted. Only the two services' official player addresses are ever embedded: anything else is refused."""
import json
import os
import re
from urllib.parse import parse_qs, quote, urlencode, urlsplit

SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "broker_sim_music.json")
DEFAULT_LINK = "https://www.youtube.com/watch?v=vd0Kp3ocXRM"          # the song the player starts with (the user's choice)
YOUTUBE = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com", "www.youtube-nocookie.com", "youtu.be"}
APPLE = {"music.apple.com", "embed.music.apple.com"}
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
LIST_ID = re.compile(r"[A-Za-z0-9_-]{10,}")
APPLE_PATH = re.compile(r"/[a-z]{2}/(album|playlist|song|station|music-video)/(?:[^/]+/)?[A-Za-z0-9._-]+/?")
ASK = "Paste a link from YouTube, YouTube Music or Apple Music (Share, then Copy link)."


def _seconds(text: str) -> int:
    """'90', '90s' or '1m30s' -> 90."""
    if re.fullmatch(r"\d+s?", text or ""):
        return int(text.rstrip("s"))
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text or "")
    return sum(int(v or 0) * f for v, f in zip(m.groups(), (3600, 60, 1))) if m else 0


def player(link: str) -> dict:
    """{'url': the embedded player's address, 'height': pixels, 'service': 'YouTube' | 'Apple Music', 'what': 'video' | 'playlist' | 'song' | ...}. Raises ValueError saying what to paste instead."""
    text = (link or "").strip()
    code = re.search(r"<iframe[^>]*\ssrc=[\"']([^\"']+)[\"']", text, re.IGNORECASE)          # the services' "copy embed code" works too
    if code:
        text = code.group(1)
    if not re.match(r"[a-z]+://", text, re.IGNORECASE):
        text = "https://" + text
    try:
        parts = urlsplit(text.replace("&amp;", "&"))
        host = (parts.hostname or "").lower()
    except ValueError:
        raise ValueError(ASK) from None
    if parts.scheme.lower() not in ("http", "https") or host not in YOUTUBE | APPLE:
        raise ValueError(ASK)
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    return _youtube(host, parts.path, query) if host in YOUTUBE else _apple(parts.path, query)


def _youtube(host: str, path: str, query: dict) -> dict:
    pieces = [p for p in path.split("/") if p]
    video = None
    if host == "youtu.be" and pieces:
        video = pieces[0]
    elif path.rstrip("/") == "/watch":
        video = query.get("v")
    elif len(pieces) == 2 and pieces[0] in ("shorts", "live", "embed") and pieces[1] != "videoseries":
        video = pieces[1]
    if video is not None and not VIDEO_ID.fullmatch(video):
        raise ValueError("That YouTube link has no readable video in it. " + ASK)
    playlist = query.get("list")
    private = bool(playlist) and (playlist.startswith("RD") or playlist in ("LL", "WL", "LM"))          # mixes, liked videos, watch later: YouTube does not play these in an embedded player
    if private or (playlist and not LIST_ID.fullmatch(playlist)):
        playlist = None
    if video is None and playlist is None:
        raise ValueError("YouTube mixes, 'Liked videos' and 'Watch later' cannot be played here: paste one video or a playlist you made." if private
                         else "Paste a link to a video or a playlist (not a channel or a search page).")
    options = {}
    if playlist:
        options["list"] = playlist
    start = _seconds(query.get("t") or query.get("start") or "")
    if video and start:
        options["start"] = start
    url = "https://www.youtube-nocookie.com/embed/" + (video or "videoseries") + (("?" + urlencode(options)) if options else "")
    return {"url": url, "height": 190, "service": "YouTube", "what": "playlist" if playlist else "video"}


def _apple(path: str, query: dict) -> dict:
    if path.startswith("/library/"):
        raise ValueError("A link into your own library cannot be embedded. In Apple Music, share the playlist, album or song and paste that link.")
    if not APPLE_PATH.fullmatch(path):
        raise ValueError("Paste a link to an Apple Music song, album, playlist or station (not an artist or a search page).")
    what = APPLE_PATH.fullmatch(path).group(1)
    url = "https://embed.music.apple.com" + quote(path.rstrip("/"), safe="/%._-")
    track = query.get("i", "")
    if what == "album" and track.isdigit():
        url, what = url + "?i=" + track, "song"
    return {"url": url, "height": 175 if what in ("song", "station", "music-video") else 330, "service": "Apple Music", "what": what,
            "page": url.replace("https://embed.", "https://", 1)}          # the same music on Apple Music's own site, for the "open" button


def autoplay(playing: dict, muted: bool = False) -> str:
    """The player's address set to start by itself (`playing` = what player() returned). Only YouTube's player can: Apple's waits for its play button. `muted` is for testing without sound."""
    if playing["service"] != "YouTube":
        return playing["url"]
    return playing["url"] + ("&" if "?" in playing["url"] else "?") + "autoplay=1&enablejsapi=1" + ("&mute=1" if muted else "")


# A browser may hold back sound until the page has had a click. This script runs in the app's page: if the YouTube player has not started by itself, it is told to play as soon as the page has been
# clicked anywhere (the replay included). Once it has played it is left alone, so pausing it stays paused.
START_ON_FIRST_CLICK = """<script>
(function () {
  if (window.brokerMusicStarter) return;
  window.brokerMusicStarter = true;
  const YOUTUBE = "https://www.youtube-nocookie.com";
  const started = new WeakSet(), tries = new WeakMap();
  const players = () => Array.from(document.querySelectorAll('iframe[src^="' + YOUTUBE + '/embed/"][src*="enablejsapi=1"]'));
  const send = (frame, message) => frame.contentWindow && frame.contentWindow.postMessage(JSON.stringify(message), YOUTUBE);
  window.addEventListener("message", (event) => {
    if (event.origin !== YOUTUBE) return;
    let data;
    try { data = JSON.parse(event.data); } catch (e) { return; }
    if (!data || !data.info || data.info.playerState !== 1) return;          // 1 = playing
    for (const frame of players()) if (frame.contentWindow === event.source) started.add(frame);
  });
  setInterval(() => {
    for (const frame of players()) {
      if (started.has(frame)) continue;
      send(frame, { event: "listening", id: "broker-music", channel: "widget" });          // asks the player to report whether it is playing
      const clicked = navigator.userActivation && navigator.userActivation.hasBeenActive, done = tries.get(frame) || 0;
      if (clicked && done < 12) { send(frame, { event: "command", func: "playVideo", args: [] }); tries.set(frame, done + 1); }
    }
  }, 800);
})();
</script>"""


def load(path: str = SAVE_FILE) -> str:
    """The link to start with: the one used last time, or the default song when no other was chosen."""
    try:
        with open(path, encoding="utf-8") as f:
            link = json.load(f).get("link", "")
    except (OSError, ValueError, AttributeError):
        return DEFAULT_LINK
    return link.strip() if isinstance(link, str) and link.strip() else DEFAULT_LINK


def save(link: str, path: str = SAVE_FILE) -> None:
    """Remembers the chosen link; '' (and the default song itself) means: no choice of one's own."""
    link = (link or "").strip()
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"link": "" if link == DEFAULT_LINK else link}, f)
    except OSError:
        pass          # the player still works; the link is just not remembered
