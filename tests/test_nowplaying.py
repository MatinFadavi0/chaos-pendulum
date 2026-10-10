from chaos_pendulum.nowplaying import Track, parse_metadata


def test_parses_mpris_metadata_as_busctl_prints_it():
    metadata = {
        "xesam:artist": {"type": "as", "data": ["Justin Bieber", "Chance The Rapper"]},
        "xesam:title": {"type": "s", "data": "Confident"},
        "mpris:artUrl": {"type": "s", "data": "https://i.scdn.co/image/abc"},
    }
    assert parse_metadata(metadata, "org.mpris.MediaPlayer2.spotify") == ("Confident", "Justin Bieber, Chance The Rapper")
    # Untitled tracks fall back to the player's name.
    assert parse_metadata({}, "org.mpris.MediaPlayer2.vlc") == ("vlc", "")
    assert str(Track("Confident", "Justin Bieber", "p")) == "Confident — Justin Bieber"
