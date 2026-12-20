import asyncio
import tempfile
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from better_sound import CAT, render, SR


async def smoke():
    with tempfile.TemporaryDirectory() as folder:
        params = StdioServerParameters(
            command="better-sound-mcp", env={"BETTER_SOUND_DIR": folder}
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            result = await client.call_tool("search", {"prompt": "gold coin pickup"})
            assert "loot" in result.content[0].text
            result = await client.call_tool("generate", {"preset": "loot", "speed": 2})
            assert not result.isError
            audio = read(next(Path(folder).glob("*.wav")))[1]
            assert len(audio) == round(SR * 1.35 / 2)
            result = await client.call_tool("browse", {"query": "footstep snow"})
            assert "footstep-snow/natural" in result.content[0].text
            result = await client.call_tool(
                "compose",
                {
                    "seconds": 1.2,
                    "layers": [
                        {"source": "footstep-snow/natural"},
                        {"source": "kick", "at": 0.15},
                    ],
                },
            )
            assert not result.isError, result
            assert read(result.content[0].text)[1].shape == (57600, 2)
            result = await client.call_tool(
                "compose",
                {
                    "seconds": 2,
                    "layers": [
                        {
                            "source": "traffic/motor",
                            "motion": {
                                "speed_mps": 20,
                                "distance_m": 4,
                                "closest_s": 1,
                            },
                        }
                    ],
                },
            )
            assert not result.isError, result
            assert read(result.content[0].text)[1].shape == (96000, 2)
            result = await client.call_tool(
                "music", {"genre": "phonk", "seconds": 6, "seed": 2}
            )
            assert not result.isError, result
            assert "phonk" in result.content[0].text


def check_motion():
    from better_sound.motion import travel, Motion

    t = np.arange(3 * SR) / SR
    x = np.column_stack([np.sin(2 * np.pi * 1000 * t)] * 2)

    def moving(speed, d):
        return travel(x, Motion(speed_mps=speed, distance_m=d, closest_s=1.5))

    y = moving(30, 4)
    np.testing.assert_allclose(y, moving(-30, 4)[:, ::-1], atol=1e-9)
    assert np.std(moving(0, 8)) < 0.55 * np.std(moving(0, 4))
    a, b = y[SR // 2 : SR], y[2 * SR : 5 * SR // 2]
    assert a[:, 0].std() > a[:, 1].std() and b[:, 0].std() < b[:, 1].std()

    def peak(z):
        return np.argmax(abs(np.fft.rfft(z.mean(1) * np.hanning(len(z))))) * SR / len(z)

    assert 1080 < peak(a) < 1110 and 906 < peak(b) < 935
    print("Motion check", peak(a), peak(b), "Hz")


if __name__ == "__main__":
    check_motion()
    asyncio.run(smoke())
    for key, row in CAT.items():
        rate, audio = read(f"samples/{key}.wav")
        assert rate == SR and audio.shape == (round(SR * float(row[2])), 2)
        assert 0 < np.abs(audio.astype(float)).max() < 27000
        assert not audio[[0, -1]].any()
        np.testing.assert_allclose(audio, render(key), atol=1)
    from better_sound.studio import BANK, ROOT, Layer, mix

    import json

    from better_sound.texture import synth, PROFILES

    assert len(BANK) == 1848
    for k in PROFILES:
        x = synth(k + "/natural", 42)
        assert np.isfinite(x).all() and abs(x).max() > 0
    a = synth("footstep-snow/natural", 77)
    assert np.array_equal(a, synth("footstep-snow/natural", 77))
    assert not np.array_equal(a, synth("footstep-snow/natural", 78))
    assert not list(ROOT.rglob("*.ogg"))
    for score in Path("scores").glob("*.json"):
        spec = json.loads(score.read_text())
        y = mix([Layer(**l) for l in spec["layers"]], spec["seconds"], spec["room"], 42)
        assert len(y) == round(SR * spec["seconds"]) and abs(y).max() == 26028
        np.testing.assert_allclose(y, read("samples/" + score.stem + ".wav")[1], atol=2)
    train = json.loads(Path("scores/platform.json").read_text())["layers"]
    hits = [e["at"] for e in train if e["source"] == "rail/joint"]
    assert len(hits) == 20 and hits == sorted(hits)
    np.testing.assert_allclose(np.diff(hits)[::2], 2.45 / 22, atol=0.00011)
    road = json.loads(Path("scores/asphalt.json").read_text())["layers"]
    spray = [e["at"] for e in road if e["source"] == "traffic/spray"]
    np.testing.assert_allclose(
        np.diff(spray)[::2], [2.64 / 18, 2.89 / 15], atol=0.00011
    )
    from better_sound.music import GENRES, song

    for g in GENRES:
        a, info = song(g, 12, seed=7)
        assert a.shape == (12 * SR, 2) and abs(a).max() <= 29200, g
        assert not a[[0, -1]].any() or abs(a[-1]).max() < 50
        np.testing.assert_allclose(a, read(f"samples/music-{g}.wav")[1], atol=1)
    b, info = song("rap", 20, bpm=90, key="F#m", seed=3, loop=True)
    assert info["genre"] == "boombap" and info["key"] == "F#m"
    assert abs(len(b) / SR - info["bars"] * 4 * 60 / 90) < 1e-3
    assert np.array_equal(b, song("boombap", 20, bpm=90, key="F#m", seed=3, loop=True)[0])
    site = json.loads(Path("site/samples.json").read_text())
    assert {s["file"] for s in site} == {f"samples/{p.name}" for p in Path("samples").glob("*.wav")}
    print("MCP, source bank, music, previews and site passed")
