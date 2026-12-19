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


if __name__ == "__main__":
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
    print("MCP, source bank and previews passed")
