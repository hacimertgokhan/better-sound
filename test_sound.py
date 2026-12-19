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


if __name__ == "__main__":
    asyncio.run(smoke())
    for key, row in CAT.items():
        rate, audio = read(f"samples/{key}.wav")
        assert rate == SR and audio.shape == (round(SR * float(row[2])), 2)
        assert 0 < np.abs(audio.astype(float)).max() < 27000
        assert not audio[[0, -1]].any()
        np.testing.assert_allclose(audio, render(key), atol=1)
    print("MCP and all previews passed")
