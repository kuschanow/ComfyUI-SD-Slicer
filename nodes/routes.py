"""SD-Slicer HTTP endpoints for the JS UI.

Registered on import. If the ComfyUI server is unavailable (e.g. when running
tests outside ComfyUI) we silently skip registration.
"""

from .core import LATEST_BLOCKS

try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.get("/sd_slicer/blocks/{node_id}")
    async def _sd_slicer_blocks(request):
        node_id = request.match_info.get("node_id", "")
        return web.json_response(LATEST_BLOCKS.get(str(node_id), []))

except Exception:
    # Outside the ComfyUI environment — the endpoint is not needed.
    pass