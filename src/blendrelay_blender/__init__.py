# SPDX-License-Identifier: GPL-3.0-or-later
"""BlendRelay MCP Blender extension. Importing this module does not register UI."""
from .version import __version__, VERSION, VERSION_TUPLE

bl_info = {
    "name": "BlendRelay MCP",
    "author": "BlendRelay MCP contributors",
    "version": VERSION_TUPLE,
    "blender": (4, 5, 0),
    "location": "3D View > Sidebar > BlendRelay",
    "description": "General-purpose AI agent control for Blender through MCP",
    "category": "3D View",
}

def register():
    from . import asset_check, bridge_ui as ui, game_assets, localization, scene_references
    localization.register()
    try:
        scene_references.register()
        ui.register()
        game_assets.register()
        asset_check.register()
    except Exception:
        localization.unregister()
        raise

def unregister():
    from . import asset_check, bridge_ui as ui, game_assets, localization, scene_references
    try:
        asset_check.unregister()
        game_assets.unregister()
        ui.unregister()
        scene_references.unregister()
    finally:
        localization.unregister()
