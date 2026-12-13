"""Run in an isolated foreground Blender with --enable-event-simulate.

Pass an empty disposable directory after --. Two viewports use different
backgrounds so a screenshot of the incorrect one changes the sampled color.
"""
import os
from pathlib import Path
import sys
import traceback

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blendrelay_blender import bridge_ui, register
from blender_isolation import isolate

output = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
output.mkdir(parents=True, exist_ok=True)
state = {}


def step(callback):
    def run():
        try:
            callback()
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
    return run


def event(kind, value, point=None):
    x, y = point or state['start']
    state['window'].event_simulate(type=kind, value=value, x=x, y=y)


def attachment_paths():
    return bridge_ui.reference_images(state['scene'])


@step
def start():
    isolate()
    context = bpy.context
    context.preferences.filepaths.use_auto_save_temporary_files = False
    bridge_ui.refresh_models_async = lambda: None
    bridge_ui._viewport_attachment_folder = lambda _scene: output
    register()
    if bpy.app.timers.is_registered(bridge_ui.timer):
        bpy.app.timers.unregister(bridge_ui.timer)
    area = next(area for area in context.screen.areas if area.type == 'VIEW_3D')
    window = context.window
    with context.temp_override(window=window, area=area):
        assert bpy.ops.screen.area_split(direction='VERTICAL', factor=.32) == {'FINISHED'}
    state.update(window=window, scene=context.scene)
    bpy.app.timers.register(prepare_views, first_interval=.4)


@step
def prepare_views():
    small, big = sorted((area for area in state['window'].screen.areas if area.type == 'VIEW_3D'),
                        key=lambda area: area.width)
    assert big.width > small.width > 160
    for area, color in ((small, (.70, .03, .03)), (big, (.02, .68, .03))):
        space = area.spaces.active
        space.show_region_ui = False
        space.show_region_toolbar = False
        space.overlay.show_overlays = False
        space.show_gizmo = False
        space.shading.background_type = 'VIEWPORT'
        space.shading.background_color = color
        space.region_3d.view_distance = 40
        area.tag_redraw()
    state.update(small=small, big=big)
    bpy.app.timers.register(arm, first_interval=.7)


def arm_capture():
    area = state['big']
    region = next(region for region in area.regions if region.type == 'WINDOW')
    with bpy.context.temp_override(window=state['window'], area=area, region=region):
        assert bpy.ops.blendrelay.capture_viewport_region('EXEC_DEFAULT') == {'FINISHED'}


@step
def arm():
    region = next(region for region in state['small'].regions if region.type == 'WINDOW')
    start = (region.x + 22, region.y + round(region.height * .65))
    state.update(start=start, end=(start[0] + 110, start[1] + 64))
    arm_capture()
    bpy.app.timers.register(drag, first_interval=.35)


@step
def drag():
    event('MOUSEMOVE', 'NOTHING')
    event('LEFTMOUSE', 'PRESS')
    event('MOUSEMOVE', 'NOTHING', state['end'])
    event('LEFTMOUSE', 'RELEASE', state['end'])
    bpy.app.timers.register(check_attachment, first_interval=.65)


@step
def check_attachment():
    path, = attachment_paths()
    image = bpy.data.images.load(path, check_existing=False)
    try:
        width, height = image.size
        assert 1.65 < width / height < 1.80, (width, height)
        pixel = (width * (height // 2) + width // 2) * 4
        red, green, blue, _ = image.pixels[pixel:pixel + 4]
        assert red > 3 * max(green, blue), (red, green, blue)
    finally:
        bpy.data.images.remove(image)
    state['path'] = path
    assert not list(output.glob('*.capture.png'))
    assert state['scene'].blendrelay_codex_prompt == ''
    arm_capture()
    bpy.app.timers.register(cancel_capture, first_interval=.35)


@step
def cancel_capture():
    event('MOUSEMOVE', 'NOTHING')
    event('LEFTMOUSE', 'PRESS')
    event('MOUSEMOVE', 'NOTHING', state['end'])
    event('ESC', 'PRESS')
    bpy.app.timers.register(check_cancel, first_interval=.35)


@step
def check_cancel():
    assert attachment_paths() == [state['path']]
    print('PASS cropped the smaller viewport and kept the draft unchanged on cancel', flush=True)
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(start, first_interval=.35)
