# SPDX-License-Identifier: GPL-3.0-or-later
"""A workspace tab dedicated to BlendRelay.

Layout: a 3D Viewport with the BlendRelay sidebar open (every setting and tool)
next to the BlendRelay AI editor (activity and prompt). Blender has no API to
create a workspace layout directly, so it duplicates the current workspace and
rebuilds its areas with screen operators once the new workspace is active.

Blender keeps workspace tabs inside each .blend file, so the tab is added again
for every file that does not have it yet: at startup and after a file is loaded.
The window stays on the workspace it shows; the layout is built the first time
the tab is opened.
"""
import bpy
from bpy.app.handlers import persistent
from .ai_editor import TREE_ID
from .localization import tr

WORKSPACE_NAME = 'BlendRelay'
MARK = 'blendrelay_workspace'
AI_EDITOR_FACTOR = 0.42   # share of the width given to the AI editor
_pending = {'tries': 0, 'add_tries': 0}
_OWNER = object()   # Identifies this module's message-bus subscription.


def find_workspace():
    for workspace in bpy.data.workspaces:
        if workspace.get(MARK):
            return workspace
    return None


def is_active(context):
    """True when the window shows the BlendRelay workspace (the viewport HUD stays hidden there)."""
    workspace = getattr(context, 'workspace', None)
    try:
        return bool(workspace and workspace.get(MARK))
    except (AttributeError, ReferenceError, TypeError):
        return False


DOCK_LABELS = {'LEFT': 'Dock left', 'RIGHT': 'Dock right', 'TOP': 'Dock top', 'BOTTOM': 'Dock bottom'}
_dock_job = None


def dock_areas(window):
    """Only rearrange the intact two-area BlendRelay layout."""
    from . import ai_editor
    if not window or not window.workspace.get(MARK) or len(window.screen.areas) != 2:
        return None
    areas = list(window.screen.areas)
    chat = next((area for area in areas if ai_editor.is_ai_area(area)), None)
    viewport = next((area for area in areas if area.type == 'VIEW_3D'), None)
    return (viewport, chat) if viewport and chat else None


def dock_side(viewport, chat):
    if abs(chat.x - viewport.x) > 2:
        return 'RIGHT' if chat.x > viewport.x else 'LEFT'
    return 'TOP' if chat.y > viewport.y else 'BOTTOM'


def edge_at(window, x, y):
    areas = dock_areas(window)
    if not areas:
        return None
    left = min(area.x for area in areas)
    right = max(area.x + area.width for area in areas)
    bottom = min(area.y for area in areas)
    top = max(area.y + area.height for area in areas)
    distances = {'LEFT': x - left, 'RIGHT': right - x, 'BOTTOM': y - bottom, 'TOP': top - y}
    side = min(distances, key=distances.get)
    edge_width = min(130, max(45, min(right - left, top - bottom) * .12))
    return side if -20 <= distances[side] <= edge_width else None


def queue_dock(window, side):
    global _dock_job
    areas = dock_areas(window)
    if not areas or side not in DOCK_LABELS or _dock_job is not None:
        return False
    viewport, chat = areas
    if dock_side(viewport, chat) == side:
        return True
    _dock_job = (window, window.screen, side, viewport.spaces.active.show_region_ui)
    bpy.app.timers.register(_start_dock, first_interval=0)
    return True


def _start_dock():
    global _dock_job
    from . import ai_editor
    if _dock_job is None:
        return None
    window, screen, side, _ = _dock_job
    try:
        areas = dock_areas(window)
        if window.screen != screen or not areas or ai_editor._running():
            _dock_job = None
            return None
        viewport, chat = areas
        horizontal = side in {'TOP', 'BOTTOM'}
        span = (max(area.y + area.height for area in areas) - min(area.y for area in areas) if horizontal
                else max(area.x + area.width for area in areas) - min(area.x for area in areas))
        if span < (310 if horizontal else 480):
            ai_editor._flash(tr('The workspace is too small to dock here.'))
            _dock_job = None
            return None
        with bpy.context.temp_override(window=window, screen=screen, area=chat):
            if 'FINISHED' not in bpy.ops.screen.area_close():
                _dock_job = None
                return None
        bpy.app.timers.register(_split_dock, first_interval=.05)
    except (ReferenceError, RuntimeError, ValueError) as error:
        _dock_job = None
        print('[BlendRelay] Could not move chat:', error, flush=True)
    return None


def _split_dock():
    global _dock_job
    if _dock_job is None:
        return None
    window, screen, side, _ = _dock_job
    try:
        if window.screen != screen:
            return .15  # Finish after the user comes back to this workspace.
        if len(screen.areas) != 1:
            _dock_job = None
            return None
        viewport = screen.areas[0]
        horizontal = side in {'TOP', 'BOTTOM'}
        span = viewport.height if horizontal else viewport.width
        share = max(.32 if horizontal else .30, min(.46, (140 if horizontal else 255) / max(1, span)))
        low_edge = side in {'BOTTOM', 'LEFT'}
        direction = 'HORIZONTAL' if horizontal else 'VERTICAL'
        with bpy.context.temp_override(window=window, screen=screen, area=viewport):
            status = bpy.ops.screen.area_split(direction=direction, factor=share if low_edge else 1 - share)
        if 'FINISHED' in status:
            bpy.app.timers.register(_finish_dock, first_interval=.05)
        else:
            _dock_job = None
    except (ReferenceError, RuntimeError, ValueError) as error:
        _dock_job = None
        print('[BlendRelay] Could not split the workspace:', error, flush=True)
    return None


def _finish_dock():
    global _dock_job
    from . import ai_editor
    if _dock_job is None:
        return None
    window, screen, side, viewport_sidebar = _dock_job
    try:
        if window.screen != screen:
            return .15
        _dock_job = None
        if len(screen.areas) != 2:
            return None
        horizontal = side in {'TOP', 'BOTTOM'}
        low, high = sorted(screen.areas, key=lambda area: area.y if horizontal else area.x)
        chat, viewport = (low, high) if side in {'BOTTOM', 'LEFT'} else (high, low)
        with bpy.context.temp_override(window=window, screen=screen, area=chat):
            chat.ui_type = TREE_ID
            chat.spaces.active.node_tree = ai_editor._tree()
        ai_editor.set_sidebar(window, chat, False)
        ai_editor.set_sidebar(window, viewport, viewport_sidebar)
        for area in screen.areas:
            area.tag_redraw()
    except (ReferenceError, RuntimeError, ValueError) as error:
        _dock_job = None
        print('[BlendRelay] Could not place the chat:', error, flush=True)
    return None


def _close_other_areas(window, screen, keep):
    """Close every area but `keep`. Blender only closes an area that a neighbour can fill, so repeat."""
    for _ in range(12):
        others = [area for area in screen.areas if area != keep]
        if not others:
            return True
        closed = False
        for area in others:
            try:
                with bpy.context.temp_override(window=window, screen=screen, area=area):
                    if 'FINISHED' in bpy.ops.screen.area_close():
                        closed = True
                        break  # The area list changed.
            except RuntimeError:
                continue
        if not closed:
            return False
    return len(screen.areas) == 1


def build_layout(window, screen):
    areas = sorted(screen.areas, key=lambda area: area.width * area.height, reverse=True)
    keep = next((area for area in areas if area.type == 'VIEW_3D'), areas[0])
    _close_other_areas(window, screen, keep)
    with bpy.context.temp_override(window=window, screen=screen, area=keep):
        keep.type = 'VIEW_3D'
        bpy.ops.screen.area_split(direction='VERTICAL', factor=1.0 - AI_EDITOR_FACTOR)


def assign_areas(window, screen):
    """Second step: area positions are only updated after the split has been drawn."""
    left, right = sorted(screen.areas, key=lambda area: area.x)[:2]
    # Area and region changes need a window in context: from a timer there is none,
    # and Blender 5.2 crashes reading the active workspace of a null window.
    from . import ai_editor
    with bpy.context.temp_override(window=window, screen=screen, area=left):
        left.type = 'VIEW_3D'
    with bpy.context.temp_override(window=window, screen=screen, area=right):
        right.ui_type = TREE_ID
        try:
            right.spaces.active.node_tree = ai_editor._tree()
        except (AttributeError, RuntimeError):
            pass
    # Settings beside the viewport, nothing over the chat.
    ai_editor.set_sidebar(window, left, True)
    ai_editor.set_sidebar(window, right, False)
    for area in screen.areas:
        area.tag_redraw()


def select_sidebar_tab(window, screen):
    """Third step: a sidebar only knows its tabs after it has been drawn once."""
    from . import ai_editor
    for area in screen.areas:
        if ai_editor.is_ai_area(area):
            ai_editor.set_sidebar(window, area, False)  # Still closed once everything has been drawn.
        if area.type != 'VIEW_3D':
            continue
        for region in area.regions:
            if region.type == 'UI':
                try:
                    with bpy.context.temp_override(window=window, screen=screen, area=area, region=region):
                        region.active_panel_category = 'BlendRelay'
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    pass
                area.tag_redraw()


STEPS = (build_layout, assign_areas, select_sidebar_tab)


def _finish_layout():
    """Timer: wait until the new workspace is active in a window, then run each layout step on its own tick."""
    _pending['tries'] += 1
    for window in bpy.context.window_manager.windows:
        workspace = window.workspace
        stage = workspace.get('blendrelay_layout_stage', 0) if workspace.get(MARK) else None
        if stage is None or stage >= len(STEPS):
            continue
        try:
            STEPS[stage](window, window.screen)
        except Exception as error:  # A half-built layout still works; report and stop.
            print('[BlendRelay] Workspace layout could not be completed:', error, flush=True)
            stage = len(STEPS) - 1
        workspace['blendrelay_layout_stage'] = stage + 1
        return .15 if stage + 1 < len(STEPS) else None
    return .05 if _pending['tries'] < 60 else None


def _create(window):
    """A new workspace marked as BlendRelay's. Blender switches the window to it."""
    names = {item.name for item in bpy.data.workspaces}
    with bpy.context.temp_override(window=window):
        bpy.ops.workspace.duplicate()
    created = [item for item in bpy.data.workspaces if item.name not in names]
    if not created:
        raise RuntimeError('Blender did not create the workspace')
    workspace = created[0]
    workspace.name = WORKSPACE_NAME
    workspace[MARK] = True
    return workspace


def _build_when_shown():
    """Start building the layout if a window shows the tab and it has not been built yet."""
    for window in bpy.context.window_manager.windows:
        workspace = window.workspace
        if workspace and workspace.get(MARK) and workspace.get('blendrelay_layout_stage', 0) < len(STEPS):
            _pending['tries'] = 0
            if not bpy.app.timers.is_registered(_finish_layout):
                bpy.app.timers.register(_finish_layout, first_interval=.05)
            return


def open_workspace(context):
    window = context.window
    workspace = find_workspace() or _create(window)
    window.workspace = workspace
    _pending['tries'] = 0
    if workspace.get('blendrelay_layout_stage', 0) < len(STEPS) and not bpy.app.timers.is_registered(_finish_layout):
        bpy.app.timers.register(_finish_layout, first_interval=.05)
    return workspace


def _add_tab():
    """Timer: give this file its BlendRelay tab, without leaving the workspace the user is in."""
    _pending['add_tries'] += 1
    if bpy.app.background:
        return None
    windows = bpy.context.window_manager.windows
    if not windows:
        return .5 if _pending['add_tries'] < 20 else None   # Blender is still starting.
    _watch_tabs()
    if find_workspace():
        return None
    window = windows[0]
    shown = window.workspace
    try:
        _create(window)
    except RuntimeError as error:
        print('[BlendRelay] The BlendRelay tab could not be added:', error, flush=True)
        return None
    window.workspace = shown
    return None


def _add_tab_soon():
    _pending['add_tries'] = 0
    if not bpy.app.timers.is_registered(_add_tab):
        bpy.app.timers.register(_add_tab, first_interval=.6)


@persistent
def _after_load(*_):
    _add_tab_soon()


def _watch_tabs():
    """Build the layout when the tab is clicked. Subscriptions do not survive a file load, so this is repeated."""
    bpy.msgbus.clear_by_owner(_OWNER)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Window, 'workspace'), owner=_OWNER, args=(), notify=_build_when_shown)


_layout_jobs = {}


def _open_below(window, screen, preferred):
    from . import ai_editor, viewport_hud
    if window.screen != screen or any(ai_editor.ai_areas(screen)):
        return
    views = [area for area in screen.areas if area.type == 'VIEW_3D']
    viewport = next((area for area in views if area.as_pointer() == preferred), None)
    if viewport is None:
        viewport = max(views, key=lambda area: area.width * area.height, default=None)
    if viewport is None or viewport.height < 300 or viewport.width < ai_editor.MIN_WIDTH:
        ai_editor._flash(tr('The workspace is too small to dock here.'))
        return
    old_areas = {area.as_pointer() for area in screen.areas}
    share = max(.34, min(.48, 225 / viewport.height))
    # Restore the normal viewport tool header before Blender copies the area.
    viewport_hud._sync_viewport_input(window, restore=True)
    with bpy.context.temp_override(window=window, screen=screen, area=viewport):
        if 'FINISHED' not in bpy.ops.screen.area_split(direction='HORIZONTAL', factor=share):
            return
    split = next(area for area in screen.areas if area.as_pointer() not in old_areas)
    chat = min((viewport, split), key=lambda area: area.y)
    with bpy.context.temp_override(window=window, screen=screen, area=chat):
        chat.ui_type = TREE_ID
        chat.spaces.active.node_tree = ai_editor._tree()
    ai_editor.set_sidebar(window, chat, False)
    for area in screen.areas:
        area.tag_redraw()


def queue_layout_chat(window, preferred=None):
    if not window:
        return
    screen = window.screen
    key = screen.as_pointer()
    if key in _layout_jobs:
        return
    pointer = preferred.as_pointer() if preferred and preferred.type == 'VIEW_3D' else None

    def open_area():
        _layout_jobs.pop(key, None)
        try:
            _open_below(window, screen, pointer)
        except (ReferenceError, RuntimeError, ValueError) as error:
            print('[BlendRelay] Could not open chat below the viewport:', error, flush=True)

    _layout_jobs[key] = open_area
    bpy.app.timers.register(open_area, first_interval=.05)


class BR_OT_OpenLayoutChat(bpy.types.Operator):
    bl_idname = 'blendrelay.open_layout_chat'
    bl_label = 'Open BlendRelay Below'
    bl_description = 'Open the full chat under the 3D viewport in the current workspace'

    @classmethod
    def poll(cls, context):
        from . import ai_editor
        screen = context.screen
        return bool(context.window and screen and not any(ai_editor.ai_areas(screen))
                    and any(area.type == 'VIEW_3D' for area in screen.areas))

    def execute(self, context):
        queue_layout_chat(context.window, context.area)
        return {'FINISHED'}


def _viewport_chat_button(self, context):
    if not is_active(context) and BR_OT_OpenLayoutChat.poll(context):
        self.layout.operator(BR_OT_OpenLayoutChat.bl_idname, text='BlendRelay', icon='TRIA_DOWN')


class BR_OT_OpenWorkspace(bpy.types.Operator):
    bl_idname = 'blendrelay.open_workspace'
    bl_label = 'BlendRelay Workspace'
    bl_description = 'Open the BlendRelay workspace: the AI editor next to a 3D Viewport with every BlendRelay setting'

    def execute(self, context):
        try:
            open_workspace(context)
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class BR_OT_DockChat(bpy.types.Operator):
    bl_idname = 'blendrelay.dock_chat'
    bl_label = 'Dock chat'
    bl_options = {'INTERNAL'}

    side: bpy.props.EnumProperty(items=[(side, label, '') for side, label in DOCK_LABELS.items()])

    def execute(self, context):
        from . import ai_editor
        if ai_editor._running():
            self.report({'INFO'}, tr('Stop the task before moving the chat.'))
            return {'CANCELLED'}
        return {'FINISHED'} if queue_dock(context.window, self.side) else {'CANCELLED'}


class BLENDRELAY_MT_dock_position(bpy.types.Menu):
    bl_idname = 'BLENDRELAY_MT_dock_position'
    bl_label = 'Dock chat'

    def draw(self, context):
        areas = dock_areas(context.window)
        if not areas:
            return
        current = dock_side(*areas)
        for side, icon in (('LEFT', 'TRIA_LEFT'), ('RIGHT', 'TRIA_RIGHT'),
                           ('TOP', 'TRIA_UP'), ('BOTTOM', 'TRIA_DOWN')):
            row = self.layout.row()
            row.enabled = side != current
            row.operator(BR_OT_DockChat.bl_idname, text=tr(DOCK_LABELS[side]),
                         icon='CHECKMARK' if side == current else icon).side = side


def _menu(self, context):
    self.layout.separator()
    self.layout.operator(BR_OT_OpenWorkspace.bl_idname, text='BlendRelay Workspace', icon='WORKSPACE')


def register():
    for cls in (BR_OT_OpenWorkspace, BR_OT_OpenLayoutChat, BR_OT_DockChat, BLENDRELAY_MT_dock_position):
        bpy.utils.register_class(cls)
    for name in ('TOPBAR_MT_workspace_menu',):
        menu = getattr(bpy.types, name, None)
        if menu:
            menu.append(_menu)
    bpy.types.VIEW3D_HT_header.append(_viewport_chat_button)
    if _after_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_after_load)
    _add_tab_soon()


def unregister():
    global _dock_job
    _dock_job = None
    bpy.types.VIEW3D_HT_header.remove(_viewport_chat_button)
    for timer in _layout_jobs.values():
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    _layout_jobs.clear()
    for timer in (_finish_layout, _add_tab, _start_dock, _split_dock, _finish_dock):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if _after_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_after_load)
    bpy.msgbus.clear_by_owner(_OWNER)
    for name in ('TOPBAR_MT_workspace_menu',):
        menu = getattr(bpy.types, name, None)
        if menu:
            try:
                menu.remove(_menu)
            except ValueError:
                pass
    for cls in (BLENDRELAY_MT_dock_position, BR_OT_DockChat, BR_OT_OpenLayoutChat, BR_OT_OpenWorkspace):
        bpy.utils.unregister_class(cls)
