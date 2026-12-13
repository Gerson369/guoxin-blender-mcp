# SPDX-License-Identifier: GPL-3.0-or-later
"""The BlendRelay AI editor: a chat interface in Blender's editor-type menu.

Blender's Python API cannot add new editor types, but every registered node-tree
type is listed in the editor-type menu. BlendRelay registers one and draws a chat
over the node editor's canvas: a centred conversation, a composer that grows with
the prompt, and chips that open Blender's own menus for the agent and model.
Input is handled by the viewport HUD's modal operator, which calls handle_event.
"""
import math
from pathlib import Path
import re
import queue
import threading
import time
import uuid
import bpy
from .localization import simplified_chinese, tr, tr_template
import gpu
from gpu_extras.batch import batch_for_shader
from . import agent_stream, chat_images, chat_store, conversation, native_composer, scene_references, setup_check
from . import viewport_hud as hud
from .prompt_editor import wrap_lines

TREE_ID = 'BlendRelayAITreeType'
TREE_NAME = 'BlendRelay AI'
ITEM_LIMIT = 600
MIN_WIDTH = 240  # Narrowest canvas the chat is drawn in, before UI scale.
CHAT_WIDTH = 760
CHAT_INSET = 12
COMPOSER_TOOLBAR_HEIGHT = 40
COMPOSER_PANEL = (0.16, 0.18, 0.21, 1.0)

STATE = {
    'handler': None,
    'native': None,
    'native_area': None,
    'native_owner': None,
    'native_scene': None,
    'native_rect': None,
    'native_visible': False,
    'native_menu': False,
    'bounds': {},        # region pointer -> hit boxes of the last draw
    'payload': {},       # click key -> data (suggestion text, text to copy)
    'hover': None,
    'dock_drag': None,
    'rewrite_job': None,
    'queued_followups': [],
    'rewrite_originals': {},
    'text_selection': None,
    'followup_job': None,
    'followups': None,
    'pressed': None,     # the control the mouse button went down on
    'scroll': 0.0,       # pixels scrolled up from the newest message
    'scroll_drag': None, # {'region', 'grab'} while the conversation's scrollbar is held
    'content_h': 0.0,
    'expanded': set(),   # tool groups the user opened
    'areas': set(),      # AI areas already seen by the timer
    'sidebars': set(),   # AI areas whose sidebar was open at the last tick
    'lightbox': None,    # {'paths', 'index', 'region'} while a picture is shown large
    'history': None,     # what the History menu lists, read once when it opens
}
_items = []
_turn = {'start': 0.0, 'usage': '', 'open': False, 'checkpoint': '', 'thinking': ''}
_lock = threading.Lock()

# A calm neutral dark theme with one accent, close to Blender's own greys.
BG = (0.105, 0.110, 0.120, 1.0)
SURFACE = (0.150, 0.157, 0.172, 1.0)
SURFACE_HI = (0.200, 0.210, 0.228, 1.0)
BORDER = (0.255, 0.268, 0.292, 1.0)
TEXT = (0.900, 0.912, 0.930, 1.0)
MUTED = (0.600, 0.620, 0.660, 1.0)
FAINT = (0.430, 0.450, 0.490, 1.0)
ACCENT = (0.250, 0.700, 1.000, 1.0)
BUBBLE = (0.180, 0.200, 0.240, 1.0)
GOOD = (0.400, 0.850, 0.600, 1.0)
BAD = (1.000, 0.470, 0.470, 1.0)
TOOL = (0.700, 0.690, 0.920, 1.0)
WHITE = (1.0, 1.0, 1.0, 1.0)

SUGGESTIONS = (
    'Create a low-poly tree with a few rocks around it',
    'Light the selected object like a studio product shot',
    'Give the selected object a worn metal material',
    'Describe what is in this scene',
)


class BlendRelayAITree(bpy.types.NodeTree):
    """A chat with your AI agent, working in this scene"""
    bl_idname = TREE_ID
    bl_label = TREE_NAME
    bl_icon = 'SHADERFX'
    bl_use_group_interface = False  # No node-group socket panels in the sidebar.


# ── Conversation ─────────────────────────────────────────────────────────────

def _duration(seconds):
    seconds = max(0, int(round(seconds)))
    return f'{seconds}s' if seconds < 60 else f'{seconds // 60}m {seconds % 60:02d}s'


def _user_item(text, images, scene_refs):
    return dict(kind='user', text=text, images=images, scene_refs=list(scene_refs))


def add_activity(text, kind='text', images=None, label='', ref='', current=None, *, scene_refs=()):
    """Add an event of an agent run to the conversation. Safe to call from any thread.

    Kinds: user (with the image files and scene references sent along), text (anything the agent says: a
    note while it works, or its answer), final (the run's last answer; skipped when
    already shown), tool and tool_error (`text` is the tool's name, `label` what the
    agent said the call is for, `ref` names the call so that a later tool_label or
    tool_error can add to it), thinking (the agent is reasoning and has nothing to show
    yet; `text` is the token count so far, 'on', or empty when it is over), image (pictures
    the agent looked at,
    in `images`), usage, status, error, checkpoint (the scene version saved before this
    turn, which its Undo restores), end / failed / stopped to close a turn, and saved
    (the scene version written after a finished turn, counted in the chat's disk use).
    `current`, when given, is asked inside the lock whether the run is still the active one.
    """
    text = str(text or '').strip()
    paths = [str(path) for path in (images or ()) if path]
    now = time.time()
    with _lock:
        if current is not None and not current():
            return  # A stopped run: its last lines are only logged.
        if kind == 'thinking':
            # Arrives many times a minute and is not part of the conversation: nothing to save.
            _turn['thinking'] = text if _turn['open'] else ''
            return
        if kind not in ('usage', 'tool_label', 'checkpoint', 'saved'):
            _turn['thinking'] = ''  # It said or did something.
        if kind == 'user':
            if not text:
                return
            _items.append(_user_item(text, paths, scene_refs))
            _turn.update(start=now, usage='', open=True, checkpoint='')
            STATE['scroll'] = 0.0
            STATE['followup_job'] = None
            STATE['followups'] = None
        elif kind == 'checkpoint':
            if _turn['open']:
                _turn['checkpoint'] = text
        elif kind == 'saved':
            # The checkpoint written after a finished run belongs to the turn that just closed.
            footer = next((item for item in reversed(_items) if item['kind'] == 'footer'), None)
            if footer is None or not text or _turn['open']:
                return
            footer['saved'] = text
        elif kind == 'image':
            if not _turn['open']:
                return  # A capture for another MCP client, not for this conversation.
            shown = set()
            for item in reversed(_items):
                if item['kind'] == 'user':
                    break
                if item['kind'] == 'images':
                    shown.update(item['paths'])
            paths = [path for path in dict.fromkeys(paths) if path not in shown]
            if paths:
                _items.append(dict(kind='images', paths=paths))
        elif kind in ('text', 'final'):
            if not text:
                return
            for item in reversed(_items):
                if item['kind'] == 'user':
                    break
                if item['kind'] == 'text' and (item['text'] == text or (kind == 'final' and text in item['text'])):
                    return
            _items.append(dict(kind='text', text=text))
        elif kind in ('tool', 'tool_error', 'tool_label'):
            label = str(label or '').strip()
            known = None
            if ref:
                for item in reversed(_items):
                    if item['kind'] == 'user':
                        break
                    if item['kind'] == 'tool' and item.get('ref') == ref:
                        known = item
                        break
            if known is not None:
                # More about a call that is already shown: what it is for, or that it failed.
                if label and not known.get('label'):
                    known['label'] = label
                if kind == 'tool_error':
                    known['ok'] = False
            elif text and kind != 'tool_label':
                _items.append(dict(kind='tool', text=text, label=label, ref=str(ref or ''), ok=kind == 'tool'))
        elif kind == 'usage':
            if text:
                _turn['usage'] = text
        elif kind in ('end', 'failed', 'stopped', 'paused'):
            if not _turn['open']:
                return
            took = _duration(now - _turn['start'])
            label = {'end': f'Finished in {took}', 'failed': f'Failed after {took}',
                     'stopped': f'Stopped after {took}',
                     'paused': tr('Paused · reopen this project to continue')}[kind]
            if _turn['usage']:
                label += ' · ' + _turn['usage']
            _items.append(dict(kind='footer', text=label, state=kind, checkpoint=_turn['checkpoint']))
            _turn['open'] = False
        elif kind == 'error':
            if text:
                _items.append(dict(kind='error', text=text))
        else:
            if text and not (_items and _items[-1]['kind'] == 'status' and _items[-1]['text'] == text):
                _items.append(dict(kind='status', text=text))
        _trim()
        _chat.update(dirty=True, changed=now)


def _trim():
    """Keep the chat under ITEM_LIMIT items without losing a turn. Call with _lock held.

    The chat is saved as it is here, so whole turns (and their Undo checkpoints) must stay:
    the tool rows and pictures of earlier turns go first, oldest first. Only a chat that is
    still too long after that loses its oldest turns, whole, from a message on.
    """
    excess = len(_items) - ITEM_LIMIT
    if excess <= 0:
        return
    last_user = max((index for index, item in enumerate(_items) if item['kind'] == 'user'), default=0)
    kept = []
    for index, item in enumerate(_items):
        if excess > 0 and index < last_user and item['kind'] in ('tool', 'images'):
            excess -= 1
            continue
        kept.append(item)
    if len(kept) > ITEM_LIMIT:
        starts = [index for index, item in enumerate(kept) if item['kind'] == 'user']
        cut = next((index for index in starts if len(kept) - index <= ITEM_LIMIT), starts[-1] if starts else 0)
        kept = kept[cut:]
    _items[:] = kept


def clear_activity():
    with _lock:
        _items.clear()
        _turn.update(start=0.0, usage='', open=False, checkpoint='', thinking='')
    STATE['scroll'] = 0.0
    STATE['expanded'].clear()
    STATE['payload'].clear()
    STATE['lightbox'] = None


def turns_after(version_id):
    """How many later turns go too when the turn that started from this checkpoint is undone."""
    with _lock:
        live = [item for item in _items if item['kind'] == 'footer' and not item.get('undone')]
    for index, item in enumerate(live):
        if item.get('checkpoint') == version_id:
            return len(live) - index - 1
    return 0


def mark_undone(version_id, saved=True, other_scenes=(), from_copy=False, replace=''):
    """The scene went back to this checkpoint: mark its turn, and every later one, as undone."""
    with _lock:
        found = False
        for item in _items:
            if item['kind'] == 'footer':
                found = found or item.get('checkpoint') == version_id
                if found:
                    item['undone'] = True
        if found:
            if saved:
                note = ', and your file is saved that way.'
            elif other_scenes:
                note = ('. The whole file went back, its other scenes too, so it is open as a working copy and '
                        'your file is unchanged: keep it with "Replace" in the BlendRelay panel if that is what you want.')
            elif from_copy:
                note = ('. This was already a working copy, so it opened as another one and your file is unchanged: '
                        'keep it with "Replace" in the BlendRelay panel if that is what you want.')
            elif replace:
                note = (f'. It is open as a working copy and {replace} is unchanged: keep it with '
                        f'"Replace {replace}" in the BlendRelay panel if that is what you want.')
            else:
                note = '. It is open as a working copy: use File > Save As to keep it under your own file name.'
            _items.append(dict(kind='status', text='Undone. The scene is back to how it was before that message' + note))
            _chat.update(dirty=True, changed=time.time())
    STATE['scroll'] = 0.0
    tag_redraw()
    return found


def activity():
    with _lock:
        return list(_items)


def tool_name(item):
    """A tool call as the chat words it: what the agent said it is for, else the tool's name."""
    return item.get('label') or tr(agent_stream.tool_title(item['text']))


def thinking():
    """'' unless the agent is reasoning right now; then how much so far ("10,600 tokens"), or 'on'."""
    value = _turn.get('thinking') or ''
    return tr('{count} tokens', count=f'{int(value):,}') if value.isdigit() else value


def current_step():
    """What the agent is doing right now: its newest tool call, until it says or does something else."""
    if thinking():
        return tr('Thinking')
    with _lock:
        for item in reversed(_items):
            if item['kind'] == 'tool':
                return tool_name(item)
            if item['kind'] != 'images':
                break
    return ''


# ── Saved chats ──────────────────────────────────────────────────────────────
# The conversation belongs to the scene. It is written to the scene's BlendRelay data
# folder shortly after it changes, and read back when that scene is opened again.
_chat = {'id': '', 'key': None, 'folder': '', 'created': 0.0, 'dirty': False, 'changed': 0.0, 'saved': 0.0}


def _chat_place(scene):
    """The scene's identity and its chat folder; ('', None) for a scene no agent has worked in."""
    key = scene.get('blendrelay_workspace_id') if scene else ''
    if not (isinstance(key, str) and re.fullmatch(r'[0-9a-f]{32}', key)):
        return '', None
    from . import bridge_ui
    data = bridge_ui.STATE.get('root') or getattr(scene, 'blendrelay_runtime_dir', '') or bridge_ui.default_root()
    return key, Path(data).resolve() / 'workspaces' / key / 'chats'


def _sessions_path():
    return Path(_chat['folder']).parent / 'conversations' / 'state.json'


def _save_chat():
    """Write the conversation to its scene's folder. Main thread only."""
    if not (_chat['dirty'] and _chat['folder']):
        return
    with _lock:
        items = chat_store.clean(_items)
        checkpoint = _turn['checkpoint'] if _turn['open'] else ''
    now = time.time()
    try:
        if items:
            if not _chat['id']:
                _chat.update(id=chat_store.new_id(), created=now)
            chat_store.save(_chat['folder'], _chat['id'], items, _chat['created'],
                            conversation.load(_sessions_path()), checkpoint, now)
        else:
            chat_store.set_current(_chat['folder'], '')
    except (OSError, ValueError) as error:
        print('[BlendRelay] The chat could not be saved:', error, flush=True)
    _chat.update(dirty=False, saved=now)


def _show_chat(key, folder, data):
    """Replace the conversation on screen with a saved one, or with an empty one."""
    items = list(data['items']) if data else []
    if data and data.get('interrupted'):
        # Blender closed, or another file was opened, while the agent was still working.
        items.append(dict(kind='footer', text=tr('Interrupted'), state='paused', checkpoint=data.get('checkpoint', '')))
    with _lock:
        _items[:] = items
        _turn.update(start=0.0, usage='', open=False, checkpoint='', thinking='')
    _chat.update(id=data['id'] if data else '', key=key, folder=str(folder) if folder else '',
                 created=data.get('created', 0.0) if data else 0.0, dirty=False)
    STATE['scroll'] = 0.0
    STATE['expanded'].clear()
    STATE['payload'].clear()
    STATE['lightbox'] = None
    STATE['text_selection'] = None
    STATE['followup_job'] = None
    STATE['followups'] = None
    tag_redraw()


def _sync_chat(scene):
    """Follow the open scene: load its chat when the scene changes, save the chat when it changed."""
    from . import bridge_ui, general
    try:
        # A copied scene gets its own identity, and its own chat.
        general.separate_copied_scenes(bridge_ui.STATE.get('root') or getattr(scene, 'blendrelay_runtime_dir', ''))
    except (AttributeError, RuntimeError):
        pass
    key, folder = _chat_place(scene)
    if key != _chat['key']:
        # A task belongs to its scene: stop it first, so that its turn closes in its own chat.
        # One that has just ended is wrapped up first, so its answer lands in its own chat.
        bridge_ui.check_agent()
        bridge_ui.stop_run_if_scene_changed()
        with _lock:
            started = bool(_items)
        if _chat['key'] == '' and key and started:
            # The scene got its identity with its first message: this chat is that scene's.
            _chat.update(key=key, folder=str(folder), dirty=True)
        else:
            with _lock:
                if _turn['open']:
                    # Its run was stopped when the other file opened; the turn ends in its own chat.
                    _items.append(dict(kind='footer', text=tr('Interrupted · another scene was opened'),
                                       state='stopped', checkpoint=_turn['checkpoint']))
                    _turn.update(open=False, thinking='')
                    _chat.update(dirty=True, changed=time.time())
            _save_chat()  # Into the folder of the scene that was open until now.
            _show_chat(key, folder, chat_store.current(folder) if folder else None)
    if _chat['dirty']:
        now = time.time()
        if not _turn['open'] or now - _chat['changed'] > .8 or now - _chat['saved'] > 5.0:
            _save_chat()


def shown_chat():
    """The identity of the scene whose chat is on screen ('' for a scene without one)."""
    return _chat['key'] or ''


def follow_scene(scene):
    """Show `scene`'s chat now, rather than at the next tick. Main thread only."""
    _sync_chat(scene)


def reserve_turn_chat():
    if not _chat['id']:
        _chat.update(id=chat_store.new_id(), created=time.time())
    return _chat['id']


def persist_recoverable_turn(turn_id):
    with _lock:
        user = next((item for item in reversed(_items) if item['kind'] == 'user'), None)
        if user is not None:
            user['recovery_turn'] = turn_id
            _chat.update(dirty=True, changed=time.time())
    _save_chat()


def recovery_history(folder, record):
    """Validate the exact unfinished turn and return only its recent progress."""
    current = chat_store.index(folder)['current']
    data = chat_store.load(folder, record['chat_id'])
    if current != record['chat_id'] and (current or data):
        raise ValueError(tr('A different chat was opened. The previous task stayed paused.'))
    if not data:
        return ''
    items = data['items']
    last = next((index for index in range(len(items) - 1, -1, -1) if items[index]['kind'] == 'user'), -1)
    if last < 0 or items[last].get('recovery_turn') != record['turn_id']:
        raise ValueError(tr('The previous turn could not be matched to its chat.'))
    tail = items[last + 1:]
    if any(item['kind'] == 'footer' and item.get('state') != 'paused' for item in tail):
        raise ValueError(tr('The previous turn already ended.'))
    return '\n'.join(item['text'][-600:] for item in tail[-16:]
                     if item['kind'] == 'text' and isinstance(item.get('text'), str))[-3600:]


def reopen_recoverable_turn(record):
    """Reuse the earlier turn and Undo checkpoint without adding a second user message."""
    with _lock:
        while _items and _items[-1]['kind'] == 'footer' and _items[-1].get('state') == 'paused':
            _items.pop()
        last = next((item for item in reversed(_items) if item['kind'] == 'user'), None)
        if not last or last.get('recovery_turn') != record['turn_id']:
            message = record.get('message')
            item = (_user_item(message['text'], list(message['images']), message['scene_refs']) if message
                    else _user_item(record['prompt'], list(record['images']), record['object_refs']))
            item['recovery_turn'] = record['turn_id']
            _items.append(item)
        now = time.time()
        _chat.update(id=record['chat_id'], created=_chat['created'] or now, dirty=True, changed=now)
        _turn.update(start=now, usage='', open=True, checkpoint=record['checkpoint'], thinking='')
    STATE['scroll'] = 0.0
    tag_redraw()


def new_chat():
    """Put the conversation away (it stays in History) and start an empty one."""
    _save_chat()
    clear_activity()
    _chat.update(id='', created=0.0, dirty=False)
    if _chat['folder']:
        try:
            chat_store.set_current(_chat['folder'], '')
            conversation.replace(_sessions_path(), {})  # The agent starts fresh as well.
        except OSError as error:
            print('[BlendRelay] The new chat could not be recorded:', error, flush=True)


def history():
    """Saved chats of this scene, newest first, with `current` set on the one that is open."""
    if not _chat['folder']:
        return []
    _save_chat()
    return [dict(entry, current=entry['id'] == _chat['id']) for entry in chat_store.listing(_chat['folder'])]


def history_with_sizes(limit=None):
    """The History menu's contents: the chats with the disk space each one uses, and the total.

    A file two chats share (the same pasted picture) counts for both, and once in the total.
    """
    chats = history()[:limit]
    everything = {}
    for entry in chats:
        used = chat_store.files(_chat['folder'], entry['id'])
        entry['bytes'] = sum(used.values())
        everything.update(used)
    return dict(chats=chats, total=sum(everything.values()))


def open_chat(chat_id):
    """Bring an earlier chat back, with the agent conversation it had."""
    if _running():
        _flash(tr('Stop the task before opening another chat.'))
        return False
    if chat_id == _chat['id']:
        return True
    data = chat_store.load(_chat['folder'], chat_id) if _chat['folder'] else None
    if not data:
        _flash(tr('That chat is no longer available'))
        return False
    _save_chat()
    folder = Path(_chat['folder'])
    _show_chat(_chat['key'], folder, data)
    try:
        chat_store.set_current(folder, chat_id)
        conversation.replace(_sessions_path(), data['sessions'])
    except OSError as error:
        print('[BlendRelay] The chat was opened but could not be made current:', error, flush=True)
    return True


def _refresh_setup(scene):
    """Keep the welcome screen's setup checklist current for the agent that is selected."""
    from . import bridge_ui
    agent = getattr(scene, 'blendrelay_agent_backend', '')
    prop, default = bridge_ui.AGENT_PATHS.get(agent, ('', None))
    configured = getattr(scene, prop, '').strip() if prop else ''
    if default and setup_check.due(agent, configured):
        setup_check.refresh(agent, bridge_ui.agent_display_name(agent), configured, default())


# ── Finding editors ──────────────────────────────────────────────────────────

def is_ai_space(space):
    return getattr(space, 'type', '') == 'NODE_EDITOR' and getattr(space, 'tree_type', '') == TREE_ID


def is_ai_area(area):
    return area.type == 'NODE_EDITOR' and is_ai_space(area.spaces.active)


def ai_areas(screen=None):
    screens = [screen] if screen else [w.screen for w in bpy.context.window_manager.windows]
    for item in screens:
        if not item:
            continue
        for area in item.areas:
            if is_ai_area(area):
                yield area


def any_open(context=None):
    return any(True for _ in ai_areas())


def viewport_settings_visible(context):
    # The chat's Settings button is the single settings entrance on this screen.
    screen = getattr(context, 'screen', None)
    return not screen or not any(is_ai_area(area) for area in screen.areas)


def captured(context):
    """Keep a scrollbar or reply selection drag in its original region."""
    drag = STATE['scroll_drag']
    selection = STATE['text_selection']
    if not drag and selection and selection['dragging']:
        drag = selection
    if not drag:
        return None
    for area in ai_areas(getattr(context, 'screen', None)):
        for region in area.regions:
            if region.type == 'WINDOW' and region.as_pointer() == drag['region']:
                return area, region
    if drag is selection:
        selection['dragging'] = False
    else:
        STATE['scroll_drag'] = None
    return None


def _scroll_thumb_to(bar, thumb_y):
    """Scroll the conversation so that its scrollbar thumb starts at `thumb_y`."""
    travel = bar['travel']
    fraction = (thumb_y - bar['low']) / travel if travel > 0 else 0.0
    STATE['scroll'] = max(0.0, min(1.0, fraction)) * bar['limit']


def region_at(context, mx, my):
    """The AI editor's main region under the mouse, as (area, region), or (None, None)."""
    screen = getattr(context, 'screen', None)
    if not screen:
        return None, None
    for area in ai_areas(screen):
        if not (area.x <= mx < area.x + area.width and area.y <= my < area.y + area.height):
            continue
        # An open sidebar or toolbar can overlap the canvas; its clicks belong to Blender.
        if any(other.type != 'WINDOW' and other.width > 1 and other.height > 1
               and other.x <= mx < other.x + other.width and other.y <= my < other.y + other.height
               for other in area.regions):
            return None, None
        for region in area.regions:
            if region.type == 'WINDOW' and region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height:
                return area, region
    return None, None


def tag_redraw():
    try:
        for area in ai_areas():
            area.tag_redraw()
    except (AttributeError, ReferenceError):
        pass


def _tree():
    tree = bpy.data.node_groups.get(TREE_NAME)
    if tree is None or tree.bl_idname != TREE_ID:
        tree = bpy.data.node_groups.new(TREE_NAME, TREE_ID)
    return tree


def _running():
    from . import bridge_ui
    return bool(bridge_ui.STATE.get('agent_process') or bridge_ui.STATE.get('codex_process')
                or bridge_ui.STATE.get('pending_supplement'))


def _supplement_pending():
    from . import bridge_ui
    return bridge_ui.STATE.get('pending_supplement') is not None


def set_sidebar(window, area, show):
    """Show or hide an area's sidebar at once, from a timer.

    Blender fades a sidebar in or out when its area is the one in context. Started from
    a timer, that fade can end with a sidebar left open that was told to close, which is
    how a new chat came up covered by the node editor's Tool tab. With another area in
    context the change is immediate, and a value that is already right is left alone.
    """
    space = area.spaces.active
    if bool(space.show_region_ui) == bool(show):
        return
    other = next((item for item in window.screen.areas if item != area), area)
    with bpy.context.temp_override(window=window, screen=window.screen, area=other):
        space.show_region_ui = show


def _composer_owner(window, area):
    return (window.as_pointer(), window.screen.as_pointer(), area.as_pointer(), window.scene.as_pointer())


def _composer_fits(width, height, scale):
    return width >= MIN_WIDTH * scale and height >= 220 * scale


def _canvas_width(area, region):
    # The optional settings sidebar may overlap the canvas during animation.
    return min([region.width, *(other.x - region.x for other in area.regions
                               if other.type == 'UI' and other.width > 1
                               and region.x < other.x < region.x + region.width)])


def _composer_geometry(window, area, region, width, scale):
    return (_composer_owner(window, area), region.as_pointer(), region.x, region.y,
            width, region.height, window.width, window.height, scale)


def _chat_bounds(context, area, region):
    bounds = STATE['bounds'].get(region.as_pointer(), {})
    geometry = _composer_geometry(context.window, area, region, _canvas_width(area, region), _ui_scale())
    return bounds if bounds.get('geometry') == geometry else {}


def draft_region(context):
    """Locate the current window's focused Blender draft, even with the pointer elsewhere."""
    window = getattr(context, 'window', None)
    if not window or not hud.HUD_STATE['typing']:
        return None
    if hud.HUD_STATE.get('text_window') != window.as_pointer():
        return None
    key = hud.HUD_STATE.get('text_region')
    for area in ai_areas(window.screen):
        region = next((item for item in area.regions if item.type == 'WINDOW' and item.as_pointer() == key), None)
        if region is None or (STATE['lightbox'] and STATE['lightbox'].get('region') == key):
            continue
        if STATE['native_visible'] and STATE['native_owner'] == _composer_owner(window, area):
            continue
        if _chat_bounds(context, area, region).get('prompt'):
            return area, region
    return None


def handle_native_select_all(context, event):
    if (event.type != 'A' or event.value != 'PRESS' or event.shift or event.alt
            or not (event.ctrl or event.oskey)):
        return False
    editor = STATE['native']
    owner = STATE['native_owner']
    if (not editor or not owner or not STATE['native_visible'] or STATE['native_scene'] != context.scene
            or owner[0] != context.window.as_pointer() or not editor.focused()):
        return False
    return editor.select_all()


def _set_native_visible(visible):
    if STATE['native_visible'] != visible and STATE['native']:
        STATE['native'].set_visible(visible)
        STATE['native_visible'] = visible


def _close_native_composer():
    editor = STATE['native']
    if editor:
        try:
            editor.sync(STATE['native_scene'])
        except ReferenceError:
            pass
        editor.close()
    STATE.update(native=None, native_area=None, native_owner=None, native_scene=None,
                 native_rect=None, native_visible=False, native_menu=False)


def _sync_native_composer(window_manager):
    if not native_composer.SUPPORTED:
        return
    windows = window_manager.windows
    window = windows[0] if len(windows) == 1 else getattr(bpy.context, 'window', None)
    scale = _ui_scale()
    area = next((area for area in window.screen.areas if is_ai_area(area)
                 and _composer_fits(area.width, area.height, scale)), None) if window else None
    if area is None:
        _close_native_composer()
        return
    owner = _composer_owner(window, area)
    if STATE['native_owner'] != owner:
        _close_native_composer()
    others = tuple(other for other in windows if other != window)
    cocoa = native_composer.window_content(window, other_windows=others) if others else native_composer.window_content(window)
    if cocoa is None:
        # AppKit may have no key window while another application has focus.
        # Keep marked text in the same editor until Blender takes focus again.
        _set_native_visible(False)
        return
    _, host, frame, sx, sy = cocoa
    editor = STATE['native']
    if not editor or editor.host != host:
        _close_native_composer()
        scene = window.scene
        editor = native_composer.Composer(host, 16 * scale * sy, scene.blendrelay_codex_prompt,
                                          lambda: _use_followup(scene, 0))
        STATE.update(native=editor, native_area=area.as_pointer(), native_owner=owner, native_scene=scene)
        editor.set_visible(False)
    editor.sync(window.scene)
    region = next((region for region in area.regions if region.type == 'WINDOW'), None)
    rect = STATE['native_rect']
    valid = (region and rect and rect[0] == _composer_geometry(
        window, area, region, _canvas_width(area, region), scale
    ))
    # A fallback draft already being edited must keep its caret and selection.
    fallback_focused = (region and hud.HUD_STATE['typing']
                        and hud.HUD_STATE.get('text_window') == window.as_pointer()
                        and hud.HUD_STATE.get('text_region') == region.as_pointer())
    visible = bool(valid and not fallback_focused and STATE['lightbox'] is None and not STATE['native_menu'])
    if visible:
        x, y, width, height = rect[1]
        if native_composer.call(host, 'isFlipped', native_composer.ct.c_bool):
            y = frame.height / sy - y - height
        editor.set_font(16 * scale * sy)
        editor.set_frame((x * sx, y * sy, width * sx, height * sy))
        if STATE['hover'] and editor.under_pointer():
            STATE['hover'] = None
    _set_native_visible(visible)


def _tick():
    """Give empty AI editors a tree (so the header shows its name, not New) and keep them redrawn."""
    if STATE['handler'] is None:
        return None
    found = False
    try:
        _sync_native_composer(bpy.context.window_manager)
        scale = _ui_scale()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if not is_ai_area(area):
                    continue
                found = True
                space = area.spaces.active
                if space.node_tree is None and not getattr(space, 'pin', False):
                    space.node_tree = _tree()
                if getattr(space, 'show_region_toolbar', False):
                    # The node tools have nothing to act on and would cover the chat header.
                    with bpy.context.temp_override(window=window, screen=window.screen, area=area):
                        space.show_region_toolbar = False
                if _composer_fits(area.width, area.height, scale):
                    if space.show_region_header:
                        space.show_region_header = False
                else:
                    _ensure_bottom_header(window, area)
                pointer = area.as_pointer()
                if pointer not in STATE['areas']:
                    # An editor that has just become a chat starts with its sidebar closed. A node
                    # editor switched to BlendRelay AI keeps the sidebar it had, open on its Tool
                    # tab, and that would cover the chat.
                    STATE['areas'].add(pointer)
                    set_sidebar(window, area, False)
                # However the sidebar is opened later (Settings, N), it starts on the BlendRelay
                # tab: the node editor's own tabs have nothing to show here.
                shown = next((region for region in area.regions if region.type == 'UI' and region.width > 1), None)
                if not (space.show_region_ui and shown):
                    STATE['sidebars'].discard(pointer)
                elif pointer not in STATE['sidebars']:
                    try:
                        with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=shown):
                            shown.active_panel_category = 'BlendRelay'
                        STATE['sidebars'].add(pointer)
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        pass  # A sidebar only knows its tabs after it has been drawn once; try again.
                area.tag_redraw()
        # Forget areas that are no longer chats, in any workspace, so one that becomes a chat
        # again counts as new. Workspaces that are not on screen keep their state.
        STATE['areas'] &= {area.as_pointer() for screen in bpy.data.screens for area in screen.areas
                           if is_ai_area(area)}
        scene = getattr(bpy.context, 'scene', None)
        if scene is not None:
            _sync_chat(scene)
            _poll_rewrite(scene)
            _poll_queued_followup(bpy.context)
            _poll_followups(scene)
        if found:
            hud.ensure_hud_modal()
            chat_images.load_pending()
            if scene is not None:
                _refresh_setup(scene)
    except (AttributeError, OSError, ReferenceError, RuntimeError, TypeError, ValueError):
        pass
    if found and chat_images.pending():
        return .05
    return .08 if STATE['native'] else .1 if found and _running() else .25


# ── Drawing primitives ───────────────────────────────────────────────────────

def _ui_scale():
    try:
        return max(.5, min(4.0, bpy.context.preferences.system.ui_scale))
    except AttributeError:
        return 1.0


def _measure(text, size):
    return hud._prompt_measure(text, size)


def _wrap(text, width, size):
    text = text.replace('\t', '    ')
    return [text[line.start:line.end].rstrip(' ')
            for line in wrap_lines(text, max(8, width), lambda value: _measure(value, size))]


def _fit(text, width, size):
    """Shorten text with an ellipsis so it fits `width`."""
    if _measure(text, size) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if _measure(text[:middle].rstrip() + '…', size) <= width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + '…' if low else ''


def _baseline(top, line_height, size):
    return top - line_height / 2 - size * .35


def _box(x, y, w, h, radius, fill, border=None, width=1.0):
    hud._draw_rounded_box(x, y, w, h, radius, fill_color=fill, border_color=border, border_width=width)


def _lines(points, color, width):
    """A polyline with real thickness on every graphics backend."""
    gpu.state.blend_set('ALPHA')
    try:
        shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        shader.bind()
        shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
        shader.uniform_float('lineWidth', max(1.0, width))
        shader.uniform_float('color', color)
        batch_for_shader(shader, 'LINE_STRIP', {'pos': [(x, y, 0.0) for x, y in points]}).draw(shader)
    except (ValueError, TypeError, AttributeError):
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        shader.bind()
        shader.uniform_float('color', color)
        batch_for_shader(shader, 'LINE_STRIP', {'pos': list(points)}).draw(shader)
    gpu.state.blend_set('NONE')


def _text(text, x, y, size, color):
    hud._draw_text(text, x, y, size=size, color=color)


def _alpha(color, alpha):
    return color[:3] + (alpha,)


def _click(bounds, key, rect, clip=False, payload=None):
    bounds['click'][key] = rect
    if clip:
        bounds['clip'].add(key)
    if payload is not None:
        STATE['payload'][key] = payload
    return STATE['hover'] == key


# ── Conversation layout ──────────────────────────────────────────────────────

def _cached(item, key, build):
    cache = item.setdefault('_cache', {})
    if key not in cache:
        cache.clear()
        cache[key] = build()
    return cache[key]


def _inline(text):
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    return re.sub(r'`([^`]*)`', r'\1', text)


def _answer_rows(item, width, s):
    """An agent answer as drawable rows: (text, indent, style, marker). Light Markdown only."""
    def build():
        rows, code = [], False
        gap = ('', 0, 'gap', '')
        for raw in item['text'].replace('\t', '    ').split('\n'):
            stripped = raw.strip()
            if stripped.startswith('```'):
                code = not code
                continue
            if code:
                rows.extend((line, 10 * s, 'code', '') for line in _wrap(raw.rstrip() or ' ', width - 20 * s, 12 * s))
                continue
            if not stripped:
                if rows and rows[-1][2] != 'gap':
                    rows.append(gap)
                continue
            heading = re.match(r'^#{1,6}\s+(.*)', stripped)
            bullet = re.match(r'^[-*•]\s+(.*)', stripped)
            number = re.match(r'^(\d+)[.)]\s+(.*)', stripped)
            if heading:
                if rows and rows[-1][2] != 'gap':
                    rows.append(gap)
                rows.extend((line, 0, 'heading', '') for line in _wrap(_inline(heading.group(1)), width, 14 * s))
            elif bullet or number:
                marker = '•' if bullet else number.group(1) + '.'
                body = _inline((bullet or number).group(2 if number else 1))
                indent = max(16 * s, _measure(marker + ' ', 13 * s) + 4 * s)
                for index, line in enumerate(_wrap(body, width - indent, 13 * s)):
                    rows.append((line, indent, 'text', marker if index == 0 else ''))
            else:
                rows.extend((line, 0, 'text', '') for line in _wrap(_inline(stripped), width, 13 * s))
        while rows and rows[-1][2] == 'gap':
            rows.pop()
        return rows
    return _cached(item, ('answer', round(width), round(s, 3)), build)


def _row_height(style, s):
    return {'gap': 9 * s, 'heading': 25 * s, 'code': 18 * s}.get(style, 20 * s)


def _blocks(items, running):
    """Group conversation items into drawable blocks.

    A run of tool calls becomes one collapsible group; the pictures the agent looked at
    during that run follow it as one strip. What the agent says before more work is a
    note along the way; what it says last is its answer.
    """
    notes, work_follows = set(), False
    for item in reversed(items):
        if item['kind'] in ('user', 'footer', 'status'):
            work_follows = False  # A new turn, or a new pass over the same request.
        elif item['kind'] == 'tool':
            work_follows = True
        elif item['kind'] == 'text' and work_follows:
            notes.add(id(item))
    blocks, answer, said, index = [], [], [], 0
    while index < len(items):
        item = items[index]
        if item['kind'] in ('tool', 'images'):
            end = index
            while end < len(items) and items[end]['kind'] in ('tool', 'images'):
                end += 1
            tools = [entry for entry in items[index:end] if entry['kind'] == 'tool']
            pictures = [entry for entry in items[index:end] if entry['kind'] == 'images']
            if tools:
                blocks.append(dict(type='tools', items=tools, key=f'tools:{id(tools[0])}',
                                   live=running and end == len(items)))
            if pictures:
                blocks.append(dict(type='images', key=f'img:{id(pictures[0])}',
                                   paths=[path for entry in pictures for path in entry['paths']]))
            index = end
            continue
        if item['kind'] == 'user':
            answer, said = [], []
        elif item['kind'] == 'text':
            said.append(item['text'])
            if id(item) not in notes:
                answer.append(item['text'])
        block = dict(type=item['kind'], item=item, note=id(item) in notes)
        if item['kind'] == 'footer':
            # Copy takes the answer; a turn that ended without one gives what was said.
            block['copy'] = '\n\n'.join(answer or said)
        blocks.append(block)
        index += 1
    return blocks


def _tool_rows(block):
    """(visible tool items, number hidden above them) for an open tool group."""
    items = block['items']
    limit = 5 if block['live'] else 40
    return items[-limit:], max(0, len(items) - limit)


# ── Pictures ─────────────────────────────────────────────────────────────────

USER_PICTURE = 72  # Height of the pictures above a message, before UI scale.


def _tiles(paths, width, height, s, rows=1, narrowest=.75, widest=1.9):
    """Lay pictures out left to right in rows of one height.

    Returns ([(index, x, row, tile width)], number of pictures left out).
    """
    gap = 8 * s
    tiles, x, row = [], 0.0, 0
    for index, path in enumerate(paths):
        tile_w = min(width, height * max(narrowest, min(widest, chat_images.aspect(path))))
        if x and x + tile_w > width:
            row, x = row + 1, 0.0
            if row >= rows:
                break
        tiles.append((index, x, row, tile_w))
        x += tile_w + gap
    return tiles, len(paths) - len(tiles)


def _picture_layout(paths, width, s):
    """(tile height, tiles, left out) for an agent's pictures: one large, several as a strip."""
    if len(paths) == 1:
        ratio = max(.5, min(2.4, chat_images.aspect(paths[0])))
        height = min(210 * s, width / ratio)
        return height, [(0, 0.0, 0, height * ratio)], 0
    # Sized so that two or three sit side by side even in a narrow editor.
    columns = 3 if len(paths) >= 3 and width >= 420 * s else 2
    ratios = sorted((max(.75, min(1.9, chat_images.aspect(path))) for path in paths), reverse=True)
    height = min(112 * s, (width - (columns - 1) * 8 * s) / sum(ratios[:columns]) - 1)
    tiles, hidden = _tiles(paths, width, height, s, rows=2)
    return height, tiles, hidden


def _draw_tile(bounds, key, paths, index, x, y, w, h, s, radius, clip=False, more=0):
    """One picture that opens large on a click; `more` dims it and counts the ones not shown."""
    hover = _click(bounds, key, (x, y, w, h), clip=clip, payload=(paths, index))
    state = chat_images.draw(paths[index], x, y, w, h, radius, cover=True)
    if state != 'ready':
        _box(x, y, w, h, radius, SURFACE)
        if state == 'failed':
            hud._draw_text_centered(_fit(tr('Image unavailable'), w - 8 * s, 10.5 * s), x, y, w, h,
                                    size=10.5 * s, color=FAINT)
    if more:
        _box(x, y, w, h, radius, (0.0, 0.0, 0.0, 0.58))
        hud._draw_text_centered(f'+{more}', x, y, w, h, size=14 * s, color=WHITE)
    _box(x, y, w, h, radius, _alpha(BG, 0.0), _alpha(ACCENT, .9) if hover else BORDER, max(1.0, s))
    return hover


def _draw_eye(x, mid, s, color):
    upper = [(0, 0), (3, 2.8), (6.5, 3.8), (10, 2.8), (13, 0)]
    outline = upper + [(px, -py) for px, py in reversed(upper[:-1])]
    _lines([(x + px * s, mid + py * s) for px, py in outline], color, 1.3 * s)
    hud._draw_circle(x + 6.5 * s, mid, 1.7 * s, color)


def _user_layout(item, width, s):
    def build():
        body, references = scene_references.message_parts(item)
        text = body.replace('\t', '    ')
        max_width = min(width * .84, width - 36 * s)
        rows = [(line.start, text[line.start:line.end].rstrip(' '))
                for line in wrap_lines(text, max(8, max_width - 28 * s),
                                       lambda value: _measure(value, 13 * s))]
        cards = []
        for kind, name, _library in references:
            lines = _wrap(scene_references.label(kind, name), max_width - 36 * s, 11.5 * s)
            cards.append((kind, lines, max(_measure(line, 11.5 * s) for line in lines) + 36 * s,
                          (14 + len(lines) * 16) * s))
        return body, rows, cards

    return _cached(item, ('user', round(width), round(s, 3), simplified_chinese()), build)


def _draw_reference_card(kind, lines, x, top, width, height, s):
    _box(x, top - height, width, height, 8 * s, SURFACE_HI, BORDER)
    icon_x, icon_y = x + 15 * s, top - 15 * s
    outline = ([(0, 5), (5, 2), (5, -3), (0, -6), (-5, -3), (-5, 2), (0, 5)] if kind == 'OBJECT'
               else [(-6, -4), (-6, 5), (-1, 5), (1, 3), (6, 3), (6, -4), (-6, -4)])
    _lines([(icon_x + dx * s, icon_y + dy * s) for dx, dy in outline], ACCENT, 1.25 * s)
    if kind == 'OBJECT':
        glyph = [(-5, 2), (0, -1), (5, 2)]
        _lines([(icon_x + dx * s, icon_y + dy * s) for dx, dy in glyph], ACCENT, 1.25 * s)
        _lines([(icon_x, icon_y - s), (icon_x, icon_y - 6 * s)], ACCENT, 1.25 * s)
    for index, line in enumerate(lines):
        y = _baseline(top - (7 + index * 16) * s, 16 * s, 11.5 * s)
        _text(line, x + 26 * s, y, 11.5 * s, TEXT)


def _block_height(block, width, s):
    kind = block['type']
    if kind == 'user':
        item = block['item']
        _, rows, cards = _user_layout(item, width, s)
        pictures = (USER_PICTURE + 8) * s if item.get('images') else 0
        return len(rows) * 20 * s + 18 * s + pictures + sum(card[3] + 6 * s for card in cards)
    if kind == 'images':
        height, tiles, _hidden = _picture_layout(block['paths'], width, s)
        rows = tiles[-1][2] + 1
        return 24 * s + rows * height + (rows - 1) * 8 * s
    if kind == 'text':
        return sum(_row_height(row[2], s) for row in _answer_rows(block['item'], width, s))
    if kind == 'tools':
        if not (block['live'] or block['key'] in STATE['expanded']):
            return 24 * s
        shown, hidden = _tool_rows(block)
        return 24 * s + (len(shown) + (1 if hidden else 0)) * 20 * s
    if kind == 'error':
        lines = _cached(block['item'], ('error', round(width), round(s, 3)),
                        lambda: _wrap(block['item']['text'], width - 28 * s, 12 * s))
        return len(lines) * 19 * s + 20 * s
    if kind == 'status':
        return len(_status_lines(block['item'], width, s)) * 18 * s
    return 18 * s  # footer


def _status_lines(item, width, s):
    """A status line, wrapped: some (what Undo did to the file) are too long for one line."""
    return _cached(item, ('status', round(width), round(s, 3)), lambda: _wrap(tr_template(item['text']), width, 11.5 * s))


def _selection_offsets(message_key, row_start, text):
    selected = STATE['text_selection']
    if not selected or selected['key'] != message_key:
        return None
    low, high = sorted((selected['start'], selected['end']))
    left = max(row_start, low) - row_start
    right = min(row_start + len(text), high) - row_start
    return (left, right) if right > left else None


def _message_under_pointer(bounds, rx, ry):
    return next((message for message in bounds.get('selectable_messages', ())
                 if message['left'] <= rx <= message['right'] and message['low'] <= ry <= message['high']), None)


def _message_offset(message, rx, ry):
    line = min(message['lines'], key=lambda item: abs(item[0] - ry))
    _, left, size, offset, text = line
    relative = rx - left
    if relative <= 0:
        return offset
    low, high = 0, len(text)
    while low < high:
        middle = (low + high) // 2
        edge = (_measure(text[:middle], size) + _measure(text[:middle + 1], size)) / 2
        if relative <= edge:
            high = middle
        else:
            low = middle + 1
    return offset + low


def _selected_message_text():
    selected = STATE['text_selection']
    if selected:
        low, high = sorted((selected['start'], selected['end']))
        return selected['text'][low:high]
    return ''


def _draw_message_selection(key, offset, text, x, top, height, size, scale):
    selection = _selection_offsets(key, offset, text)
    if selection:
        left, right = (_measure(text[:i], size) for i in selection)
        _box(x + left, top - height, right - left, height, 2 * scale, _alpha(ACCENT, .30))


def _draw_block(block, x, top, width, s, bounds):
    kind = block['type']
    if kind == 'user':
        item = block['item']
        pictures = item.get('images')
        if pictures:
            # What was sent along, above the message like in any chat.
            tall = USER_PICTURE * s
            tiles, hidden = _tiles(pictures, width, tall, s)
            start = x + width - (tiles[-1][1] + tiles[-1][3])
            for index, tx, _row, tile_w in tiles:
                _draw_tile(bounds, f'img:{id(item)}:{index}', pictures, index, start + tx, top - tall, tile_w, tall,
                           s, 10 * s, clip=True, more=hidden if index == tiles[-1][0] else 0)
            top -= tall + 8 * s
        body, rows, cards = _user_layout(item, width, s)
        for ref_kind, lines, card_width, card_height in cards:
            _draw_reference_card(ref_kind, lines, x + width - card_width, top, card_width, card_height, s)
            top -= card_height + 6 * s
        size = 13 * s
        height = 20 * s
        bubble_w = max(_measure(text, size) for _, text in rows) + 28 * s
        bubble_h = len(rows) * height + 18 * s
        bx = x + width - bubble_w
        left = bx + 14 * s
        key = id(item)
        _box(bx, top - bubble_h, bubble_w, bubble_h, 14 * s, BUBBLE)
        lines = []
        for index, (offset, text) in enumerate(rows):
            y = top - 9 * s - index * height
            lines.append((y - height / 2, left, size, offset, text))
            _draw_message_selection(key, offset, text, left, y, height, size, s)
            _text(text, left, _baseline(y, height, size), size, TEXT)
        if body:
            bounds.setdefault('selectable_messages', []).append(dict(
                key=key, low=top - bubble_h, high=top, left=bx, right=bx + bubble_w,
                lines=lines, text=body.replace('\t', '    '), original=body, user=True,
            ))
    elif kind == 'text':
        item = block['item']
        rows = _answer_rows(item, width, s)
        reply_key = id(item)
        lines = []
        offset = 0
        y = top
        code_top = None
        for index, (text, indent, style, marker) in enumerate(rows):
            height = _row_height(style, s)
            if style == 'code' and code_top is None:
                code_top = y
                run = 0
                while index + run < len(rows) and rows[index + run][2] == 'code':
                    run += 1
                _box(x, y - run * height - 6 * s, width, run * height + 12 * s, 7 * s, SURFACE)
            if style != 'code':
                code_top = None
            # A note along the way is quieter than the answer, at the same size so that
            # nothing moves when the agent goes on working after it.
            note = block.get('note')
            if style != 'gap':
                size = {'heading': 14, 'code': 12, 'text': 13}[style] * s
                left = x + indent
                lines.append((y - height / 2, left, size, offset, text))
                _draw_message_selection(reply_key, offset, text, left, y, height, size, s)
            offset += len(text) + 1
            if style == 'heading':
                _text(text, x, _baseline(y - 4 * s, 21 * s, 14 * s), 14 * s, TEXT if note else WHITE)
            elif style == 'code':
                _text(text, x + indent, _baseline(y, height, 12 * s), 12 * s,
                      MUTED if note else (0.80, 0.86, 0.92, 1.0))
            elif style == 'text':
                if marker:
                    _text(marker, x + 2 * s, _baseline(y, height, 13 * s), 13 * s, FAINT if note else MUTED)
                _text(text, x + indent, _baseline(y, height, 13 * s), 13 * s, MUTED if note else TEXT)
            y -= height
        if lines:
            bounds.setdefault('selectable_messages', []).append(dict(
                key=reply_key, low=y, high=top, left=x, right=x + width, lines=lines,
                text='\n'.join(row[0] for row in rows), original=item['text'],
            ))
    elif kind == 'tools':
        items = block['items']
        opened = block['live'] or block['key'] in STATE['expanded']
        failed = sum(1 for item in items if not item['ok'])
        count = len(items)
        label = (tr('Using tools · {count}', count=count) if block['live'] else tr('Used {count} tool{plural}', count=count, plural='s' if count != 1 else ''))
        if count == 1 and not opened:
            # One step says more by its name than by being counted.
            label = _fit(tool_name(items[0]), width - 110 * s, 12 * s)
        hover = False
        if not block['live']:
            rect = (x - 6 * s, top - 24 * s, _measure(label, 12 * s) + 110 * s, 24 * s)
            hover = _click(bounds, block['key'], rect, clip=True)
        color = TEXT if hover else MUTED
        mid = top - 12 * s
        if opened:
            _lines([(x + 1 * s, mid + 2 * s), (x + 5 * s, mid - 2 * s), (x + 9 * s, mid + 2 * s)], color, 1.5 * s)
        else:
            _lines([(x + 3 * s, mid + 4 * s), (x + 7 * s, mid), (x + 3 * s, mid - 4 * s)], color, 1.5 * s)
        _text(label, x + 16 * s, _baseline(top, 24 * s, 12 * s), 12 * s, color)
        if failed:
            _text(tr('· {failed} failed', failed=failed), x + 16 * s + _measure(label + ' ', 12 * s), _baseline(top, 24 * s, 12 * s),
                  12 * s, BAD)
        if opened:
            shown, hidden = _tool_rows(block)
            y = top - 24 * s
            rows = len(shown) + (1 if hidden else 0)
            _lines([(x + 5 * s, y - 2 * s), (x + 5 * s, y - rows * 20 * s + 4 * s)], BORDER, 1.0)
            if hidden:
                _text(tr('{hidden} earlier', hidden=hidden), x + 18 * s, _baseline(y, 20 * s, 11.5 * s), 11.5 * s, FAINT)
                y -= 20 * s
            for item in shown:
                cy = y - 10 * s
                if item['ok']:
                    _lines([(x + 16 * s, cy), (x + 19 * s, cy - 3 * s), (x + 25 * s, cy + 4 * s)], GOOD, 1.5 * s)
                else:
                    _lines([(x + 16 * s, cy + 4 * s), (x + 24 * s, cy - 4 * s)], BAD, 1.5 * s)
                    _lines([(x + 16 * s, cy - 4 * s), (x + 24 * s, cy + 4 * s)], BAD, 1.5 * s)
                name, room = tool_name(item), width - 40 * s
                shown = _fit(name, room, 12 * s)
                _text(shown, x + 32 * s, _baseline(y, 20 * s, 12 * s), 12 * s, TOOL if item['ok'] else BAD)
                tool = tr(agent_stream.tool_title(item['text']))
                used = _measure(shown, 12 * s) + 12 * s
                if shown == name and name != tool and used + _measure(tool, 11 * s) <= room:
                    # Beside what the call is for, the tool that did it.
                    _text(tool, x + 32 * s + used, _baseline(y, 20 * s, 11 * s), 11 * s, FAINT)
                y -= 20 * s
    elif kind == 'images':
        paths = block['paths']
        height, tiles, hidden = _picture_layout(paths, width, s)
        label = (tr('Looked at the viewport') if len(paths) == 1 else tr('Looked at the scene · {count} views', count=len(paths)))
        _draw_eye(x, top - 12 * s, s, MUTED)
        _text(_fit(label, width - 22 * s, 12 * s), x + 20 * s, _baseline(top, 24 * s, 12 * s), 12 * s, MUTED)
        for index, tx, row, tile_w in tiles:
            ty = top - 24 * s - row * (height + 8 * s) - height
            _draw_tile(bounds, f"{block['key']}:{index}", paths, index, x + tx, ty, tile_w, height, s, 10 * s,
                       clip=True, more=hidden if index == tiles[-1][0] else 0)
    elif kind == 'error':
        lines = block['item']['_cache'][('error', round(width), round(s, 3))]
        height = len(lines) * 19 * s + 20 * s
        _box(x, top - height, width, height, 10 * s, (0.30, 0.11, 0.12, 0.60), (0.80, 0.32, 0.32, 0.55), max(1.0, s))
        for index, line in enumerate(lines):
            _text(line, x + 14 * s, _baseline(top - 10 * s - index * 19 * s, 19 * s, 12 * s), 12 * s,
                  (1.0, 0.76, 0.76, 1.0))
    elif kind == 'footer':
        item = block['item']
        undone = item.get('undone')
        color = FAINT if undone else {'failed': _alpha(BAD, .8), 'stopped': MUTED}.get(item.get('state'), FAINT)
        # Actions sit at the right: Copy the answer, Undo what this turn changed in the scene.
        actions = [('copy', tr('Copy'), block.get('copy'))]
        if not undone:
            actions.append(('undo', tr('Undo'), item.get('checkpoint')))
        right = x + width
        for name, label, payload in actions:
            if not payload:
                continue
            label_w = _measure(label, 11 * s)
            hover = _click(bounds, f'{name}:{id(item)}', (right - label_w - 8 * s, top - 20 * s, label_w + 14 * s, 22 * s),
                           clip=True, payload=payload)
            _text(label, right - label_w, _baseline(top, 18 * s, 11 * s), 11 * s, TEXT if hover else MUTED)
            right -= label_w + 18 * s
        text = tr_template(item['text']) + (tr(' · Undone') if undone else '')
        _text(_fit(text, right - x - 6 * s, 11 * s), x, _baseline(top, 18 * s, 11 * s), 11 * s, color)
    elif kind == 'status':
        for index, line in enumerate(_status_lines(block['item'], width, s)):
            _text(line, x, _baseline(top - index * 18 * s, 18 * s, 11.5 * s), 11.5 * s, FAINT)
    else:
        _text(_fit(block['item']['text'], width, 11.5 * s), x, _baseline(top, 18 * s, 11.5 * s), 11.5 * s, FAINT)


def _draw_working(x, top, s, agent):
    from . import bridge_ui
    now = time.monotonic()
    for index in range(3):
        phase = (math.sin(now * 5.0 - index * .9) + 1) / 2
        hud._draw_circle(x + 5 * s + index * 11 * s, top - 12 * s, (2.6 + phase) * s, _alpha(ACCENT, .35 + .65 * phase))
    # Long reasoning sends nothing to show, and a quiet chat looks stuck: say that it is thinking.
    thought = thinking()
    label = f'{agent} is thinking' if thought else f'{agent} is working'
    _text(label, x + 42 * s, _baseline(top, 24 * s, 12 * s), 12 * s, MUTED)
    started = bridge_ui.STATE.get('agent_started') or 0
    detail = ' · '.join(part for part in (_duration(now - started) if started else '',
                                          thought if thought != 'on' else '') if part)
    if detail:
        _text(detail, x + 50 * s + _measure(label, 12 * s), _baseline(top, 24 * s, 12 * s), 12 * s, FAINT)


def _draw_conversation(bounds, x, width, bottom, top, s, running, agent, end_padding=0):
    items = activity()
    blocks = _blocks(items, running)
    pad = 14 * s
    heights = [_block_height(block, width, s) for block in blocks]
    gaps = [(24 * s if block['type'] == 'user' and index else 12 * s) for index, block in enumerate(blocks)]
    total = pad * 2 + sum(heights) + sum(gaps[1:]) + (36 * s if running else 0)
    view = top - bottom
    limit = max(0.0, total + end_padding - view)
    if STATE['scroll'] > 0 and total > STATE['content_h'] > 0:
        STATE['scroll'] += total - STATE['content_h']  # Stay on what the user is reading.
    STATE['content_h'] = total
    STATE['scroll'] = max(0.0, min(limit, STATE['scroll']))
    y = (top if not limit else bottom - STATE['scroll'] + total + end_padding) - pad
    for index, block in enumerate(blocks):
        if index:
            y -= gaps[index]
        if y - heights[index] < top and y > bottom:
            _draw_block(block, x, y, width, s, bounds)
        y -= heights[index]
    if running:
        _draw_working(x, y - 12 * s, s, agent)
    if limit and view > 36 * s:
        track = view - 12 * s
        thumb = max(24 * s, track * view / (total + end_padding))
        thumb_y = bottom + 6 * s + (track - thumb) * (STATE['scroll'] / limit)
        bar_x = min(x + width + 10 * s, bounds['conv'][2] - 7 * s)
        # Thicker and brighter under the mouse and while held, so it reads as something to grab.
        held = bool(STATE['scroll_drag'])
        active = held or STATE['hover'] == 'scrollbar'
        thick = (7 if active else 4) * s
        _box(bar_x + 2 * s - thick / 2, thumb_y, thick, thumb, thick / 2,
             _alpha(TEXT if held else MUTED, .55 if held else .7 if active else .35))
        # Wider than it looks: a thin bar is hard to hit.
        bounds['scrollbar'] = dict(rect=(bar_x - 7 * s, bottom, 18 * s, view), low=bottom + 6 * s,
                                   travel=track - thumb, thumb=thumb, thumb_y=thumb_y, limit=limit)
    return limit


def setup_rows_that_fit(rows, room, row_h, pad, s):
    """The setup steps a chat `room` high can show, and the height left above them.

    All of them with the full introduction when they fit. Otherwise the steps that still
    need doing come first, as many as fit, and the subtitle goes before any step does: a
    short chat must still offer the action that finishes setup.
    """
    edges = 2 * (pad - 6 * s)
    for intro in (62 * s, 34 * s):
        if intro + len(rows) * row_h + edges <= room:
            return list(rows), intro
    intro = 34 * s
    room_for = int((room - intro - edges) // row_h)
    if room_for < 1:
        return [], intro
    todo = [row for row in rows if row['state'] != 'ok'] + [row for row in rows if row['state'] == 'ok']
    shown = todo[:room_for]
    return [row for row in rows if row in shown], intro  # In their own order.


def _draw_setup(bounds, x, width, bottom, top, s, agent, rows):
    """What the chosen agent still needs, each with its fix, in place of the suggestions."""
    room = top - bottom
    row_h, pad = 50 * s, 14 * s
    rows, intro = setup_rows_that_fit(rows, room, row_h, pad, s)
    card_h = len(rows) * row_h + 2 * (pad - 6 * s)
    block_h = intro + card_h + 34 * s
    y = bottom + (room + min(block_h, room)) / 2
    title = _fit(tr('Finish setting up {agent}', agent=agent), width, 18 * s)
    _text(title, x + (width - _measure(title, 18 * s)) / 2, y - 18 * s, 18 * s, WHITE)
    if intro > 40 * s:
        sub = _fit(tr('{agent} needs this before it can work in your scene.', agent=agent), width, 12 * s)
        _text(sub, x + (width - _measure(sub, 12 * s)) / 2, y - 42 * s, 12 * s, MUTED)
    card_top = y - intro
    if not rows or card_top - card_h < bottom:
        return  # Not even one step fits; the title still says what is going on.
    _box(x, card_top - card_h, width, card_h, 12 * s, SURFACE, BORDER, max(1.0, s))
    colors = {'ok': GOOD, 'fail': BAD, 'wait': (1.0, 0.72, 0.25, 1.0)}
    for index, row in enumerate(rows):
        row_top = card_top - (pad - 6 * s) - index * row_h
        mid = row_top - row_h / 2
        hud._draw_circle(x + pad + 4 * s, mid + (8 * s if row['detail'] else 0), 4 * s, colors.get(row['state'], FAINT))
        right = x + width - pad
        # A narrow chat keeps the actions that fit from the first one on: the first is the fix.
        fitting, used = [], 0
        for action, label in row['actions']:
            label = tr(label)
            button_w = _measure(label, 11.5 * s) + 22 * s
            if fitting and right - used - button_w < x + width * .45:
                break
            fitting.append((action, label, button_w))
            used += button_w + 6 * s
        for action, label, button_w in reversed(fitting):
            right -= button_w
            key = f"setup:{action}:{row['key']}"
            hover = _click(bounds, key, (right, mid - 14 * s, button_w, 28 * s), clip=True)
            _box(right, mid - 14 * s, button_w, 28 * s, 14 * s, SURFACE_HI if hover else BG, BORDER, max(1.0, s))
            hud._draw_text_centered(label, right, mid - 14 * s, button_w, 28 * s, size=11.5 * s, color=TEXT)
            right -= 6 * s
        text_x = x + pad + 18 * s
        text_w = right - text_x - 8 * s
        if row['detail']:
            _text(_fit(tr_template(row['label']), text_w, 12.5 * s), text_x, mid + 3 * s, 12.5 * s, TEXT)
            _text(_fit(tr_template(row['detail']), text_w, 10.5 * s), text_x, mid - 14 * s, 10.5 * s, MUTED)
        else:
            _text(_fit(tr_template(row['label']), text_w, 12.5 * s), text_x, mid - 4 * s, 12.5 * s, TEXT)
    label = tr('Check again')
    label_w = _measure(label, 11 * s)
    foot = card_top - card_h - 28 * s
    if foot > bottom:
        hover = _click(bounds, 'setup:recheck:all', (x + (width - label_w) / 2 - 8 * s, foot - 6 * s, label_w + 16 * s, 24 * s),
                       clip=True)
        _text(label, x + (width - label_w) / 2, foot, 11 * s, TEXT if hover else MUTED)


def _draw_welcome(bounds, x, width, bottom, top, s, agent):
    room = top - bottom
    if room < 60 * s:
        return
    rows = setup_check.rows()
    if rows and not setup_check.ready():
        _draw_setup(bounds, x, width, bottom, top, s, agent, rows)
        return
    columns = 2 if width >= 560 * s else 1
    chip_h, gap, intro = 40 * s, 8 * s, 74 * s
    # As many suggestion rows as fit; a short area keeps the title and drops the rest.
    rows = max(0, min(math.ceil(len(SUGGESTIONS) / columns), int((room - intro - 16 * s + gap) / (chip_h + gap))))
    block_h = intro + rows * chip_h + max(0, rows - 1) * gap if rows else 52 * s
    y = bottom + (room + block_h) / 2
    title = tr('What do you want to build?')
    size = 20 * s if _measure(title, 20 * s) <= width else 15 * s
    _text(title, x + (width - _measure(title, size)) / 2, y - size, size, WHITE)
    sub = tr('{agent} works directly in this scene.', agent=agent)
    if _measure(sub + tr(' Describe a change, or start from an idea.'), 12 * s) <= width:
        sub += tr(' Describe a change, or start from an idea.')
    sub = _fit(sub, width, 12 * s)
    _text(sub, x + (width - _measure(sub, 12 * s)) / 2, y - size - 26 * s, 12 * s, MUTED)
    if not rows:
        return
    chip_w = (width - (columns - 1) * gap) / columns
    y -= intro
    for index, suggestion in enumerate(SUGGESTIONS[:rows * columns]):
        suggestion = tr(suggestion)
        cx = x + (index % columns) * (chip_w + gap)
        cy = y - (index // columns) * (chip_h + gap) - chip_h
        hover = _click(bounds, f'sugg:{index}', (cx, cy, chip_w, chip_h), clip=True, payload=suggestion)
        _box(cx, cy, chip_w, chip_h, 12 * s, SURFACE_HI if hover else SURFACE, BORDER, max(1.0, s))
        _text(_fit(suggestion, chip_w - 28 * s, 12 * s), cx + 14 * s, _baseline(cy + chip_h, chip_h, 12 * s),
              12 * s, TEXT if hover else (0.80, 0.82, 0.86, 1.0))


# ── Header and composer ──────────────────────────────────────────────────────

def _ghost_button(bounds, key, x, y, w, h, label, s, size=11.5):
    hover = _click(bounds, key, (x, y, w, h))
    if hover:
        _box(x, y, w, h, 8 * s, SURFACE_HI)
    hud._draw_text_centered(label, x, y, w, h, size=size * s, color=TEXT if hover else MUTED)


def header_buttons(items, room, gap, more_width):
    """Which header buttons fit in `room`, and which go into the More menu.

    `items` are (key, width) in order of importance. Buttons that do not fit are never
    dropped: they move into the More menu, which then takes `more_width` of the room.
    The first button always stays in view. Returns (shown keys, hidden keys).
    """
    if sum(width for _, width in items) + gap * len(items) <= room:
        return [key for key, _ in items], []
    shown, used = [], more_width + gap
    for key, width in items:
        if shown and used + width + gap > room:
            break
        shown.append(key)
        used += width + gap
    return shown, [key for key, _ in items if key not in shown]


def _draw_header(bounds, rw, rh, height, s, running, online):
    pad = 16 * s
    y = rh - height
    _lines([(pad, y), (rw - pad, y)], _alpha(BORDER, .55), s)
    mid = y + height / 2
    from . import ai_workspace
    brand_x = pad
    if ai_workspace.dock_areas(bpy.context.window):
        grip = (pad - 7 * s, mid - 13 * s, 24 * s, 26 * s)
        hover = _click(bounds, 'dock_grip', grip)
        if hover or STATE['dock_drag']:
            _box(*grip, 6 * s, SURFACE_HI)
        for column in (0, 1):
            for dot in (-1, 0, 1):
                hud._draw_circle(pad + column * 4 * s, mid + dot * 4 * s, 1.1 * s, MUTED)
        brand_x += 18 * s
    # Brand mark and name.
    r = 5 * s
    bx = brand_x + r
    gpu.state.blend_set('ALPHA')
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('color', ACCENT)
    batch_for_shader(shader, 'TRI_FAN', {'pos': [(bx, mid + r), (bx + r, mid), (bx, mid - r), (bx - r, mid)]}).draw(shader)
    gpu.state.blend_set('NONE')
    name_x = brand_x + 2 * r + 8 * s
    _text('BlendRelay', name_x, _baseline(y + height, height, 14 * s), 14 * s, TEXT)
    left_end = name_x + _measure('BlendRelay', 14 * s)

    buttons = [('new', tr('+  New chat')), ('history', tr('History')), ('settings', tr('Settings'))]
    if hud.has_console_toggle():
        buttons.append(('console', tr('Console')))
    width_of = {key: _measure(label, 11.5 * s) + 22 * s for key, label in buttons}
    more_width = _measure(tr('More'), 11.5 * s) + 22 * s
    shown, hidden = header_buttons([(key, width_of[key]) for key, _ in buttons],
                                   rw - left_end - 2 * pad, 4 * s, more_width)
    STATE['header_hidden'] = bounds['header_hidden'] = hidden
    buttons = [(key, label) for key, label in buttons if key in shown] + ([('more', tr('More'))] if hidden else [])
    widths = [width_of.get(key, more_width) for key, _ in buttons]
    x = rw - pad
    for (key, label), width in reversed(list(zip(buttons, widths))):
        x -= width
        _ghost_button(bounds, key, x, mid - 14 * s, width, 28 * s, label, s)
        x -= 4 * s

    if running:
        pulse = .5 + .5 * math.sin(time.monotonic() * 5.0)
        label = tr('Switching to your supplement…') if _supplement_pending() else tr('Working')
        dot = (1.0, 0.72, 0.25, .55 + .45 * pulse)
    elif not setup_check.ready():
        dot, label = (1.0, 0.72, 0.25, 1.0), tr('Setup needed')
    elif online:
        dot, label = GOOD, tr('Ready')
    else:
        dot, label = FAINT, tr('Starts when you send')
    dot_x = left_end + 18 * s
    if running and not _supplement_pending():
        # The header stays in view while the conversation scrolls, so it says what is going on.
        step, room = current_step(), x - 8 * s - (dot_x + 12 * s)
        if step and room > _measure(tr('Working · '), 11 * s) + 60 * s:
            label = _fit(tr('Working · {step}', step=step), room - 2 * s, 11 * s)
    drag = STATE['dock_drag']
    if drag:
        label = tr(ai_workspace.DOCK_LABELS.get(drag['side'], 'Drag to a workspace edge'))
    elif STATE['hover'] == 'dock_grip':
        label = tr('Click to choose · Drag to dock')
    if dot_x + 10 * s < x:
        hud._draw_circle(dot_x, mid, 3.5 * s, dot)
        if dot_x + 12 * s + _measure(label, 11 * s) < x - 8 * s:
            _text(label, dot_x + 10 * s, _baseline(y + height, height, 11 * s), 11 * s, MUTED)


def _enum_name(scene, prop, value):
    try:
        return tr(bpy.types.UILayout.enum_item_name(scene, prop, value) or value)
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return value


def _model_chip(scene, backend):
    from . import bridge_ui
    prefix = {'ANTIGRAVITY': 'antigravity', 'CODEX': 'codex', 'CLAUDE': 'claude', 'OPENCODE': 'opencode'}.get(backend)
    if not prefix:
        return None, ''
    prop = f'blendrelay_{prefix}_model'
    value = getattr(scene, prop, bridge_ui.MODEL_DEFAULT)
    if value == bridge_ui.MODEL_DEFAULT:
        label = tr('Default model')
    elif value == bridge_ui.MODEL_CUSTOM:
        label = getattr(scene, prop + '_custom', '').strip() or tr('Custom model')
    else:
        label = _enum_name(scene, prop, value)
    return 'scene.' + prop, label.rsplit('/', 1)[-1]


def _chip(bounds, key, x, y, label, s, max_width):
    """A pill that opens a Blender menu. Returns its width, or 0 when it does not fit."""
    height = 26 * s
    text = _fit(label, max_width - 34 * s, 11.5 * s)
    if not text or max_width < 56 * s or (text != label and len(text) < 6):
        return 0  # A chip cut down to "A…" says nothing; leave it out.
    width = _measure(text, 11.5 * s) + 34 * s
    hover = _click(bounds, key, (x, y, width, height))
    if hover:
        _box(x, y, width, height, 6 * s, SURFACE_HI)
    color = TEXT if hover else MUTED
    _text(text, x + 11 * s, _baseline(y + height, height, 11.5 * s), 11.5 * s, color)
    cx, cy = x + width - 14 * s, y + height / 2
    _lines([(cx - 3.5 * s, cy + 1.5 * s), (cx, cy - 2 * s), (cx + 3.5 * s, cy + 1.5 * s)], color, 1.4 * s)
    return width


def draft_updated(scene, _context):
    """A cleared draft starts a new edit, including when the same text is retyped."""
    if scene.blendrelay_codex_prompt.strip():
        return
    STATE['rewrite_originals'].pop(scene.as_pointer(), None)
    job = STATE['rewrite_job']
    if job and job['scene'] == scene:
        STATE['rewrite_job'] = None


def _rewrite_original(scene):
    entry = STATE['rewrite_originals'].get(scene.as_pointer())
    return entry[1] if entry and entry[0] == scene else None


def _rewrite_label(scene):
    if STATE['rewrite_job'] is not None:
        return tr('Optimizing…')
    return tr('Restore original' if _rewrite_original(scene) is not None else 'Optimize prompt')


def _rewrite_scope(context):
    scene = context.scene
    layer = context.view_layer
    objects = getattr(context, 'selected_objects', None)
    if objects is None:
        objects = (obj for obj in layer.objects if obj.select_get(view_layer=layer))
    selected = tuple(sorted((obj.name, obj.type) for obj in objects))
    active = layer.objects.active
    references = scene_references.snapshot(scene)
    return dict(only_selected=scene.blendrelay_only_selected,
                active_object=active.name if active and (active.name, active.type) in selected else '',
                selected_objects=selected, attached_scene_references=references)


def _intent_activity():
    """Use the same body and references as the visible conversation, including older turns."""
    items = activity()
    for index, item in enumerate(items):
        if item['kind'] == 'user':
            body, references = scene_references.message_parts(item)
            items[index] = dict(item, text=body, scene_refs=references)
    return items


def _request_rewrite(context):
    from . import bridge_ui, prompt_rewrite, rewrite_context, setup_check
    scene = context.scene
    if STATE['rewrite_job'] is not None:
        return
    if (original := _rewrite_original(scene)) is not None:
        scene.blendrelay_codex_prompt = original
        STATE['rewrite_originals'].pop(scene.as_pointer(), None)
        tag_redraw()
        return
    draft = scene.blendrelay_codex_prompt
    if not draft.strip():
        _flash(tr('Write a draft first.'))
        return
    executable = setup_check.find_executable(
        scene.blendrelay_codex_path.strip() or bridge_ui.default_codex_path())
    if not executable:
        _flash(tr('Codex is required to optimize the draft.'))
        return
    follow_scene(scene)
    attachments = tuple(bridge_ui.reference_images(scene))
    chat_folder = Path(_chat['folder']) if _chat['folder'] else None
    scope = _rewrite_scope(context)
    hints, image_paths = rewrite_context.build(draft, _intent_activity(), images=attachments,
                                               scene_refs=scope['attached_scene_references'],
                                               trusted_image_root=chat_folder.parent if chat_folder else None)
    collections = [layer.name for layer in context.view_layer.layer_collection.children if layer.visible_get()]
    hints['scene'] = dict(name=scene.name, visible_collections=collections[:12],
                          only_selected=scope['only_selected'],
                          active_object=scope['active_object'],
                          selected_objects=[dict(name=name, type=kind) for name, kind in scope['selected_objects'][:16]],
                          attached_scene_references=[dict(kind=kind, name=name)
                                                     for kind, name, _library in scope['attached_scene_references'][:24]])
    replies = queue.SimpleQueue()
    STATE['rewrite_job'] = dict(scene=scene, draft=draft, replies=replies, file=bpy.data.filepath,
                                chat=(_chat['key'], _chat['id']), attachments=attachments, scope=scope)

    def work():
        try:
            replies.put(prompt_rewrite.rewrite(executable, draft, context=hints, images=image_paths))
        except Exception:
            replies.put(None)

    threading.Thread(target=work, name='blendrelay-prompt-rewrite', daemon=True).start()
    tag_redraw()


def _poll_rewrite(scene):
    job = STATE['rewrite_job']
    if job is None or _draft_marked(scene):
        return
    try:
        result = job['replies'].get_nowait()
    except queue.Empty:
        return
    STATE['rewrite_job'] = None
    from . import bridge_ui
    draft = job['draft']
    if (job['scene'] != scene or scene.blendrelay_codex_prompt != draft
            or job['file'] != bpy.data.filepath or job['chat'] != (_chat['key'], _chat['id'])
            or job['attachments'] != tuple(bridge_ui.reference_images(scene)) or job['scope'] != _rewrite_scope(bpy.context)):
        _flash(tr('The draft changed. Your current text was kept.'))
    elif result is None:
        _flash(tr('Could not optimize. Your draft was kept.'))
    elif result != draft:
        STATE['rewrite_originals'][scene.as_pointer()] = (scene, draft)
        scene.blendrelay_codex_prompt = result
    else:
        _flash(tr('Your draft is already clear.'))
    tag_redraw()


def _followup_scope(scene):
    context = bpy.context
    selection = _selection_scope(context) if context.scene == scene else None
    return scene, bpy.data.filepath, _chat['key'], _chat['id'], selection


def schedule_followups(scene, reply, source_scope=None):
    """Request actions grounded in the user's goal and the completed Codex turn."""
    from . import bridge_ui, prompt_rewrite, rewrite_context
    items = _intent_activity()
    request = next((item['text'] for item in reversed(items) if item['kind'] == 'user'), '')
    executable = setup_check.find_executable(scene.blendrelay_codex_path.strip() or bridge_ui.default_codex_path())
    if not request or not reply or not executable or not STATE['handler']:
        return
    hints = rewrite_context.build_followup(request, reply, items)
    scope = _followup_scope(scene)
    if source_scope is not None:
        limited = source_scope['only_selected']
        selected = tuple(source_scope['selected'])
        current = scope[-1]
        if limited != (current is not None) or (limited and selected != tuple(name for name, _ in current)):
            return  # The next click would use a different restriction or selection than the completed turn.
        hints['scene_scope'] = dict(name=scene.name, only_selected=limited, selected_objects=selected[:16])
    replies = queue.SimpleQueue()
    STATE['followup_job'] = (scope, replies)

    def work():
        try:
            replies.put(prompt_rewrite.suggest_next(executable, request, reply, context=hints))
        except Exception:
            replies.put(())

    threading.Thread(target=work, name='blendrelay-next-steps', daemon=True).start()


def _poll_followups(scene):
    job = STATE['followup_job']
    if job is None:
        return
    scope, replies = job
    try:
        suggestions = replies.get_nowait()
    except queue.Empty:
        return
    STATE['followup_job'] = None
    if scope == _followup_scope(scene):
        STATE['followups'] = (scope, suggestions)
        tag_redraw()


def _visible_followups(scene):
    from . import bridge_ui
    batch = STATE['followups']
    if batch and batch[0] == _followup_scope(scene) and not scene.blendrelay_codex_prompt.strip() and not _running():
        # An attachment by itself is also a new draft. Never send it with an older suggestion.
        refs = getattr(scene, 'blendrelay_draft_scene_refs', None)
        if not bridge_ui.reference_images(scene) and not (refs and next(scene_references.entries(scene), None)):
            return batch[1]
    return ()


def _use_followup(scene, index):
    suggestions = _visible_followups(scene)
    if not 0 <= index < len(suggestions):
        return False
    scene.blendrelay_codex_prompt = suggestions[index]
    tag_redraw()
    return True


def _send_followup(context, suggestion):
    scene = context.scene
    if STATE['native_scene'] == scene and (editor := STATE['native']):
        if editor.marked():
            return {'CANCELLED'}
        editor.sync(scene)
    if not suggestion or suggestion not in _visible_followups(scene):
        return {'CANCELLED'}
    scene.blendrelay_codex_prompt = suggestion
    result = _send(context)
    tag_redraw()
    return result


def _draw_followups(bounds, scene, x, width, y, s, room, measure_only=False):
    suggestions = _visible_followups(scene)
    if not suggestions:
        return 0
    if not measure_only:
        bounds['followup_choices'] = suggestions
    columns = len(suggestions) if width >= 600 * s else 1
    gap, heading, padding = 6 * s, 21 * s, 9 * s
    font_size, line_height = 11.5 * s, 16 * s
    card_width = (width - (columns - 1) * gap) / columns
    lines = [_wrap(draft, card_width - 2 * padding, font_size) for draft in suggestions]
    card_lines = [len(card) for card in lines]
    card_lines[0] += 1  # Reserve a line for the recommended badge.
    row_heights = [
        max(card_lines[start:start + columns]) * line_height + 2 * padding
        for start in range(0, len(card_lines), columns)
    ]
    height = heading + sum(row_heights) + gap * len(row_heights)
    if height > room:
        if not measure_only:
            label = tr('Suggested next steps')
            button = (x, y + 2 * s, min(width, _measure(label, 11 * s) + 26 * s), 26 * s)
            hot = _click(bounds, 'followup_menu', button)
            _box(*button, 8 * s, SURFACE_HI if hot else SURFACE, BORDER)
            hud._draw_text_centered(label, *button, size=11 * s, color=TEXT)
        return 30 * s
    if measure_only:
        return height

    heading_label = _fit(tr('Suggested next steps · Click to run'), width - 6 * s, 11 * s)
    _text(heading_label, x + 3 * s, y + height - 13 * s, 11 * s, MUTED)
    top = y + height - heading
    for index, card in enumerate(lines):
        row, col = divmod(index, columns)
        bx = x + col * (card_width + gap)
        card_top = top - sum(row_heights[:row]) - row * gap
        rect = (bx, card_top - row_heights[row], card_width, row_heights[row])
        hot = _click(bounds, f'followup:{index}', rect)
        recommended = index == 0
        fill = (0.14, 0.18, 0.23, 1.0) if recommended else SURFACE
        edge = (0.27, 0.39, 0.49, 1.0) if recommended else BORDER
        _box(*rect, 9 * s, SURFACE_HI if hot else fill, edge)
        baseline = _baseline(card_top - padding, line_height, font_size)
        if recommended:
            _text(tr('Recommended · Tab to draft'), bx + padding, baseline, 10.5 * s, ACCENT)
            baseline -= line_height
        for line in card:
            _text(line, bx + padding, baseline, font_size, TEXT)
            baseline -= line_height
    return height


def _chat_lane(width, scale):
    lane = min(CHAT_WIDTH * scale, width - 2 * CHAT_INSET * scale)
    return (width - lane) / 2, lane


def _draw_composer_options(bounds, scene, left, width, s, agent, running):
    y = 20 * s
    right = left + width
    icon_size = 26 * s
    plus = (left, y, icon_size, icon_size)
    camera = (left + icon_size + 2 * s, y, icon_size, icon_size)
    for action, rect in (('attach', plus), ('capture_viewport', camera)):
        hot = _click(bounds, action, rect)
        _box(*rect, 8 * s, SURFACE_HI if hot else (0.19, 0.21, 0.25, 1.0))
    center_x = plus[0] + icon_size / 2
    center_y = y + icon_size / 2
    _lines([(center_x - 4 * s, center_y), (center_x + 4 * s, center_y)], TEXT, 1.5 * s)
    _lines([(center_x, center_y - 4 * s), (center_x, center_y + 4 * s)], TEXT, 1.5 * s)
    x = camera[0]
    _box(x + 6 * s, y + 8 * s, 14 * s, 10 * s, 2 * s, _alpha(COMPOSER_PANEL, 0), TEXT)
    _box(x + 9 * s, y + 17 * s, 7 * s, 3 * s, s, TEXT)
    hud._draw_circle(x + 13 * s, y + 13 * s, 2.4 * s, TEXT)

    x = camera[0] + icon_size + 10 * s
    _lines([(x - 5 * s, y + 5 * s), (x - 5 * s, y + 21 * s)], BORDER, s)
    send_label = tr('Send now' if running else 'Send')
    narrow_actions = width < 260 * s
    send_width = 34 * s if running and narrow_actions else max(64 * s, _measure(send_label, 11.5 * s) + 20 * s)
    send_box = (right - send_width, y, send_width, icon_size)
    enabled = bool(scene.blendrelay_codex_prompt.strip()) and not _supplement_pending()
    hot = _click(bounds, 'composer_send', send_box) if enabled else False
    color = (0.51, 0.79, 1.0, 1.0) if enabled else SURFACE_HI
    _box(*send_box, 8 * s, _alpha(color, 1 if hot else .88))
    ink = BG if enabled else MUTED
    bx, by, bw, bh = send_box
    if running:
        hud._draw_text_centered('↑' if narrow_actions else send_label, *send_box, size=11 * s, color=ink)
        if hot:
            bounds['rewrite_hint'] = tr('Continue the current task with this supplement')
    else:
        hud._draw_text_centered(send_label, bx, by, bw - 12 * s, bh, size=11.5 * s, color=ink)
        tip = bx + bw - 14 * s
        _lines([(tip - 3 * s, center_y), (tip, center_y + 3 * s), (tip + 3 * s, center_y)], ink, 1.4 * s)
        _lines([(tip, center_y + 3 * s), (tip, center_y - 4 * s)], ink, 1.4 * s)
    right -= send_width + 6 * s
    if running:
        label = tr('Queue follow-up')
        queue_width = icon_size if width < 290 * s else max(60 * s, _measure(label, 11 * s) + 16 * s)
        queue_box = (right - queue_width, y, queue_width, icon_size)
        hot = _click(bounds, 'composer_queue', queue_box) if enabled else False
        _box(*queue_box, 8 * s, SURFACE_HI if hot else SURFACE)
        hud._draw_text_centered('≡' if queue_width == icon_size else label, *queue_box, size=11 * s,
                                color=TEXT if enabled else MUTED)
        if hot:
            bounds['rewrite_hint'] = label
        right -= queue_width + 6 * s
        stop_box = (right - icon_size, y, icon_size, icon_size)
        hot = _click(bounds, 'composer_stop', stop_box)
        _box(*stop_box, 8 * s, SURFACE_HI if hot else SURFACE)
        _box(stop_box[0] + 9 * s, center_y - 4 * s, 8 * s, 8 * s, 2 * s, TEXT)
        if hot:
            bounds['rewrite_hint'] = tr('Stop')
        right -= 32 * s

    label = _rewrite_label(scene)
    original = _rewrite_original(scene)
    busy = STATE['rewrite_job'] is not None
    can_rewrite = (bool(scene.blendrelay_codex_prompt.strip()) or original is not None) and not busy
    rewrite_box = (right - icon_size, y, icon_size, icon_size)
    hot = _click(bounds, 'rewrite', rewrite_box)
    _box(*rewrite_box, 8 * s, SURFACE_HI if hot and can_rewrite else SURFACE)
    ink = ACCENT if can_rewrite else MUTED if busy else FAINT
    cx = rewrite_box[0] + icon_size / 2
    if busy:
        phase = time.monotonic() * 6
        for index in range(3):
            alpha = .55 + .45 * math.sin(phase - index)
            hud._draw_circle(cx + (index - 1) * 4 * s, center_y, 1.1 * s, _alpha(ink, alpha))
    elif original is not None:
        shape = [(-4, 2), (2, 2), (4, 0), (4, -2), (2, -4), (-1, -4)]
        _lines([(cx + px * s, center_y + py * s) for px, py in shape], ink, 1.4 * s)
        _lines([(cx - s, center_y + 5 * s), (cx - 4 * s, center_y + 2 * s),
                (cx - s, center_y - s)], ink, 1.4 * s)
    else:
        for dx, dy, radius in ((-1, -1, 5), (4, 4, 2.6)):
            px, py = cx + dx * s, center_y + dy * s
            points = [(0, radius), (1.1, 1.1), (radius, 0), (1.1, -1.1), (0, -radius),
                      (-1.1, -1.1), (-radius, 0), (-1.1, 1.1), (0, radius)]
            _lines([(px + ax * s, py + ay * s) for ax, ay in points], ink, 1.3 * s)
    if hot:
        bounds['rewrite_hint'] = label

    model_path, model = _model_chip(scene, scene.blendrelay_agent_backend)
    STATE['payload']['agent'] = 'scene.blendrelay_agent_backend'
    STATE['payload']['model'] = model_path
    STATE['payload']['workflow'] = 'scene.blendrelay_task_mode'
    workflow = _enum_name(scene, 'blendrelay_task_mode', scene.blendrelay_task_mode)
    choices = [('agent', agent)]
    if model_path:
        choices.append(('model', model))
    choices.append(('workflow', workflow))
    available = rewrite_box[0] - x - 6 * s
    if available < sum(max(56 * s, _measure(label, 11.5 * s) + 34 * s) for _, label in choices):
        if available < 60 * s:
            options = (x, y, icon_size, icon_size)
            hot = _click(bounds, 'composer_options', options)
            _box(*options, 8 * s, SURFACE_HI if hot else SURFACE)
            for offset in (-4, 0, 4):
                hud._draw_circle(x + (13 + offset) * s, center_y, 1.15 * s, TEXT)
        else:
            _chip(bounds, 'composer_options', x, y, tr('Chat options'), s, available)
        return
    for action, label in choices:
        x += _chip(bounds, action, x, y, label, s, _measure(label, 11.5 * s) + 35 * s)


def _draw_chat_attachments(bounds, scene, x, width, s, measure_only=False, start=None, compact=False):
    """Show attachment previews only when the draft has images."""
    from . import bridge_ui
    refs = bridge_ui.reference_images(scene)
    attached = tuple(scene_references.entries(scene))
    if not refs and not attached:
        return 0
    y = start if start is not None else (COMPOSER_TOOLBAR_HEIGHT + 5) * s
    tile = (32 if compact else 52) * s
    image_height = (tile + 10 * s) if refs else 0
    scene_height = 32 * s if attached else 0
    if measure_only:
        return y + image_height + scene_height

    if attached:
        _, kind, item = attached[0]
        caption = scene_references.label(kind, item.name)
        if len(attached) > 1:
            caption = tr('{count} scene references', count=len(attached)) + ' · ' + item.name
        _chip(bounds, 'scene_refs', x, y + image_height + 4 * s, caption, s, width)

    # Attached images: thumbnails that open large, each with a remove button.
    gap = 8 * s
    cx, cy = x, y + 5 * s
    fit = max(1, int((width + gap) // (tile + gap)))
    shown = refs if len(refs) <= fit else refs[:fit]
    for index, _path in enumerate(shown):
        more = len(refs) - fit if (len(refs) > fit and index == fit - 1) else 0
        bx, by, br = cx + tile - 10 * s, cy + tile - 10 * s, 7.5 * s
        # Registered before the tile so the remove button wins the click.
        remove = (not more) and _click(bounds, f'ref:{index}', (bx - br - 2 * s, by - br - 2 * s,
                                                                2 * br + 4 * s, 2 * br + 4 * s))
        _draw_tile(bounds, f'refview:{index}', refs, index, cx, cy, tile, tile, s, 9 * s, more=more)
        if not more:
            hud._draw_circle(bx, by, br, (0.86, 0.29, 0.32, 1.0) if remove else (0.05, 0.06, 0.07, 0.80), segs=20)
            _lines([(bx - 2.6 * s, by + 2.6 * s), (bx + 2.6 * s, by - 2.6 * s)], WHITE, 1.4 * s)
            _lines([(bx - 2.6 * s, by - 2.6 * s), (bx + 2.6 * s, by + 2.6 * s)], WHITE, 1.4 * s)
        cx += tile + gap

    return y + image_height + scene_height


def _round_button(bounds, key, cx, cy, radius, s):
    hover = _click(bounds, key, (cx - radius, cy - radius, 2 * radius, 2 * radius))
    hud._draw_circle(cx, cy, radius, SURFACE_HI if hover else _alpha(SURFACE, .92), segs=28)
    return TEXT if hover else MUTED


def _draw_lightbox(bounds, box, rw, rh, s, full_width):
    """One picture large over the chat; only its own controls take clicks while it is open."""
    paths = box['paths']
    box['index'] = index = max(0, min(len(paths) - 1, box['index']))
    path = paths[index]
    bounds['click'], bounds['clip'] = {}, set()
    _box(0, 0, full_width, rh, 0, (0.035, 0.038, 0.045, 0.97))
    many = len(paths) > 1
    side, top_h, bottom_h = (60 if many else 24) * s, 52 * s, 46 * s
    room_w, room_h = max(40.0, rw - 2 * side), max(40.0, rh - top_h - bottom_h)
    ratio = chat_images.aspect(path)
    full = chat_images.full_size(path)
    w = min(room_w, room_h * ratio)
    if full:
        w = min(w, full[0] * 2 * s)  # A small picture is not blown up into a blur.
    h = w / ratio
    x, y = (rw - w) / 2, bottom_h + (room_h - h) / 2
    state = chat_images.draw(path, x, y, w, h, 8 * s)
    if state != 'ready':
        _box(x, y, w, h, 8 * s, SURFACE, BORDER, max(1.0, s))
        hud._draw_text_centered(tr('This image is no longer available') if state == 'failed' else tr('Loading…'),
                                x, y, w, h, size=12 * s, color=MUTED)
    bounds['lightbox_image'] = (x, y, w, h)

    parts = [str(path).replace('\\', '/').rsplit('/', 1)[-1]]
    if full:
        parts.append(f'{full[0]} × {full[1]}')
    if many:
        parts.append(f'{index + 1} of {len(paths)}')
    caption = _fit(' · '.join(parts), rw - 56 * s, 11.5 * s)
    pill_w = _measure(caption, 11.5 * s) + 28 * s
    _box((rw - pill_w) / 2, 9 * s, pill_w, 28 * s, 14 * s, SURFACE, BORDER, max(1.0, s))
    hud._draw_text_centered(caption, (rw - pill_w) / 2, 9 * s, pill_w, 28 * s, size=11.5 * s, color=TEXT)

    cx, cy = rw - 30 * s, rh - 26 * s
    color = _round_button(bounds, 'lb:close', cx, cy, 15 * s, s)
    _lines([(cx - 4.5 * s, cy + 4.5 * s), (cx + 4.5 * s, cy - 4.5 * s)], color, 1.6 * s)
    _lines([(cx - 4.5 * s, cy - 4.5 * s), (cx + 4.5 * s, cy + 4.5 * s)], color, 1.6 * s)
    if many:
        mid = bottom_h + room_h / 2
        for key, bx, direction in (('lb:prev', 30 * s, -1), ('lb:next', rw - 30 * s, 1)):
            color = _round_button(bounds, key, bx, mid, 17 * s, s)
            _lines([(bx - 2.5 * s * direction, mid + 6 * s), (bx + 3.5 * s * direction, mid),
                    (bx - 2.5 * s * direction, mid - 6 * s)], color, 1.8 * s)


def draw_editor():
    context = bpy.context
    if not is_ai_space(context.space_data):
        return
    region = context.region
    if region is None or region.type != 'WINDOW':
        return
    scene = context.scene
    from . import bridge_ui
    s = _ui_scale()
    rw, rh = _canvas_width(context.area, region), region.height
    geometry = _composer_geometry(context.window, context.area, region, rw, s)
    bounds = {'click': {}, 'clip': set(), 'geometry': geometry}
    key = region.as_pointer()
    native_host = STATE['native_owner'] == geometry[0]
    if native_host:
        rect = STATE['native_rect']
        if rect and rect[0] != geometry:
            # Avoid briefly showing the old field over a resized or re-docked chat.
            _set_native_visible(False)
            STATE['native_rect'] = None

    _box(0, 0, region.width, rh, 0, BG)  # Cover the node editor's grid.
    if not _composer_fits(rw, rh, s):
        if native_host:
            STATE['native_rect'] = None
            _set_native_visible(False)
        STATE['bounds'][key] = bounds
        crowded = rw < region.width and region.width >= MIN_WIDTH * s and rh >= 220 * s
        label = tr('Hide sidebar')
        width = _measure(label, 11.5 * s) + 24 * s
        button = crowded and rw >= width + 24 * s
        message = (tr('Make this area larger to chat with BlendRelay.') if not crowded
                   else tr('The settings sidebar leaves no room for the chat.') if button
                   else tr('Click to hide the sidebar.'))
        lines = _wrap(message, max(40, rw - 24 * s), 11 * s)
        for index, line in enumerate(lines):
            _text(line, 12 * s, rh - 30 * s - index * 16 * s, 11 * s, MUTED)
        if crowded:
            # The whole strip left of the sidebar hides it; the button shows that when it fits.
            hover = _click(bounds, 'hide_sidebar', (0, 0, rw, rh))
            if button:
                y = rh - 30 * s - len(lines) * 16 * s - 22 * s
                _box(12 * s, y, width, 28 * s, 14 * s, SURFACE_HI if hover else SURFACE, BORDER, max(1.0, s))
                hud._draw_text_centered(label, 12 * s, y, width, 28 * s, size=11.5 * s, color=TEXT)
        return

    running = _running()
    online = bool(bridge_ui.STATE.get('connection') and bridge_ui.STATE.get('online'))
    backend = getattr(scene, 'blendrelay_agent_backend', 'CODEX')
    agent = bridge_ui.agent_display_name(backend)
    header_h = 44 * s
    x, width = _chat_lane(rw, s)

    # The transcript extends to the bottom of the editor. End padding lets the
    # newest reply clear the floating draft without limiting the scroll viewport.
    panel_bottom = 10 * s
    compact = rh < 335 * s
    input_height = (28 if rh < 255 * s else 42 if compact else 86) * s
    input_bottom = 56 * s
    field_top = input_bottom + input_height
    attachment_y = field_top + 2 * s
    attachment_top = _draw_chat_attachments(bounds, scene, x, width, s, True, start=attachment_y, compact=compact)
    draft_top = max(field_top, attachment_top) + 8 * s
    queue_y = draft_top + 6 * s
    queue_height = _draw_queue_notice(bounds, scene, x, queue_y, width, s, measure_only=True)
    suggestions_y = queue_y + queue_height
    suggestions_room = rh - header_h - suggestions_y - 24 * s
    suggestions_h = _draw_followups(bounds, scene, x, width, suggestions_y, s, suggestions_room, measure_only=True)
    covered_top = suggestions_y + suggestions_h + 4 * s
    conv_top = rh - header_h
    bounds['conv'] = (0, 0, rw, conv_top)
    if activity() or running:
        _draw_conversation(bounds, x, width, 0, conv_top, s, running, agent, covered_top)
    else:
        _draw_welcome(bounds, x, width, min(covered_top, conv_top - 12 * s), conv_top, s, agent)
    _box(0, conv_top, region.width, header_h, 0, BG)

    card = (x - 8 * s, panel_bottom, width + 16 * s, draft_top - panel_bottom)
    bounds['composer_card'] = card
    if queue_height or suggestions_h:
        bounds['composer_supplement'] = (x - 8 * s, queue_y - 4 * s, width + 16 * s, covered_top - queue_y + 4 * s)
        _box(*bounds['composer_supplement'], 10 * s, BG)
    _box(card[0] - 1 * s, card[1] - 3 * s, card[2] + 2 * s, card[3], 16 * s, (0, 0, 0, .30))
    _box(*card, 15 * s, COMPOSER_PANEL, BORDER)
    _lines([(x, 52 * s), (x + width, 52 * s)], _alpha(BORDER, .7), s)
    field = (x + 3 * s, input_bottom, width - 6 * s, input_height)
    bounds['composer_field'] = field
    if native_host:
        STATE['native_rect'] = (geometry, (region.x + field[0], region.y + field[1], field[2], field[3]))
    followups = _visible_followups(scene)
    placeholder = (followups[0] if followups else
                   tr('Write a follow-up…' if running else 'Describe what you want to see…'))
    if native_host and STATE['native_visible']:
        editor = STATE['native']
        if not scene.blendrelay_codex_prompt and not editor.marked() and not editor.current():
            _text(_fit(placeholder, field[2], 15 * s), field[0], field_top - 21 * s, 15 * s, FAINT)
    else:
        bounds['prompt'] = field
        hud._draw_prompt_editor(scene, bounds, *field, s, region, placeholder=placeholder, hint='', compact=True)

    _draw_header(bounds, rw, rh, header_h, s, running, online)
    _draw_composer_options(bounds, scene, x, width, s, agent, running)
    _draw_chat_attachments(bounds, scene, x, width, s, start=attachment_y, compact=compact)
    _draw_queue_notice(bounds, scene, x, queue_y, width, s)
    _draw_followups(bounds, scene, x, width, suggestions_y, s, suggestions_room)

    above = min(covered_top + 2 * s, conv_top - 28 * s)
    if hint := bounds.get('rewrite_hint'):
        hint_width = _measure(hint, 11 * s) + 18 * s
        hint_x = x + width - hint_width
        _box(hint_x, above, hint_width, 24 * s, 8 * s, SURFACE_HI, BORDER)
        hud._draw_text_centered(hint, hint_x, above, hint_width, 24 * s, size=11 * s, color=TEXT)
    if STATE['scroll'] > 30 * s:
        label = tr('Jump to latest')
        pill_w = _measure(label, 11 * s) + 26 * s
        px = x + (width - pill_w) / 2
        hover = _click(bounds, 'jump', (px, above, pill_w, 26 * s))
        _box(px, above, pill_w, 26 * s, 13 * s, SURFACE_HI if hover else SURFACE, BORDER, max(1.0, s))
        hud._draw_text_centered(label, px, above, pill_w, 26 * s, size=11 * s, color=TEXT)
        above += 34 * s
    if hud.HUD_STATE['flash_msg'] and time.monotonic() - hud.HUD_STATE['flash_time'] < 2.5:
        message = _fit(hud.HUD_STATE['flash_msg'], width - 40 * s, 11.5 * s)
        toast_w = _measure(message, 11.5 * s) + 28 * s
        _box(x + (width - toast_w) / 2, above, toast_w, 28 * s, 14 * s, SURFACE_HI, BORDER, max(1.0, s))
        hud._draw_text_centered(message, x + (width - toast_w) / 2, above, toast_w, 28 * s, size=11.5 * s, color=TEXT)

    box = STATE['lightbox']
    if box and box.get('region') == key:
        _draw_lightbox(bounds, box, rw, rh, s, region.width)
    draw_dock_preview(context)
    STATE['bounds'][key] = bounds


# ── Input (called by the HUD's modal operator) ──────────────────────────────

def _flash(message):
    hud.HUD_STATE['flash_msg'] = message
    hud.HUD_STATE['flash_time'] = time.monotonic()


def _draft_marked(scene):
    editor = STATE['native']
    return bool(editor and STATE['native_scene'] == scene and editor.marked())


def draft_submission(scene):
    from . import bridge_ui
    return dict(draft=scene.blendrelay_codex_prompt,
                attachments=tuple(bridge_ui.reference_images(scene)),
                scene_refs=scene_references.snapshot(scene))


def clear_submitted_draft(scene):
    from . import bridge_ui
    scene.blendrelay_codex_prompt = ''
    bridge_ui.set_reference_images(scene, ())
    scene.blendrelay_draft_scene_refs.clear()
    if STATE['native'] and STATE['native_scene'] == scene:
        STATE['native'].sync(scene)
    tag_redraw()


def own_followup(scene, submission, run=None):
    return dict(submission, id=uuid.uuid4().hex, scene=scene.as_pointer(), file=bpy.data.filepath,
                workspace=_chat['key'], chat=_chat['id'], run=run, status='waiting')


def _queue_scope_matches(scene, entry):
    workspace = scene.get('blendrelay_workspace_id', '')
    return (entry['file'] == bpy.data.filepath and entry['chat'] == _chat['id']
            and entry['workspace'] == _chat['key'] == workspace
            and (entry['scene'] == scene.as_pointer() or bool(workspace and entry['file'])))


def _queued_for(scene):
    return [entry for entry in STATE['queued_followups'] if _queue_scope_matches(scene, entry)]


def queued_attachment_paths():
    return tuple(path for entry in STATE['queued_followups'] for path in entry['attachments'])


def _selection_scope(context):
    if not getattr(context.scene, 'blendrelay_only_selected', False):
        return None
    return tuple(sorted((obj.name, obj.library.filepath if obj.library else '')
                        for obj in (getattr(context, 'selected_objects', ()) or ())))


def recovery_followups(run_id, *, exclude=None):
    """The part of the queue that belongs to one active recoverable turn."""
    return [{key: entry[key] for key in ('id', 'draft', 'attachments', 'scene_refs', 'selection')}
            for entry in STATE['queued_followups'] if run_id and entry['run'] == run_id
            and entry['id'] != exclude]


def restore_recovery_followups(scene, run_id, entries):
    """Rebind saved follow-ups only after the exact project and turn resumed."""
    if not entries:
        return
    restored = []
    for entry in entries:
        pending = own_followup(scene, entry, run=run_id)
        pending['id'] = entry['id']
        pending['attachments'] = tuple(entry['attachments'])
        pending['scene_refs'] = tuple(tuple(ref) for ref in entry['scene_refs'])
        if entry['selection'] is not None:
            pending['selection'] = tuple(tuple(item) for item in entry['selection'])
        restored.append(pending)
    ids = {entry['id'] for entry in restored}
    queue = STATE['queued_followups']
    queue[:] = [entry for entry in queue if entry['id'] not in ids] + restored
    tag_redraw()


def move_queued_followups(run_id, filepath):
    for entry in STATE['queued_followups']:
        if run_id and entry['run'] == run_id:
            entry['file'] = filepath


def _queue_followup(context):
    from . import bridge_ui
    scene = context.scene
    run_id = bridge_ui.STATE.get('active_agent_run_id')
    if not run_id or not bridge_ui.run_is_here():
        _flash(tr('This draft belongs to another task. It was kept.'))
        return False
    submission = draft_submission(scene)
    if not scene.is_editable or not submission['draft'].strip() or _draft_marked(scene):
        return False
    pending = own_followup(scene, submission, run_id)
    pending['selection'] = _selection_scope(context)
    STATE['queued_followups'].append(pending)
    if not bridge_ui.save_recovery_followups(run_id):
        STATE['queued_followups'].remove(pending)
        return False
    clear_submitted_draft(scene)
    return True


def keep_unsent_followup(entry):
    entry.update(status='held', run=None)
    STATE['queued_followups'].append(entry)
    _flash(tr('Your supplement is saved in the pending list.'))
    tag_redraw()


def transfer_queued_followup(old_run, new_run):
    if old_run and new_run:
        for entry in STATE['queued_followups']:
            if entry['run'] == old_run:
                entry.update(run=new_run, status='waiting')


def finish_queued_followup(run_id, success):
    matches = [entry for entry in STATE['queued_followups'] if run_id and entry['run'] == run_id]
    if not matches:
        return False
    for entry in matches:
        entry.update(status='ready' if success else 'held', run=run_id if success else None)
    if not success:
        _flash(tr('Your supplement is saved in the pending list.'))
    tag_redraw()
    return success


def _poll_queued_followup(context):
    from . import bridge_ui
    if _running() or bridge_ui.reported_run_id():
        return
    pending = next((entry for entry in _queued_for(context.scene) if entry['status'] == 'ready'), None)
    if not pending:
        return
    completed_run = pending['run']
    if pending['scene'] != context.scene.as_pointer() or pending['selection'] != _selection_scope(context):
        finish_queued_followup(completed_run, False)
        _flash(tr('The scene or selection changed. Review the pending supplement.'))
        return
    try:
        bridge_ui.start_agent(context, submission=pending)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        finish_queued_followup(completed_run, False)
        _flash(tr('Could not send the supplement: {error}', error=str(error)))
        return
    STATE['queued_followups'].remove(pending)
    transfer_queued_followup(completed_run, bridge_ui.STATE.get('active_agent_run_id'))
    tag_redraw()


def _return_queued_followup(context, entry_id):
    from . import bridge_ui
    scene = context.scene
    pending = next((entry for entry in _queued_for(scene) if entry['id'] == entry_id), None)
    if pending is None:
        return False
    if STATE['native'] and STATE['native_scene'] == scene:
        if _draft_marked(scene):
            return False
        STATE['native'].sync(scene)
    draft = draft_submission(scene)
    # Returning an item also cancels its automatic send. A newer draft stays intact.
    if not bridge_ui.save_recovery_followups(pending['run'], exclude=pending['id']):
        return False
    pending.update(status='held', run=None)
    if draft['draft'].strip() or draft['attachments'] or draft['scene_refs']:
        _flash(tr('Finish the current draft before returning this supplement.'))
        tag_redraw()
        return False
    scene.blendrelay_codex_prompt = pending['draft']
    images = bridge_ui.set_reference_images(scene, pending['attachments'])
    references = scene_references.restore_snapshot(scene, pending['scene_refs'])
    STATE['queued_followups'].remove(pending)
    if len(images) < len(pending['attachments']) or references < len(pending['scene_refs']):
        _flash(tr('The draft was restored. Some attachments are no longer available.'))
    tag_redraw()
    return True


def _open_queue_menu(context, area, region):
    def draw(menu, menu_context):
        layout = menu.layout
        layout.ui_units_x = 28
        for index, entry in enumerate(_queued_for(menu_context.scene)):
            if index:
                layout.separator()
            paused = entry['status'] == 'held'
            layout.label(text=tr('Paused supplement' if paused else 'Queued supplement'))
            scale = _ui_scale()
            lines = _wrap(entry['draft'], 360 * scale, 13 * scale)
            for line in lines[:2]:
                layout.label(text=line)
            if len(lines) > 2:
                layout.label(text='…')
            layout.operator(BR_OT_ReturnFollowup.bl_idname,
                            text=tr('Return to draft' if paused else 'Cancel queue and return to draft'),
                            icon='LOOP_BACK').entry_id = entry['id']

    with context.temp_override(area=area, region=region):
        context.window_manager.popup_menu(draw)


def _draw_queue_notice(bounds, scene, x, y, width, scale, measure_only=False):
    entries = _queued_for(scene)
    if not entries:
        return 0
    height = 29 * scale
    if measure_only:
        return height
    box = (x, y, width, 25 * scale)
    hot = _click(bounds, 'manage_followups', box)
    _box(*box, 7 * scale, SURFACE_HI if hot else SURFACE, BORDER)
    queued = sum(entry['status'] != 'held' for entry in entries)
    label = (tr('{count} queued supplements', count=queued) if queued == len(entries) else
             tr('{count} pending supplements', count=len(entries)))
    _text(_fit(label, width - 42 * scale, 11 * scale), x + 9 * scale, y + 8 * scale, 11 * scale, TEXT)
    hud._draw_text_centered('›', x + width - 26 * scale, y, 26 * scale, box[3], size=16 * scale, color=TEXT)
    return height


def _send(context):
    if _running() or not hud._submit_agent_prompt(context):
        return {'CANCELLED'}
    from . import bridge_ui
    STATE['rewrite_originals'].pop(context.scene.as_pointer(), None)
    job = STATE['rewrite_job']
    if job and job['scene'] == context.scene:
        STATE['rewrite_job'] = None
    context.scene.blendrelay_codex_prompt = ''
    bridge_ui.detach_sent_references(context.scene)
    STATE['scroll'] = 0.0
    return {'FINISHED'}


def _ensure_bottom_header(window, area):
    """Move the node header only in an area displaying the BlendRelay chat."""
    space = area.spaces.active
    if not space.show_region_header:
        with bpy.context.temp_override(window=window, screen=window.screen, area=area):
            space.show_region_header = True
    header = next((region for region in area.regions if region.type == 'HEADER'), None)
    if header and header.height > 1 and header.y > area.y + area.height / 2:
        with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=header):
            bpy.ops.screen.region_flip()


_original_node_header = None


def _send_bounds(region):
    scale = _ui_scale()
    height = min(20 * scale, region.height - 4 * scale)
    width = 64 * scale
    right = region.width - 8 * scale
    if region.type == 'HEADER':
        x, lane = _chat_lane(region.width, scale)
        right = x + lane
    return (right - width, (region.height - height) / 2, width, height)


def _header_actions(region):
    running = _running()
    rect = _send_bounds(region)
    if region.type == 'TOOL_HEADER' and running:
        return (('stop', rect, tr('Stop')),)
    send = ('send', rect, tr('Send now' if running else 'Send'))
    if not running:
        return (send,)
    x, y, width, height = rect
    return (('queue', (x - width - 4 * _ui_scale(), y, width, height), tr('Queue follow-up')), send)


def draw_prompt_field(layout, context, *, attachment=False):
    scale = _ui_scale()
    left = _header_actions(context.region)[0][1][0]
    inset = 8 * scale
    if not attachment:
        inset, _ = _chat_lane(context.region.width, scale)
        spacer = layout.row()
        spacer.ui_units_x = max(0.05, (inset - 8 * scale) / (20 * scale))
        spacer.label(text='')
    row = layout.row(align=True)
    row.ui_units_x = max(4, (left - inset - 8 * scale) / (20 * scale))
    if attachment:
        row.menu('BLENDRELAY_MT_chat_attachments', text='', icon='ADD')
        row.menu('BLENDRELAY_MT_capture', text='', icon='IMAGE_DATA')
    placeholder = tr('Write a follow-up…' if not attachment and _running() else 'Type your message…')
    if not attachment and (followups := _visible_followups(context.scene)):
        placeholder = followups[0]
    row.prop(context.scene, 'blendrelay_codex_prompt', text='', placeholder=placeholder)


def _draw_chat_header(self, context):
    if is_ai_space(context.space_data):
        if not _composer_fits(context.area.width, context.area.height, _ui_scale()):
            draw_prompt_field(self.layout, context)
    else:
        _original_node_header(self, context)


def _draw_header_send():
    context = bpy.context
    if (not is_ai_space(context.space_data)
            or _composer_fits(context.area.width, context.area.height, _ui_scale())):
        return
    draw_send_button(context.region)


def draw_send_button(region):
    from . import bridge_ui
    scene = bpy.context.scene
    has_draft = bool(scene.blendrelay_codex_prompt.strip() or bridge_ui.reference_images(scene)) and not _supplement_pending()
    for action, rect, label in _header_actions(region):
        color = ACCENT if action == 'send' and has_draft else SURFACE_HI if action == 'stop' else SURFACE
        ink = BG if color == ACCENT else TEXT if action == 'stop' or has_draft else FAINT
        _box(*rect, 5 * _ui_scale(), color)
        hud._draw_text_centered(label, *rect, size=11 * _ui_scale(), color=ink)


def _redraw_dock(window):
    for area in window.screen.areas:
        area.tag_redraw()


def handle_dock_drag(context, event):
    drag = STATE['dock_drag']
    if not drag or context.window != drag['window']:
        return False
    from . import ai_workspace
    window = context.window
    if event.type == 'ESC' and event.value == 'PRESS':
        STATE['dock_drag'] = None
        _redraw_dock(window)
        return True
    if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
        if abs(event.mouse_x - drag['start'][0]) + abs(event.mouse_y - drag['start'][1]) >= 10:
            drag['moved'] = True
        drag['side'] = ai_workspace.edge_at(window, event.mouse_x, event.mouse_y) if drag['moved'] else None
        _redraw_dock(window)
        return True
    if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
        STATE['dock_drag'] = None
        distance = abs(event.mouse_x - drag['start'][0]) + abs(event.mouse_y - drag['start'][1])
        if drag['moved'] or distance >= 10:
            side = ai_workspace.edge_at(window, event.mouse_x, event.mouse_y)
            if side:
                ai_workspace.queue_dock(window, side)
        else:
            areas = ai_workspace.dock_areas(window)
            if areas:
                chat = areas[1]
                region = next((item for item in chat.regions if item.type == 'WINDOW'), None)
                if region:
                    with context.temp_override(area=chat, region=region):
                        bpy.ops.wm.call_menu('INVOKE_DEFAULT', name=ai_workspace.BLENDRELAY_MT_dock_position.bl_idname)
        _redraw_dock(window)
        return True
    return False


def draw_dock_preview(context):
    drag = STATE['dock_drag']
    if not drag or not drag['side'] or drag['window'] != context.window:
        return
    from . import ai_workspace
    areas = ai_workspace.dock_areas(context.window)
    region = context.region
    if not areas or not region or region.type != 'WINDOW':
        return
    side = drag['side']
    width, height = region.width, region.height
    thickness = 5 * _ui_scale()
    area = context.area
    if side == 'LEFT' and area.x == min(a.x for a in areas):
        rect = (0, 0, thickness, height)
    elif side == 'RIGHT' and area.x + area.width == max(a.x + a.width for a in areas):
        rect = (width - thickness, 0, thickness, height)
    elif side == 'BOTTOM' and area.y == min(a.y for a in areas):
        rect = (0, 0, width, thickness)
    elif side == 'TOP' and area.y + area.height == max(a.y + a.height for a in areas):
        rect = (0, height - thickness, width, thickness)
    else:
        return
    _box(*rect, 0, ACCENT)


def handle_header_event(context, event):
    # The text widget can consume the press to commit the draft. On release,
    # verify that the original press also landed on the visible send button.
    # The native text field can consume Tab's press to leave edit mode; the
    # release can then accept an empty field's suggestion.
    if (event.type == 'TAB' and event.value in {'PRESS', 'RELEASE'}
            and not (event.shift or event.ctrl or event.alt or event.oskey)):
        for area in ai_areas(context.screen):
            if (area.x <= event.mouse_x < area.x + area.width and area.y <= event.mouse_y < area.y + area.height
                    and _use_followup(context.scene, 0)):
                return True
    if event.type != 'LEFTMOUSE' or event.value != 'RELEASE':
        return False
    for area in context.screen.areas:
        if is_ai_area(area):
            if _composer_fits(area.width, area.height, _ui_scale()):
                continue  # A hidden header's old rectangle can survive the layout transition.
            region_type = 'HEADER'
        elif area.type == 'VIEW_3D' and hud.viewport_input_enabled(context, area):
            region_type = 'TOOL_HEADER'
        else:
            continue
        header = next((r for r in area.regions if r.type == region_type), None)
        if not header or header.height < 2:
            continue
        for action, (x, y, width, height), _label in _header_actions(header):
            left, bottom = header.x + x, header.y + y
            if all(left <= px <= left + width and bottom <= py <= bottom + height for px, py in (
                (event.mouse_x, event.mouse_y), (event.mouse_prev_press_x, event.mouse_prev_press_y),
            )):
                _send_after_native_edit(context.window, context.scene, action)
                return True
    return False


def _register_chat_header():
    global _original_node_header
    header = bpy.types.NODE_HT_header
    callbacks = header._dyn_ui_initialize()
    _original_node_header = callbacks[0]
    callbacks[0] = _draw_chat_header
    STATE['header_handler'] = bpy.types.SpaceNodeEditor.draw_handler_add(
        _draw_header_send, (), 'HEADER', 'POST_PIXEL')


def _unregister_chat_header():
    global _original_node_header
    handler = STATE.pop('header_handler', None)
    if handler is not None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(handler, 'HEADER')
    if _original_node_header:
        callbacks = bpy.types.NODE_HT_header._dyn_ui_initialize()
        if _draw_chat_header in callbacks:
            callbacks[callbacks.index(_draw_chat_header)] = _original_node_header
        _original_node_header = None


def _send_after_native_edit(window, scene, action):
    """Run after Blender has committed the native field's active text edit."""
    def finish():
        try:
            if window.scene != scene:
                return None
            with bpy.context.temp_override(window=window):
                if action == 'stop':
                    if _running():
                        bpy.ops.blendrelay.cancel_agent()
                elif scene.blendrelay_codex_prompt.strip():
                    if action == 'queue' and _running():
                        _queue_followup(bpy.context)
                    elif _running():
                        from . import bridge_ui
                        try:
                            bridge_ui.send_supplement(bpy.context, draft_submission(scene))
                        except RuntimeError as error:
                            _flash(str(error))
                        else:
                            clear_submitted_draft(scene)
                        tag_redraw()
                    else:
                        _send(bpy.context)
        except ReferenceError:
            pass  # The window or scene closed between the click and dispatch.
        return None

    bpy.app.timers.register(finish, first_interval=0)


def _activate(context, area, region, key):
    name, _, argument = key.partition(':')
    editor = STATE['native'] if STATE['native_owner'] == _composer_owner(context.window, area) else None
    if editor and name in {'agent', 'model', 'workflow', 'composer_options', 'followup_menu', 'manage_followups',
                           'capture_viewport', 'attach', 'scene_refs', 'dock_grip', 'more', 'history'}:
        editor.sync(context.scene)
        STATE['native_menu'] = True
        _set_native_visible(False)
    payload = STATE['payload'].get(key)
    if name in {'followup', 'followup_menu'}:
        choices = _chat_bounds(context, area, region).get('followup_choices', ())
        if name == 'followup':
            index = int(argument)
            if 0 <= index < len(choices):
                _send_followup(context, choices[index])
        else:
            def draw(menu, _context):
                scale = _ui_scale()
                menu.layout.ui_units_x = 24
                for index, suggestion in enumerate(choices):
                    if index:
                        menu.layout.separator()
                    else:
                        menu.layout.label(text=tr('Recommended · Tab to draft'))
                    for line in _wrap(suggestion, 360 * scale, 13 * scale):
                        menu.layout.label(text=line)
                    menu.layout.operator(BR_OT_UseFollowup.bl_idname, text=tr('Run this suggestion'),
                                         icon='PLAY').suggestion = suggestion
            with context.temp_override(area=area, region=region):
                context.window_manager.popup_menu(draw)
    elif name == 'composer_stop':
        _send_after_native_edit(context.window, context.scene, 'stop')
    elif name == 'manage_followups':
        _open_queue_menu(context, area, region)
    elif name in {'composer_send', 'composer_queue'}:
        if editor and STATE['native_scene'] == context.scene:
            if editor.marked():
                return
            editor.sync(context.scene)
        _send_after_native_edit(context.window, context.scene, 'queue' if name == 'composer_queue' else 'send')
    elif name == 'rewrite':
        if editor and STATE['native_scene'] == context.scene:
            if editor.marked():
                return
            editor.sync(context.scene)
        window, scene = context.window, context.scene
        def request():
            if window.scene == scene:
                with bpy.context.temp_override(window=window):
                    _request_rewrite(bpy.context)
        bpy.app.timers.register(request, first_interval=0)
    elif name == 'capture_viewport':
        with context.temp_override(area=area, region=region):
            bpy.ops.wm.call_menu('INVOKE_DEFAULT', name='BLENDRELAY_MT_capture')
    elif name in ('attach', 'scene_refs'):
        menu = 'BLENDRELAY_MT_chat_attachments' if name == 'attach' else 'BLENDRELAY_MT_scene_references'
        with context.temp_override(area=area, region=region):
            bpy.ops.wm.call_menu('INVOKE_DEFAULT', name=menu)
    elif name == 'composer_options':
        def draw(menu, _context):
            scene = context.scene
            layout = menu.layout
            layout.prop(scene, 'blendrelay_agent_backend', text=tr('AI agent'))
            model_path, _ = _model_chip(scene, scene.blendrelay_agent_backend)
            if model_path:
                layout.prop(scene, model_path.removeprefix('scene.'), text=tr('Model'))
            layout.prop(scene, 'blendrelay_task_mode', text=tr('Workflow'))
        with context.temp_override(area=area, region=region):
            context.window_manager.popup_menu(draw)
    elif name in ('agent', 'model', 'workflow'):
        if payload:
            with context.temp_override(area=area, region=region):
                bpy.ops.wm.context_menu_enum('INVOKE_DEFAULT', data_path=payload)
    elif name == 'new':
        if _running():
            _flash(tr('Stop the current task before starting a new chat.'))
        else:
            bpy.ops.blendrelay.new_conversation()
            new_chat()
    elif name in ('history', 'more'):
        # Sizes are read from disk here, once, not every time the open menu redraws.
        STATE['history'] = history_with_sizes()
        menu = BLENDRELAY_MT_chat_history if name == 'history' else BLENDRELAY_MT_header_more
        STATE['header_hidden'] = STATE['bounds'].get(region.as_pointer(), {}).get('header_hidden',
                                                                                  STATE.get('header_hidden'))
        with context.temp_override(area=area, region=region):
            bpy.ops.wm.call_menu(name=menu.bl_idname)
    elif name == 'setup':
        _setup_action(context, area, region, argument.partition(':')[0])
    elif name in ('settings', 'hide_sidebar'):
        space = area.spaces.active
        with context.temp_override(area=area, region=region):
            space.show_region_ui = name == 'settings' and not space.show_region_ui
    elif name == 'console':
        hud._toggle_system_console()
    elif name == 'jump':
        STATE['scroll'] = 0.0
    elif name == 'sugg':
        context.scene.blendrelay_codex_prompt = payload or ''
    elif name == 'tools':
        STATE['expanded'] ^= {key}
    elif name == 'copy':
        context.window_manager.clipboard = payload or ''
        _flash(tr('Copied'))
    elif name == 'undo':
        if _running():
            _flash(tr('Stop the task before undoing.'))
        elif payload:
            with context.temp_override(area=area, region=region):
                bpy.ops.blendrelay.undo_turn('INVOKE_DEFAULT', version_id=payload)
    elif name == 'ref':
        bpy.ops.blendrelay.remove_reference_image(index=int(argument))
    elif name in ('img', 'refview'):
        if payload:
            STATE['lightbox'] = dict(paths=list(payload[0]), index=payload[1], region=region.as_pointer())
    elif name == 'lb':
        box = STATE['lightbox']
        if argument == 'close' or not box:
            STATE['lightbox'] = None
        else:
            box['index'] = (box['index'] + (1 if argument == 'next' else -1)) % len(box['paths'])


def _setup_action(context, area, region, action):
    from . import bridge_ui
    agent = getattr(context.scene, 'blendrelay_agent_backend', '')
    program = setup_check.executable()
    if action == 'locate':
        with context.temp_override(area=area, region=region):
            bpy.ops.blendrelay.locate_agent('INVOKE_DEFAULT')
    elif action == 'guide':
        bpy.ops.wm.url_open(url=setup_check.INSTALL_GUIDES.get(agent, setup_check.INSTALL_GUIDES['CLAUDE']))
    elif action == 'uv_guide':
        bpy.ops.wm.url_open(url=setup_check.UV_GUIDE)
    elif action == 'register':
        if program and setup_check.register(agent, program):
            _flash(tr('Registering BlendRelay with {name}…', name=bridge_ui.agent_display_name(agent)))
    elif action == 'copy':
        context.window_manager.clipboard = setup_check.command_text(agent, program)
        _flash(tr('Copied. Paste it in a terminal.'))
    elif action == 'recheck':
        setup_check.invalidate()
        _flash(tr('Checking…'))


class BR_OT_CopyFeedback(bpy.types.Operator):
    bl_idname = 'blendrelay.copy_feedback'
    bl_label = 'Copy feedback'
    bl_options = {'INTERNAL'}

    text: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        context.window_manager.clipboard = self.text
        _flash(tr('Copied'))
        return {'FINISHED'}


def _draft_selection_target(window, region):
    return f'{window.as_pointer()}:{window.scene.as_pointer()}:{region.as_pointer()}'


class BR_OT_SelectDraftText(bpy.types.Operator):
    bl_idname = 'blendrelay.select_draft_text'
    bl_label = 'Select all draft text'
    bl_options = {'INTERNAL'}

    target: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        window = context.window
        if not window:
            return {'CANCELLED'}
        for area in ai_areas(window.screen):
            for region in area.regions:
                if (region.type == 'WINDOW' and _draft_selection_target(window, region) == self.target
                        and _chat_bounds(context, area, region).get('prompt')):
                    hud.select_draft_text(context, region.as_pointer())
                    STATE['text_selection'] = None
                    area.tag_redraw()
                    return {'FINISHED'}
        return {'CANCELLED'}


def _message_copy_menu(context, area, region, message):
    selection = STATE['text_selection']
    selected = _selected_message_text() if selection and selection['key'] == message['key'] else ''

    def draw(menu, _context):
        if selected:
            menu.layout.operator(BR_OT_CopyFeedback.bl_idname, text=tr('Copy selection')).text = selected
        label = tr('Copy message') if message.get('user') else tr('Copy feedback')
        menu.layout.operator(BR_OT_CopyFeedback.bl_idname, text=label).text = message['original']

    with context.temp_override(area=area, region=region):
        context.window_manager.popup_menu(draw)


def _draft_copy_menu(context, area, region):
    editor = hud._prompt_editor(context.scene, region.as_pointer())
    selected = editor.selected_text
    draft = editor.text
    if not draft:
        return
    target = _draft_selection_target(context.window, region)

    def draw(menu, _context):
        menu.layout.operator(BR_OT_SelectDraftText.bl_idname, text=tr('Select all draft text')).target = target
        if selected:
            menu.layout.operator(BR_OT_CopyFeedback.bl_idname, text=tr('Copy selection')).text = selected
        menu.layout.operator(BR_OT_CopyFeedback.bl_idname, text=tr('Copy draft')).text = draft

    with context.temp_override(area=area, region=region):
        context.window_manager.popup_menu(draw)


class BR_OT_UseFollowup(bpy.types.Operator):
    bl_idname = 'blendrelay.use_followup'
    bl_label = 'Run this suggestion'
    bl_options = {'INTERNAL'}

    suggestion: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        return _send_followup(context, self.suggestion)


class BR_OT_ReturnFollowup(bpy.types.Operator):
    bl_idname = 'blendrelay.return_followup'
    bl_label = 'Return to draft'
    bl_options = {'INTERNAL'}

    entry_id: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        return {'FINISHED'} if _return_queued_followup(context, self.entry_id) else {'CANCELLED'}


class BR_OT_UseChatImage(bpy.types.Operator):
    bl_idname = 'blendrelay.use_chat_image'
    bl_label = 'Add image to draft'
    bl_options = {'INTERNAL'}

    filepath: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        from . import bridge_ui
        _, attachments = bridge_ui.add_reference_images(context, [self.filepath])
        return {'FINISHED'} if self.filepath in attachments else {'CANCELLED'}


def _image_menu(context, area, region, path):
    if not Path(path).is_file():
        return

    def draw(menu, _context):
        menu.layout.operator(BR_OT_UseChatImage.bl_idname, text=tr('Add image to draft'),
                             icon='IMAGE_DATA').filepath = path

    with context.temp_override(area=area, region=region):
        context.window_manager.popup_menu(draw)


def _lightbox_event(context, event, area, region, bounds, inside):
    """Input while a picture is shown large: Esc or a click beside it closes, arrows browse."""
    box = STATE['lightbox']
    hit = next((key for key, rect in bounds.get('click', {}).items() if inside(rect)), None)
    if hit != STATE['hover']:
        STATE['hover'] = hit
        area.tag_redraw()
    if event.type == 'MOUSEMOVE':
        return {'PASS_THROUGH'}
    if event.type == 'RIGHTMOUSE' and event.value == 'RELEASE' and inside(bounds.get('lightbox_image')):
        _image_menu(context, area, region, box['paths'][box['index']])
        return {'RUNNING_MODAL'}
    if event.value == 'PRESS' and event.type in ('ESC', 'RET', 'NUMPAD_ENTER', 'SPACE'):
        STATE['lightbox'] = None
    elif event.value == 'PRESS' and event.type in ('LEFT_ARROW', 'UP_ARROW', 'WHEELUPMOUSE', 'PAGE_UP',
                                                   'RIGHT_ARROW', 'DOWN_ARROW', 'WHEELDOWNMOUSE', 'PAGE_DOWN'):
        forward = event.type in ('RIGHT_ARROW', 'DOWN_ARROW', 'WHEELDOWNMOUSE', 'PAGE_DOWN')
        box['index'] = (box['index'] + (1 if forward else -1)) % len(box['paths'])
    elif event.type == 'LEFTMOUSE' and event.value in ('PRESS', 'DOUBLE_CLICK'):
        STATE['pressed'] = hit or ('' if inside(bounds.get('lightbox_image')) else 'lb:backdrop')
    elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
        pressed, STATE['pressed'] = STATE.get('pressed'), None
        if hit and hit == pressed:
            _activate(context, area, None, hit)
        elif pressed == 'lb:backdrop' and not hit and not inside(bounds.get('lightbox_image')):
            STATE['lightbox'] = None
    elif not (event.type in ('RIGHTMOUSE', 'MIDDLEMOUSE', 'TRACKPADPAN')
              or (event.value == 'PRESS' and len(getattr(event, 'unicode', '') or '') == 1
                  and not (event.ctrl or event.alt or getattr(event, 'oskey', False)))):
        return {'PASS_THROUGH'}
    area.tag_redraw()
    return {'RUNNING_MODAL'}


def handle_event(context, event, area, region, rx, ry):
    bounds = _chat_bounds(context, area, region)
    s = _ui_scale()
    if STATE['native_menu']:
        STATE['native_menu'] = False

    def inside(rect):
        return bool(rect) and rect[0] <= rx <= rect[0] + rect[2] and rect[1] <= ry <= rect[1] + rect[3]

    box = STATE['lightbox']
    if box and box.get('region') == region.as_pointer():
        hud._prompt_pointer(context, False)
        return _lightbox_event(context, event, area, region, bounds, inside)

    # The conversation's scrollbar, while it is held.
    bar = bounds.get('scrollbar')
    drag = STATE['scroll_drag']
    if drag:
        if not bar or drag['region'] != region.as_pointer() or (event.type == 'LEFTMOUSE' and event.value == 'RELEASE'):
            STATE['scroll_drag'] = None
        elif event.type in ('MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'):
            _scroll_thumb_to(bar, ry - drag['grab'])
        area.tag_redraw()
        return {'RUNNING_MODAL'}

    over_draft = inside(bounds.get('prompt'))
    if event.type in ('MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'):
        hud._prompt_pointer(context, over_draft)
    if over_draft and event.type == 'RIGHTMOUSE' and event.value == 'RELEASE':
        _draft_copy_menu(context, area, region)
        return {'RUNNING_MODAL'}
    if bounds.get('prompt'):
        consumed = hud._handle_prompt_event(
            context, event, bounds, rx, ry, region.as_pointer(),
            on_submit=lambda ctx: _send_after_native_edit(ctx.window, ctx.scene, 'send'),
            on_tab=lambda: _use_followup(context.scene, 0),
        )
        if consumed is not None:
            STATE['text_selection'] = None
            area.tag_redraw()
            return consumed

    # A paste outside the draft can still attach a clipboard image.
    if (event.value == 'PRESS' and event.type == 'V' and not event.alt
            and (event.ctrl or getattr(event, 'oskey', False))
            and not context.window_manager.clipboard):
        from . import bridge_ui
        bridge_ui.request_clipboard_image(context)
        return {'RUNNING_MODAL'}

    covered = inside(bounds.get('composer_card')) or inside(bounds.get('composer_supplement'))
    over_conversation = inside(bounds.get('conv')) and not covered
    hit = next((key for key, rect in bounds.get('click', {}).items()
                if inside(rect) and (key not in bounds.get('clip', ()) or over_conversation)), None)
    message = _message_under_pointer(bounds, rx, ry) if over_conversation else None
    selection = STATE['text_selection']
    if selection and selection['region'] == region.as_pointer() and selection['dragging']:
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'LEFTMOUSE'}:
            selected_message = next((r for r in bounds.get('selectable_messages', ()) if r['key'] == selection['key']), None)
            if selected_message:
                selection['end'] = _message_offset(selected_message, rx, ry)
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                selection['dragging'] = False
            area.tag_redraw()
            return {'RUNNING_MODAL'}

    if (event.type == 'C' and event.value == 'PRESS' and not event.alt and (event.ctrl or event.oskey)):
        text = _selected_message_text() or (message['original'] if message else '')
        if text:
            context.window_manager.clipboard = text
            _flash(tr('Copied'))
            return {'RUNNING_MODAL'}

    if event.type == 'RIGHTMOUSE' and event.value == 'RELEASE':
        if hit and hit.startswith('img:'):
            paths, index = STATE['payload'][hit]
            _image_menu(context, area, region, paths[index])
            return {'RUNNING_MODAL'}
        if message and not hit:
            _message_copy_menu(context, area, region, message)
            return {'RUNNING_MODAL'}
    over_bar = bool(bar) and not hit and over_conversation and inside(bar['rect'])
    if (hit or ('scrollbar' if over_bar else None)) != STATE['hover']:
        STATE['hover'] = hit or ('scrollbar' if over_bar else None)
        area.tag_redraw()

    if over_bar and event.type == 'LEFTMOUSE' and event.value in ('PRESS', 'DOUBLE_CLICK'):
        # Grab the thumb where it was pressed; a press on the track brings the thumb there first.
        on_thumb = bar['thumb_y'] <= ry <= bar['thumb_y'] + bar['thumb']
        grab = ry - bar['thumb_y'] if on_thumb else bar['thumb'] / 2
        if not on_thumb:
            _scroll_thumb_to(bar, ry - grab)
        STATE['scroll_drag'] = dict(region=region.as_pointer(), grab=grab)
        STATE['pressed'] = None
        area.tag_redraw()
        return {'RUNNING_MODAL'}

    if event.type in ('WHEELUPMOUSE', 'WHEELDOWNMOUSE'):
        STATE['scroll'] += (60 if event.type == 'WHEELUPMOUSE' else -60) * s
        area.tag_redraw()
        return {'RUNNING_MODAL'}  # Never zoom the node canvas underneath.
    if event.type == 'TRACKPADPAN':
        STATE['scroll'] -= event.mouse_y - event.mouse_prev_y
        area.tag_redraw()
        return {'RUNNING_MODAL'}
    if event.type in ('PAGE_UP', 'PAGE_DOWN') and event.value == 'PRESS':
        STATE['scroll'] += (1 if event.type == 'PAGE_UP' else -1) * max(100 * s, region.height * .6)
        area.tag_redraw()
        return {'RUNNING_MODAL'}

    if event.type == 'LEFTMOUSE' and event.value in ('PRESS', 'DOUBLE_CLICK'):
        if message and not hit:
            position = _message_offset(message, rx, ry)
            STATE['text_selection'] = dict(key=message['key'], region=region.as_pointer(),
                                           start=position, end=position, text=message['text'], dragging=True)
            STATE['pressed'] = None
            area.tag_redraw()
            return {'RUNNING_MODAL'}
        STATE['text_selection'] = None
        if hit == 'dock_grip':
            if _running():
                _flash(tr('Stop the task before moving the chat.'))
            else:
                STATE['dock_drag'] = dict(window=context.window, start=(event.mouse_x, event.mouse_y),
                                          moved=False, side=None)
            area.tag_redraw()
            return {'RUNNING_MODAL'}
        STATE['pressed'] = hit
        area.tag_redraw()
        return {'RUNNING_MODAL'}
    if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
        # Controls act on release, like Blender's own buttons. A menu opened on press
        # would take the release as a choice and change the setting by accident.
        pressed, STATE['pressed'] = STATE.get('pressed'), None
        began_on_button = False
        if hit in {'rewrite', 'capture_viewport', 'composer_send', 'composer_queue', 'composer_stop', 'manage_followups'}:
            left, bottom, width, height = bounds['click'][hit]
            px, py = event.mouse_prev_press_x - region.x, event.mouse_prev_press_y - region.y
            began_on_button = left <= px <= left + width and bottom <= py <= bottom + height
        if hit and (hit == pressed or began_on_button):
            _activate(context, area, region, hit)
        area.tag_redraw()
        return {'RUNNING_MODAL'}
    if event.type in ('LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE'):
        return {'RUNNING_MODAL'}  # The canvas is ours: no box select, pan or node menus.
    return {'PASS_THROUGH'}


# ── Registration ─────────────────────────────────────────────────────────────

def _panel_classes():
    """The 3D Viewport's BlendRelay sidebar panels, also shown in the AI editor's sidebar."""
    from . import bridge_ui, asset_ui, game_assets
    panels = []
    # Separate Panel classes that reuse the draw functions: subclassing a registered
    # panel breaks Blender's link to the original, and the viewport panel stops drawing.
    for base in (bridge_ui.BR_PT_Main, asset_ui.BR_PT_AssetLibrary, game_assets.BR_PT_GameAsset):
        attributes = {
            'bl_idname': base.bl_idname + '_AIEditor',
            'bl_label': base.bl_label,
            'bl_space_type': 'NODE_EDITOR',
            'bl_region_type': 'UI',
            'bl_category': 'BlendRelay',
            'bl_options': set(getattr(base, 'bl_options', set())),
            'draw': base.draw,
            'poll': classmethod(lambda cls, context: is_ai_space(context.space_data)),
        }
        if 'draw_header' in base.__dict__:
            attributes['draw_header'] = base.draw_header
        panels.append(type(base.__name__ + '_AIEditor', (bpy.types.Panel,), attributes))
    return panels


class BLENDRELAY_OT_open_chat(bpy.types.Operator):
    bl_idname = 'blendrelay.open_chat'
    bl_label = 'Open Chat'
    bl_description = 'Bring this chat back, to read it or to carry on where it stopped'

    chat_id: bpy.props.StringProperty(options={'SKIP_SAVE', 'HIDDEN'})

    def execute(self, context):
        return {'FINISHED'} if open_chat(self.chat_id) else {'CANCELLED'}


def _history_date(timestamp):
    value = chat_store.when(timestamp)
    if not simplified_chinese() or ':' in value:
        return value
    if value == 'Yesterday':
        return tr(value)
    date = time.localtime(timestamp)
    if date.tm_year == time.localtime().tm_year:
        return tr('{month}/{day}', month=date.tm_mon, day=date.tm_mday)
    return tr('{year}/{month}/{day}', year=date.tm_year, month=date.tm_mon, day=date.tm_mday)


class BLENDRELAY_MT_chat_history(bpy.types.Menu):
    bl_idname = 'BLENDRELAY_MT_chat_history'
    bl_label = 'Chats in This Scene'
    SHOWN = 20

    def draw(self, context):
        layout = self.layout
        listed = STATE.get('history') or history_with_sizes()
        chats = listed['chats']
        if not chats:
            layout.label(text=tr('No saved chats yet. They appear here after your first message.'))
            return
        for entry in chats[:self.SHOWN]:
            turns = entry['turns']
            text = (f"{entry['title']}    ·    {_history_date(entry['updated'])}, "
                    + tr('{count} message{plural}, {size}', count=turns, plural='s' if turns != 1 else '',
                         size=chat_store.size_text(entry['bytes'])))
            layout.operator(BLENDRELAY_OT_open_chat.bl_idname, text=text,
                            icon='RADIOBUT_ON' if entry['current'] else 'RADIOBUT_OFF').chat_id = entry['id']
        layout.separator()
        if len(chats) > self.SHOWN:
            layout.label(text=tr('{count} older chats are not listed', count=len(chats) - self.SHOWN))
        layout.label(text=tr('{count} chat{plural} with their checkpoints and images: {size} on disk',
                             count=len(chats), plural='s' if len(chats) != 1 else '',
                             size=chat_store.size_text(listed['total'])), icon='DISK_DRIVE')


_classes = []
_builtin_drop = {}


def _claim_image_drops():
    """Let an image dropped on the chat go straight to BlendRelay.

    Blender's own handler offers "Add Image as Node" in every node editor, and with two
    handlers it asks which one to use. The chat has no nodes, so there the built-in one
    steps aside; every other node editor keeps it.
    """
    handler = getattr(bpy.types, 'NODE_FH_image_node', None)
    if handler is None or 'poll_drop' in _builtin_drop:
        return
    original = handler.poll_drop
    _builtin_drop['poll_drop'] = handler.__dict__.get('poll_drop')

    def poll_drop(cls, context):
        area = getattr(context, 'area', None)
        if area is not None and is_ai_area(area):
            return False
        return original(context)
    handler.poll_drop = classmethod(poll_drop)


def _release_image_drops():
    handler = getattr(bpy.types, 'NODE_FH_image_node', None)
    saved = _builtin_drop.pop('poll_drop', None)
    if handler is not None and saved is not None:
        handler.poll_drop = saved


class BLENDRELAY_MT_header_more(bpy.types.Menu):
    """The header buttons a narrow editor has no room for."""
    bl_idname = 'BLENDRELAY_MT_header_more'
    bl_label = 'More'

    def draw(self, context):
        layout = self.layout
        for key in STATE.get('header_hidden') or ():
            if key == 'history':
                layout.menu(BLENDRELAY_MT_chat_history.bl_idname, text=tr('History'), icon='TIME')
            elif key == 'settings':
                space = context.space_data
                if space is not None and hasattr(space, 'show_region_ui'):
                    layout.prop(space, 'show_region_ui', text=tr('Settings'), icon='PREFERENCES')
            elif key == 'console':
                layout.operator('wm.console_toggle', text=tr('Console'), icon='CONSOLE')


def register():
    bpy.utils.register_class(BlendRelayAITree)
    panels = _panel_classes()
    for cls in (*panels, BR_OT_CopyFeedback, BR_OT_SelectDraftText, BR_OT_UseFollowup, BR_OT_ReturnFollowup, BR_OT_UseChatImage, BLENDRELAY_OT_open_chat, BLENDRELAY_MT_chat_history, BLENDRELAY_MT_header_more):
        bpy.utils.register_class(cls)
    _classes[:] = [BR_OT_CopyFeedback, BR_OT_SelectDraftText, BR_OT_UseFollowup, BR_OT_ReturnFollowup, BR_OT_UseChatImage, BLENDRELAY_MT_header_more, BLENDRELAY_MT_chat_history, BLENDRELAY_OT_open_chat,
                   *reversed(panels), BlendRelayAITree]
    if STATE['handler'] is None:
        STATE['handler'] = bpy.types.SpaceNodeEditor.draw_handler_add(draw_editor, (), 'WINDOW', 'POST_PIXEL')
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.25, persistent=True)
    _claim_image_drops()
    _register_chat_header()


def unregister():
    _close_native_composer()
    _unregister_chat_header()
    _save_chat()
    _chat.update(key=None)  # Read the scene's chat again when the add-on comes back.
    _release_image_drops()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if STATE['handler'] is not None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(STATE['handler'], 'WINDOW')
        STATE['handler'] = None
    STATE['bounds'].clear()
    STATE['payload'].clear()
    STATE['areas'].clear()
    STATE['sidebars'].clear()
    STATE['lightbox'] = None
    STATE['text_selection'] = None
    STATE['dock_drag'] = None
    STATE['rewrite_job'] = None
    STATE['rewrite_originals'].clear()
    STATE['queued_followups'].clear()
    STATE['followup_job'] = None
    STATE['followups'] = None
    chat_images.clear()
    for cls in _classes:
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    _classes.clear()
