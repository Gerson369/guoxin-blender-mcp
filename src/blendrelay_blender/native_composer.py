# SPDX-License-Identifier: GPL-3.0-or-later
"""Embed the system's multiline text editor in Blender's macOS content view.

The Blender drawing and event handlers own the surrounding card and its controls.
AppKit owns text input, marked text, undo, scrolling within the draft, and the
candidate window. On other platforms the Blender header remains available.
"""

import ctypes as ct
from functools import lru_cache
import platform
import sys
import uuid


class Rect(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ('x', 'y', 'width', 'height')]


class Point(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ('x', 'y')]


class Size(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ('width', 'height')]


class Range(ct.Structure):
    _fields_ = [(name, ct.c_ulong) for name in ('location', 'length')]


Pointer = ct.c_void_p
SUPPORTED = sys.platform == 'darwin'
if SUPPORTED:
    try:
        _appkit = ct.CDLL('/System/Library/Frameworks/AppKit.framework/AppKit')
        _objc = ct.CDLL('/usr/lib/libobjc.A.dylib')
        _objc.objc_getClass.argtypes = [ct.c_char_p]
        _objc.objc_getClass.restype = Pointer
        _objc.sel_registerName.argtypes = [ct.c_char_p]
        _objc.sel_registerName.restype = Pointer
    except OSError:
        SUPPORTED = False


@lru_cache(maxsize=None)
def selector(name):
    return _objc.sel_registerName(name.encode('ascii'))


@lru_cache(maxsize=None)
def method(result, types):
    return ct.CFUNCTYPE(result, Pointer, Pointer, *types)(('objc_msgSend', _objc))


def call(receiver, name, result=Pointer, types=(), *args):
    return method(result, types)(receiver, selector(name), *args)


def send(receiver, name, type_, value):
    call(receiver, name, None, (type_,), value)


def cls(name):
    return _objc.objc_getClass(name.encode('ascii'))


def rectangle(view, name, types=(), *args):
    if platform.machine() != 'x86_64':
        return call(view, name, Rect, types, *args)
    frame = Rect()
    signature = ct.CFUNCTYPE(None, ct.POINTER(Rect), Pointer, Pointer, *types)
    signature(('objc_msgSend_stret', _objc))(ct.byref(frame), view, selector(name), *args)
    return frame


def string(value):
    return call(cls('NSString'), 'stringWithUTF8String:', Pointer,
                (ct.c_char_p,), value.encode('utf-8'))


def color(r, g, b):
    return call(cls('NSColor'), 'colorWithSRGBRed:green:blue:alpha:', Pointer,
                (ct.c_double,) * 4, r, g, b, 1.0)


def _matches_window(native, window, other_windows):
    if len(other_windows) == 0:
        return True
    expected = (window.x, window.y, window.width, window.height)
    for other in other_windows:
        other_geometry = (other.x, other.y, other.width, other.height)
        if all(abs(left - right) <= 2 for left, right in zip(expected, other_geometry)):
            return False
    screens = call(cls('NSScreen'), 'screens')
    primary = call(screens, 'firstObject')
    if not primary:
        return False
    screen = rectangle(primary, 'visibleFrame')
    content = rectangle(native, 'contentRectForFrameRect:', (Rect,), rectangle(native, 'frame'))
    # GHOST measures client bounds relative to the visible primary screen,
    # whose content height Blender uses to convert the origin back to bottom-left.
    style = call(native, 'styleMask', ct.c_ulong)
    content_screen = rectangle(cls('NSWindow'), 'contentRectForFrameRect:styleMask:',
                               (Rect, ct.c_ulong), screen, style)
    desktop = rectangle(cls('NSWindow'), 'contentRectForFrameRect:styleMask:',
                         (Rect, ct.c_ulong), screen, 7)  # Titled, closable, miniaturizable.
    top = content_screen.y + content_screen.height - content.y - content.height
    actual = (content.x, desktop.height - top - content.height, content.width, content.height)
    return all(abs(left - right) <= 2 for left, right in zip(expected, actual))


def window_content(window, *, other_windows=()):
    if not SUPPORTED or not call(cls('NSThread'), 'isMainThread', ct.c_bool):
        return None
    app = call(cls('NSApplication'), 'sharedApplication')
    native = call(app, 'keyWindow')
    if not native and not other_windows:
        native = call(app, 'mainWindow')
    blender_window = cls('BlenderWindow')
    if not native or (blender_window and not call(native, 'isKindOfClass:', ct.c_bool, (Pointer,), blender_window)):
        return None
    view = call(native, 'contentView')
    if not view or not _matches_window(native, window, other_windows):
        return None
    frame = rectangle(view, 'bounds')
    if not window.width or not window.height or frame.width <= 0 or frame.height <= 0:
        return None
    sx, sy = frame.width / window.width, frame.height / window.height
    if abs(sx - sy) > .035 or not .45 < sx < 2.1:
        return None
    return native, view, frame, sx, sy


_editors = {}
_key_monitor = None
_KEY_DOWN_MASK = 1 << 10
_SHIFT = 1 << 17
_CONTROL = 1 << 18
_OPTION = 1 << 19
_COMMAND = 1 << 20


class _BlockDescriptor(ct.Structure):
    _fields_ = [('reserved', ct.c_ulong), ('size', ct.c_ulong), ('signature', ct.c_char_p)]


class _Block(ct.Structure):
    _fields_ = [('isa', Pointer), ('flags', ct.c_int), ('reserved', ct.c_int),
                ('invoke', Pointer), ('descriptor', ct.POINTER(_BlockDescriptor))]


@lru_cache(maxsize=1)
def _key_monitor_block():
    # AppKit requires a global Objective-C block. Keep its Python callback and
    # descriptor alive alongside the block for as long as the module lives.
    @ct.CFUNCTYPE(Pointer, Pointer, Pointer)
    def handle(_block, event):
        try:
            modifiers = call(event, 'modifierFlags', ct.c_ulong)
            shortcut = modifiers & (_COMMAND | _CONTROL | _OPTION)
            if shortcut in (_COMMAND, _CONTROL):
                window = call(event, 'window')
                if not window:
                    window = call(call(cls('NSApplication'), 'sharedApplication'), 'keyWindow')
                owner = _editors.get(call(window, 'firstResponder')) if window else None
                if owner:
                    characters = call(event, 'charactersIgnoringModifiers')
                    key = call(characters, 'UTF8String', ct.c_char_p) if characters else None
                    if key:
                        key = key.decode('utf-8').upper()
                        if (shortcut == _COMMAND or key == 'A') and owner.edit_shortcut(
                            key, shift=bool(modifiers & _SHIFT)
                        ):
                            return None
        except (AttributeError, OSError, RuntimeError, ValueError):
            pass  # Leave AppKit and Blender to dispatch any event we cannot handle.
        return event

    system = ct.CDLL('/usr/lib/libSystem.B.dylib')
    isa = ct.addressof(Pointer.in_dll(system, '_NSConcreteGlobalBlock'))
    descriptor = _BlockDescriptor(0, ct.sizeof(_Block), b'@@?@')
    block = _Block(isa, (1 << 28) | (1 << 30), 0, ct.cast(handle, Pointer), ct.pointer(descriptor))
    return block, handle


def _register_shortcuts(composer):
    global _key_monitor
    _editors[composer.editor] = composer
    if _key_monitor is None:
        try:
            block, _handler = _key_monitor_block()
            _key_monitor = call(cls('NSEvent'), 'addLocalMonitorForEventsMatchingMask:handler:', Pointer,
                                (ct.c_ulong, Pointer), _KEY_DOWN_MASK, ct.addressof(block))
        except (AttributeError, OSError, ValueError):
            # Standard NSTextView actions still work, and Blender can forward
            # shortcuts when an AppKit monitor is unavailable.
            pass


def _unregister_shortcuts(composer):
    global _key_monitor
    _editors.pop(composer.editor, None)
    if not _editors and _key_monitor:
        send(cls('NSEvent'), 'removeMonitor:', Pointer, _key_monitor)
        _key_monitor = None


_tab_handlers = {}
_delegate_callbacks = ()


@lru_cache(maxsize=1)
def delegate_class():
    # A fresh class name also lets Blender reload the extension in development.
    global _delegate_callbacks
    command_signature = ct.CFUNCTYPE(ct.c_bool, Pointer, Pointer, Pointer, Pointer)
    menu_signature = ct.CFUNCTYPE(Pointer, Pointer, Pointer, Pointer, Pointer, Pointer, ct.c_ulong)

    @command_signature
    def command(_self, _selector, editor, action):
        if action != selector('insertTab:'):
            return False
        callback = _tab_handlers.get(editor)
        try:
            return bool(callback and callback())
        except (ReferenceError, RuntimeError):
            return False

    @menu_signature
    def context_menu(_self, _selector, editor, menu, _event, _index):
        owner = _editors.get(editor)
        try:
            if not (menu and owner and not owner.marked() and owner.current()):
                return menu
            from .localization import tr
            # Customize a copy so other NSTextViews keep AppKit's default menu.
            custom = call(call(menu, 'copy'), 'autorelease')
            item = call(custom, 'insertItemWithTitle:action:keyEquivalent:atIndex:', Pointer,
                        (Pointer, Pointer, Pointer, ct.c_long), string(tr('Select all draft text')),
                        selector('selectAll:'), string(''), 0)
            send(item, 'setTarget:', Pointer, editor)
            return custom
        except (AttributeError, RuntimeError, ValueError):
            return menu

    _delegate_callbacks = (command, context_menu)
    _objc.objc_allocateClassPair.argtypes = [Pointer, ct.c_char_p, ct.c_size_t]
    _objc.objc_allocateClassPair.restype = Pointer
    _objc.class_addMethod.argtypes = [Pointer, Pointer, Pointer, ct.c_char_p]
    _objc.class_addMethod.restype = ct.c_bool
    _objc.objc_registerClassPair.argtypes = [Pointer]
    _objc.objc_registerClassPair.restype = None
    name = ('BlendRelayDraftDelegate_' + uuid.uuid4().hex).encode('ascii')
    delegate = _objc.objc_allocateClassPair(cls('NSObject'), name, 0)
    _objc.class_addMethod(delegate, selector('textView:doCommandBySelector:'), ct.cast(command, Pointer), b'B@:@@')
    _objc.class_addMethod(delegate, selector('textView:menu:forEvent:atIndex:'),
                          ct.cast(context_menu, Pointer), b'@@:@@@Q')
    _objc.objc_registerClassPair(delegate)
    return delegate


class Composer:
    def __init__(self, host, font_size, draft, on_tab):
        self.host = host
        self.scroll = call(call(cls('NSScrollView'), 'alloc'), 'init')
        self.editor = call(call(cls('NSTextView'), 'alloc'), 'init')
        self.delegate = call(call(delegate_class(), 'alloc'), 'init')
        _tab_handlers[self.editor] = lambda: not self.marked() and not self.current().strip() and on_tab()
        send(self.editor, 'setDelegate:', Pointer, self.delegate)
        text = self.editor
        scroll = self.scroll
        send(scroll, 'setDrawsBackground:', ct.c_bool, False)
        send(scroll, 'setHasVerticalScroller:', ct.c_bool, True)
        send(scroll, 'setAutohidesScrollers:', ct.c_bool, True)
        send(text, 'setDrawsBackground:', ct.c_bool, False)
        send(text, 'setRichText:', ct.c_bool, False)
        send(text, 'setImportsGraphics:', ct.c_bool, False)
        send(text, 'setAutomaticQuoteSubstitutionEnabled:', ct.c_bool, False)
        send(text, 'setAutomaticDashSubstitutionEnabled:', ct.c_bool, False)
        send(text, 'setAutomaticSpellingCorrectionEnabled:', ct.c_bool, False)
        send(text, 'setAllowsUndo:', ct.c_bool, True)
        send(text, 'setVerticallyResizable:', ct.c_bool, True)
        send(text, 'setHorizontallyResizable:', ct.c_bool, False)
        send(text, 'setAutoresizingMask:', ct.c_ulong, 2)
        send(text, 'setMaxSize:', Size, Size(100000, 100000))
        send(text, 'setTextContainerInset:', Size, Size(0, 4))
        container = call(text, 'textContainer')
        send(container, 'setWidthTracksTextView:', ct.c_bool, True)
        send(container, 'setLineFragmentPadding:', ct.c_double, 0)
        send(text, 'setTextColor:', Pointer, color(.9, .92, .96))
        send(text, 'setInsertionPointColor:', Pointer, color(.51, .79, 1.0))
        self.font_size = None
        self.set_font(font_size)
        send(scroll, 'setDocumentView:', Pointer, text)
        send(host, 'addSubview:', Pointer, scroll)
        self.frame = None
        self.last = ''
        self.set_text(draft)
        _register_shortcuts(self)

    def set_font(self, size):
        if size != self.font_size:
            font = call(cls('NSFont'), 'systemFontOfSize:', Pointer, (ct.c_double,), size)
            send(self.editor, 'setFont:', Pointer, font)
            self.font_size = size

    def set_frame(self, frame):
        if frame == self.frame:
            return
        _, _, width, height = frame
        send(self.scroll, 'setFrame:', Rect, Rect(*frame))
        clip = rectangle(call(self.scroll, 'contentView'), 'bounds')
        document = rectangle(self.editor, 'frame')
        send(self.editor, 'setMinSize:', Size, Size(0, clip.height))
        send(self.editor, 'setFrameSize:', Size, Size(clip.width or width, max(height, document.height)))
        self.frame = frame

    def set_text(self, value):
        send(self.editor, 'setString:', Pointer, string(value))
        self.last = value

    def marked(self):
        return call(self.editor, 'hasMarkedText', ct.c_bool)

    def current(self):
        return call(call(self.editor, 'string'), 'UTF8String', ct.c_char_p).decode('utf-8')

    def focused(self):
        window = call(self.scroll, 'window') if self.scroll else None
        return bool(window and call(window, 'isKeyWindow', ct.c_bool)
                    and call(window, 'firstResponder') == self.editor
                    and not call(self.editor, 'isHiddenOrHasHiddenAncestor', ct.c_bool))

    def selected_text(self):
        if not self.editor:
            return ''
        span = call(self.editor, 'selectedRange', Range)
        value = call(self.editor, 'string')
        if not span.length or span.location + span.length > call(value, 'length', ct.c_ulong):
            return ''
        selection = call(value, 'substringWithRange:', Pointer, (Range,), span)
        return (call(selection, 'UTF8String', ct.c_char_p) or b'').decode('utf-8')

    def select_all(self):
        if self.editor and not self.marked():
            send(self.editor, 'selectAll:', Pointer, None)
            return True
        return False

    def copy(self):
        if self.editor and not self.marked() and self.selected_text():
            send(self.editor, 'copy:', Pointer, None)
            return True
        return False

    def edit_shortcut(self, key, *, shift=False):
        """Handle standard clipboard shortcuts only for this focused text view."""
        if shift or key not in ('A', 'C', 'X', 'V') or not self.focused() or self.marked():
            return False
        if key == 'A':
            return self.select_all()
        if key == 'C':
            return self.copy()
        if key == 'X' and self.selected_text():
            send(self.editor, 'cut:', Pointer, None)
            return True
        if key == 'V':
            pasteboard = call(cls('NSPasteboard'), 'generalPasteboard')
            if call(pasteboard, 'stringForType:', Pointer, (Pointer,), string('public.utf8-plain-text')):
                send(self.editor, 'pasteAsPlainText:', Pointer, None)
                return True
        return False

    def sync(self, scene):
        if self.marked():
            return
        current = self.current()
        draft = scene.blendrelay_codex_prompt
        if draft != self.last:
            self.set_text(draft)
        elif current != self.last:
            self.last = current
            scene.blendrelay_codex_prompt = current

    def set_visible(self, visible):
        send(self.scroll, 'setHidden:', ct.c_bool, not visible)

    def under_pointer(self):
        window = call(self.scroll, 'window')
        if not window or not self.frame:
            return False
        pointer = call(window, 'mouseLocationOutsideOfEventStream', Point)
        left, bottom, width, height = self.frame
        return left <= pointer.x <= left + width and bottom <= pointer.y <= bottom + height

    def close(self):
        if not self.editor:
            return
        _unregister_shortcuts(self)
        window = call(self.scroll, 'window')
        if window and call(window, 'firstResponder') == self.editor:
            call(window, 'makeFirstResponder:', ct.c_bool, (Pointer,), None)
        _tab_handlers.pop(self.editor, None)
        send(self.editor, 'setDelegate:', Pointer, None)
        call(self.delegate, 'release', None)
        call(self.scroll, 'removeFromSuperview', None)
        call(self.editor, 'release', None)
        call(self.scroll, 'release', None)
        self.editor = self.scroll = self.delegate = None
