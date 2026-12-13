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


def rectangle(view, name):
    if platform.machine() != 'x86_64':
        return call(view, name, Rect)
    frame = Rect()
    signature = ct.CFUNCTYPE(None, ct.POINTER(Rect), Pointer, Pointer)
    signature(('objc_msgSend_stret', _objc))(ct.byref(frame), view, selector(name))
    return frame


def string(value):
    return call(cls('NSString'), 'stringWithUTF8String:', Pointer,
                (ct.c_char_p,), value.encode('utf-8'))


def color(r, g, b):
    return call(cls('NSColor'), 'colorWithSRGBRed:green:blue:alpha:', Pointer,
                (ct.c_double,) * 4, r, g, b, 1.0)


def window_content(window):
    if not SUPPORTED or not call(cls('NSThread'), 'isMainThread', ct.c_bool):
        return None
    app = call(cls('NSApplication'), 'sharedApplication')
    native = call(app, 'mainWindow') or call(app, 'keyWindow')
    if not native:
        return None
    view = call(native, 'contentView')
    if not view:
        return None
    frame = rectangle(view, 'bounds')
    if not window.width or not window.height or frame.width <= 0 or frame.height <= 0:
        return None
    sx, sy = frame.width / window.width, frame.height / window.height
    if abs(sx - sy) > .035 or not .45 < sx < 2.1:
        return None
    return native, view, frame, sx, sy


_tab_handlers = {}
_delegate_callback = None


@lru_cache(maxsize=1)
def delegate_class():
    # A fresh class name also lets Blender reload the extension in development.
    global _delegate_callback
    signature = ct.CFUNCTYPE(ct.c_bool, Pointer, Pointer, Pointer, Pointer)

    @signature
    def command(_self, _selector, editor, action):
        if action != selector('insertTab:'):
            return False
        callback = _tab_handlers.get(editor)
        try:
            return bool(callback and callback())
        except (ReferenceError, RuntimeError):
            return False

    _delegate_callback = command
    _objc.objc_allocateClassPair.argtypes = [Pointer, ct.c_char_p, ct.c_size_t]
    _objc.objc_allocateClassPair.restype = Pointer
    _objc.class_addMethod.argtypes = [Pointer, Pointer, signature, ct.c_char_p]
    _objc.class_addMethod.restype = ct.c_bool
    _objc.objc_registerClassPair.argtypes = [Pointer]
    _objc.objc_registerClassPair.restype = None
    name = ('BlendRelayDraftDelegate_' + uuid.uuid4().hex).encode('ascii')
    delegate = _objc.objc_allocateClassPair(cls('NSObject'), name, 0)
    _objc.class_addMethod(delegate, selector('textView:doCommandBySelector:'), command, b'B@:@@')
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
        window = call(self.scroll, 'window')
        if window and call(window, 'firstResponder') == self.editor:
            call(window, 'makeFirstResponder:', ct.c_bool, (Pointer,), None)
        _tab_handlers.pop(self.editor, None)
        send(self.editor, 'setDelegate:', Pointer, None)
        call(self.delegate, 'release', None)
        call(self.scroll, 'removeFromSuperview', None)
        call(self.editor, 'release', None)
        call(self.scroll, 'release', None)
