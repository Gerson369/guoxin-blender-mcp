# SPDX-License-Identifier: GPL-3.0-or-later
"""Use Blender's language for both native controls and custom drawing."""

import bpy

from .zh_hans import MESSAGES


def register():
    contexts = bpy.app.translations.contexts
    catalog = {
        (context, source): translated
        for context in (contexts.default, contexts.operator_default, contexts.id_nodetree)
        for source, translated in MESSAGES.items()
    }
    bpy.app.translations.register(__package__, {
        "zh_HANS": catalog,
        "zh_CN": catalog,
    })


def unregister():
    bpy.app.translations.unregister(__package__)


def simplified_chinese():
    return bpy.app.translations.locale in {"zh_CN", "zh_HANS"}


def tr(message, /, **values):
    """Translate fixed interface text, leaving prompt and model data untouched."""
    if simplified_chinese():
        message = MESSAGES.get(message, message)
    return message.format(**values) if values else message


def tr_template(text):
    """Translate preformatted status text from BlendRelay's background checks."""
    translated = tr(text)
    if translated != text or not simplified_chinese():
        return translated

    for prefix, suffix, message in _STATUS_PATTERNS:
        if text.startswith(prefix) and text.endswith(suffix) and len(text) > len(prefix) + len(suffix):
            end = len(text) - len(suffix) if suffix else len(text)
            return tr(message, name=text[len(prefix):end])
    return text


_STATUS_PATTERNS = (
    ("", " assets found", "{name} assets found"),
    ("", " is installed", "{name} is installed"),
    ("", " was not found", "{name} was not found"),
    ("Install ", " and sign in, or show BlendRelay where it is.", "Install {name} and sign in, or show BlendRelay where it is."),
    ("BlendRelay is registered with ", "", "BlendRelay is registered with {name}"),
    ("Registering BlendRelay with ", "…", "Registering BlendRelay with {name}…"),
    ("BlendRelay is not registered with ", "", "BlendRelay is not registered with {name}"),
)
