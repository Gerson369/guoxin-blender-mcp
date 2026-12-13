# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect bounded, relevant conversation context without Blender."""

from itertools import islice
from pathlib import Path
import re
import stat


_RECENT_ITEMS = 120
_MAX_TURNS = 2
_MESSAGE_LIMIT = 750
_MAX_REFERENCES = 24
_MAX_IMAGES = 3
_IMAGE_CANDIDATES = 16
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_FORMATS = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
_CAPTURE_FOLDERS = ('captures', 'focused_views')
_PAST_IMAGE = re.compile(
    r'上图(?!案|层|形|纸|书|标|集|像|例|片)|前图'
    r'|(?:上面|刚才|前面|上张|上一张|前一张|前两张)(?:的)?(?:那张|那两张|这张|这两张|两张)?'
    r'(?:截图|图片|参考图|图像|画面|图)'
    r'|\b(?:previous|earlier|above|last)\s+(?:reference\s+)?(?:screenshot|image|picture|capture)s?\b'
    r'|\b(?:screenshot|image|picture|capture)s?\s+(?:above|from earlier)\b',
    re.IGNORECASE,
)
_FOLLOW_UP = re.compile(
    r'继续|刚才|上一(?:步|轮|次|条|版)|前面|上面|按(?:刚才|这个|那个)|照(?:之前|这个|那个)'
    r'|\b(?:continue|as before|as above|earlier|previous|same as)\b',
    re.IGNORECASE,
)
_SHORT_CONFIRMATION = re.compile(
    r'\s*(?:可以|好|好的|行|对|是的|做吧|就这样|同意|go ahead|sounds good|okay|ok)[。！!\s]*',
    re.IGNORECASE,
)
_DEICTIC = re.compile(r'这里|那里|这块|那块|这边|那边|(?:这|那)(?:一带|棵|栋|座|片|处|段)')
_OPERATIONAL = re.compile(
    r'\b(?:BLENDER_OFFLINE|WRONG_SCENE|ECONNREFUSED)\b|traceback \(most recent call last\)|'
    r'connection refused|BlendRelay.{0,12}(?:断开|离线)|Blender.{0,12}(?:未连接|已断开)',
    re.IGNORECASE,
)
_WORDS = re.compile(r'[a-z][a-z0-9_-]{3,}|[\u3400-\u9fff]+')
_GENERIC = re.compile(
    r'\b(?:blender|scene|model|object|layout|adjust|change|create|improve|make|want|'
    r'looks?|better|with|from|only|keep|should|would|these|those|this|that|what|which|previous)\b'
    r'|场景|模型|物体|对象|项目|调整|布局|修改|上一版|这些|整体|更加|合理|改善|创建|生成|保持|这个|当前|帮助|帮我|位置|效果|优化|细节'
    r'|参考|截图|图片|图像|上图|看一下|先不要|只分析|继续|刚才|这里|那里|检查|核对|查看|重点',
)


def _terms(text):
    words = _WORDS.findall(_GENERIC.sub(' ', text.lower()[:3000]))
    terms = set()
    for word in words:
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[index:index + 2] for index in range(len(word) - 1))
    return terms


def _turns(activity):
    turns = []
    turn = []
    for item in activity[-_RECENT_ITEMS:]:
        if not isinstance(item, dict):
            continue
        if item.get('kind') == 'user':
            if turn:
                turns.append(turn)
            turn = [item]
        elif turn:
            turn.append(item)
            if item.get('kind') == 'footer':
                if not item.get('undone'):
                    turns.append(turn)
                turn = []
    if turn:
        turns.append(turn)
    return turns


def _message(item):
    text = item.get('text')
    if not isinstance(text, str):
        return ''
    return excerpt(text.strip(), _MESSAGE_LIMIT)


def excerpt(text, limit):
    if len(text) <= limit:
        return text
    head = (limit - 3) // 2
    return text[:head].rstrip() + '\n…\n' + text[-(limit - 3 - head):].lstrip()


def _references(item):
    references = item.get('scene_refs')
    if not isinstance(references, (list, tuple)):
        return []
    return [{'kind': ref[0], 'name': ref[1]} for ref in references[:_MAX_REFERENCES]
            if isinstance(ref, (list, tuple)) and len(ref) == 3
            and ref[0] in ('OBJECT', 'COLLECTION', 'SCENE_COLLECTION') and isinstance(ref[1], str) and ref[1]]


def _reference_keys(references):
    return {(ref['kind'], ref['name']) for ref in references}


def _reference_terms(references):
    return _terms(' '.join(ref['name'] for ref in references))


def _related_turns(draft, turns, *, references=(), has_attachments=False, related_text=''):
    keys = _reference_keys(references)
    request_terms = _terms(draft)
    terms = request_terms | _terms(related_text) | _reference_terms(references)
    confirmation = not has_attachments and not keys and _SHORT_CONFIRMATION.fullmatch(draft)
    follow_up = bool(_FOLLOW_UP.search(draft) or _PAST_IMAGE.search(draft)
                     or (not has_attachments and not keys and _DEICTIC.search(draft)))
    for turn in turns:
        request = _message(turn[0])
        if not request:
            continue
        complete = turn[-1].get('state') == 'end'
        replies = []
        if complete:
            replies = [_message(item) for item in turn if item.get('kind') == 'text'
                       and isinstance(item.get('text'), str) and not _OPERATIONAL.search(item['text'])]
            replies = [reply for reply in replies if reply][-2:]
        turn_refs = _references(turn[0])
        same_reference = bool(keys & _reference_keys(turn_refs))
        turn_terms = _reference_terms(turn_refs)
        if keys and turn_refs and not same_reference and not request_terms & turn_terms:
            continue
        # A short confirmation belongs to the nearest turn. A named attachment can
        # also point back to an older turn even if both requests say only “this”.
        overlap = terms & (_terms(request + ' ' + ' '.join(replies)) | turn_terms)
        score = (3 if same_reference or (confirmation and turn is turns[-1])
                 else 2 if overlap else int(follow_up and turn is turns[-1] and not keys))
        if score:
            message = {'role': 'user', 'text': request}
            if turn_refs:
                message['scene_references'] = turn_refs
            yield score, turn, [message, *({'role': 'assistant', 'text': reply} for reply in replies)]


def _history(related):
    # Keep exact matches first when choosing, and then present the chosen turns in chat order.
    ranked = sorted(enumerate(related), key=lambda match: (match[1][0], match[0]))[-_MAX_TURNS:]
    return [message for _, (_, _, messages) in sorted(ranked) for message in messages]


def _image_format(suffix, header):
    if suffix == '.png':
        return header.startswith(b'\x89PNG\r\n\x1a\n')
    if suffix in ('.jpg', '.jpeg'):
        return header.startswith(b'\xff\xd8\xff')
    if suffix == '.gif':
        return header.startswith((b'GIF87a', b'GIF89a'))
    return header.startswith(b'RIFF') and header[8:12] == b'WEBP'


def _image_paths(paths, authorized_folders=()):
    accepted = {}
    for value in islice(paths, _IMAGE_CANDIDATES):
        if len(accepted) >= _MAX_IMAGES:
            break
        if not isinstance(value, (str, Path)):
            continue
        try:
            path = Path(value).expanduser()
            if not path.is_absolute() or path.suffix.lower() not in _FORMATS:
                continue
            path = path.resolve(strict=True)
            if path in accepted or ',' in str(path) or path.suffix.lower() not in _FORMATS:
                continue
            if authorized_folders and not any(path.is_relative_to(folder) for folder in authorized_folders):
                continue
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_IMAGE_BYTES:
                continue
            with path.open('rb') as stream:
                if _image_format(path.suffix.lower(), stream.read(16)):
                    accepted[path] = path.name
        except (OSError, ValueError, RuntimeError):
            continue
    return accepted


def _historical_images(turns, root):
    try:
        workspace = Path(root).resolve(strict=True)
    except (OSError, TypeError, ValueError, RuntimeError):
        return {}
    folders = tuple(workspace / folder for folder in _CAPTURE_FOLDERS)
    for turn in turns:
        for item in reversed(turn):
            field = {'images': 'paths', 'user': 'images'}.get(item.get('kind'))
            if field and isinstance(item.get(field), (list, tuple)):
                if found := _image_paths(item[field], folders):
                    return found
    return {}


def build(draft, activity, *, images=(), scene_refs=(), trusted_image_root=None):
    """Return contextual data and the image paths explicitly authorized for this draft.

    Past conversation and screenshots are observations. A completed answer supplies context
    only if it relates to the draft. An explicit follow-up may use the previous request,
    while its interrupted reply is omitted. Never use history screenshots implicitly.
    """
    turns = _turns(activity)
    context = {}
    references = _image_paths(images)
    related = list(_related_turns(draft, turns, references=_references({'scene_refs': scene_refs}),
                                  has_attachments=bool(references)))
    if messages := _history(related):
        context['recent_context'] = messages
    if not images and trusted_image_root is not None and _PAST_IMAGE.search(draft):
        ranked = sorted(reversed(related), key=lambda match: match[0], reverse=True)
        candidates = [turn for score, turn, _ in ranked if score >= 2]
        # Earlier views may show a different area. Fall back to preceding captures
        # only when the request does not supply a separate topic or a named attachment.
        if not candidates and not scene_refs and not _terms(_PAST_IMAGE.sub('', draft)):
            candidates = reversed(turns)
        references = _historical_images(candidates, trusted_image_root)
    if references:
        context['image_references'] = list(references.values())
    return context, tuple(str(path) for path in references)


def build_followup(request, reply, activity):
    """Keep earlier user guidance and the latest turn's tool observations distinct."""
    latest = next((index for index in range(len(activity) - 1, -1, -1)
                   if activity[index].get('kind') == 'user'), None)
    if latest is None:
        return {}
    context = {}
    user_message = activity[latest]
    references = _references(user_message)
    messages = _history(_related_turns(request, _turns(activity[:latest]), related_text=reply,
                                      references=references, has_attachments=bool(user_message.get('images'))))
    if messages:
        context['recent_context'] = messages
    if references:
        context['latest_scene_references'] = references
    if user_message.get('images'):
        context['latest_turn_had_reference_images'] = True
    observations = []
    for item in reversed(activity[latest + 1:]):
        if item.get('kind') == 'tool':
            action = str(item.get('label') or item.get('text') or '').strip()[:180]
            if action:
                observations.append({'action': action, 'reported_error': item.get('ok') is False})
                if len(observations) == 10:
                    break
    if observations:
        context['latest_tool_observations'] = list(reversed(observations))
    return context
