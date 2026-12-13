# SPDX-License-Identifier: GPL-3.0-or-later
"""Save the active turn for an exact Blender project, with one process holding it."""

from copy import deepcopy
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
import uuid


_VERSION = 1
_MAX_BYTES = 4 * 1024 * 1024
_AGENTS = {'ANTIGRAVITY', 'CODEX', 'CLAUDE', 'OPENCODE'}
_REF_TYPES = {'OBJECT', 'COLLECTION', 'SCENE_COLLECTION'}
_FIELDS = {'turn_id', 'prompt', 'agent', 'model', 'chat_id', 'session_id', 'checkpoint',
           'task_mode', 'context', 'images', 'object_refs', 'verification_pass'}
_OPTIONAL_FIELDS = {'message', 'followups'}


def _id(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value) is not None


def _texts(values):
    return isinstance(values, (tuple, list)) and all(isinstance(value, str) for value in values)


def _refs(values):
    return isinstance(values, (tuple, list)) and all(
        _texts(ref) and len(ref) == 3 and ref[0] in _REF_TYPES and ref[1] for ref in values)


def _valid_message(value):
    return (isinstance(value, dict) and value.keys() == {'text', 'images', 'scene_refs'}
            and isinstance(value['text'], str) and bool(value['text'].strip())
            and _texts(value['images']) and _refs(value['scene_refs']))


def _valid_followup(value):
    if (not isinstance(value, dict)
            or value.keys() != {'id', 'draft', 'attachments', 'scene_refs', 'selection'}):
        return False
    selection = value['selection']
    return (_id(value['id']) and isinstance(value['draft'], str) and bool(value['draft'].strip())
            and _texts(value['attachments']) and _refs(value['scene_refs'])
            and (selection is None or (isinstance(selection, (tuple, list)) and
                 all(_texts(item) and len(item) == 2 and item[0] for item in selection))))


def _valid(record):
    followups = record.get('followups', ()) if isinstance(record, dict) else ()
    return (isinstance(record, dict) and _FIELDS <= record.keys() <= _FIELDS | _OPTIONAL_FIELDS
            and _id(record['turn_id']) and _id(record['chat_id'])
            and isinstance(record['prompt'], str) and bool(record['prompt'].strip())
            and isinstance(record['agent'], str) and record['agent'] in _AGENTS
            and isinstance(record['model'], str)
            and isinstance(record['session_id'], str)
            and (record['checkpoint'] == '' or _id(record['checkpoint']))
            and isinstance(record['task_mode'], str) and bool(record['task_mode'])
            and isinstance(record['context'], dict)
            and _texts(record['images'])
            and _refs(record['object_refs'])
            and ('message' not in record or _valid_message(record['message']))
            and isinstance(followups, (tuple, list)) and all(_valid_followup(item) for item in followups)
            and len({item['id'] for item in followups}) == len(followups)
            and isinstance(record['verification_pass'], bool))


def _reject_nonfinite(value):
    raise ValueError(f'Non-finite number in Blender recovery data: {value}')


def _sync_parent(path):
    if os.name == 'nt':
        return
    try:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Some filesystems support fsync on the data file but not directories.
        pass


def _write(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(raw) > _MAX_BYTES:
        raise ValueError('BlendRelay recovery data is too large')
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.recovery-', delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            pending.replace(path)
            _sync_parent(path)
        finally:
            pending.unlink(missing_ok=True)
    return json.loads(raw)['record']


def _try_lock(path):
    # Do not unlink the lock file. A second process could otherwise acquire a
    # reopened pathname that points at a different file from the held lock.
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    file = os.fdopen(fd, 'r+b', buffering=0)
    try:
        if os.name == 'nt':
            import msvcrt
            # Windows byte-range locks may extend beyond the end of the file.
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        file.close()
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            return None
        raise
    return file


class Journal:
    """An active-turn slot in the scene workspace for a single saved project."""

    def __init__(self, folder, project_path, workspace_id):
        if not project_path or not Path(project_path).is_absolute() or not _id(workspace_id):
            raise ValueError('Recovery needs a saved Blender project and a valid scene workspace ID')
        self.project_path = os.path.normcase(str(Path(project_path).resolve()))
        identity = dict(version=_VERSION, project=self.project_path, workspace_id=workspace_id)
        key = sha256(os.fsencode(f'{workspace_id}:{self.project_path}')).hexdigest()
        self.path = Path(folder).resolve() / 'run_recovery' / f'{key}.json'
        self._lock_path = self.path.with_suffix('.lock')
        self._identity = identity

    def _read(self):
        try:
            with self.path.open('rb') as file:
                contents = file.read(_MAX_BYTES + 1)
            if len(contents) > _MAX_BYTES:
                return None
            value = json.loads(contents, parse_constant=_reject_nonfinite)
        except (FileNotFoundError, ValueError, RecursionError):
            return None
        if (not isinstance(value, dict) or value.keys() != (self._identity.keys() | {'record'})
                or any(value[key] != identity for key, identity in self._identity.items())
                or not _valid(value['record'])):
            return None
        return value['record']

    def _store(self, record):
        if not _valid(record):
            raise ValueError('Invalid BlendRelay recovery data')
        return _write(self.path, {**self._identity, 'record': record})

    def _begin(self, record, *, replace):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = _try_lock(self._lock_path)
        if file is None:
            return None
        try:
            if not replace and self._read() is not None:
                file.close()
                return None
            return Lease(self, file, self._store(record))
        except BaseException:
            file.close()
            raise

    def begin(self, *, prompt, agent, model, chat_id, session_id='', checkpoint='',
              task_mode='AUTO', context=None, images=(), object_refs=(), verification_pass=False,
              turn_id=None, message=None, followups=()):
        """Start an explicitly requested turn and own its slot until it stops."""
        record = dict(turn_id=uuid.uuid4().hex if turn_id is None else turn_id, prompt=prompt,
                      agent=agent, model=model, chat_id=chat_id, session_id=session_id,
                      checkpoint=checkpoint, task_mode=task_mode,
                      context={} if context is None else context, images=images,
                      object_refs=object_refs, verification_pass=verification_pass)
        if message is not None:
            record['message'] = message
        if followups:
            record['followups'] = followups
        return self._begin(record, replace=True)

    def claim(self):
        """Return a leased pending turn, or None if unavailable or already owned."""
        try:
            self.path.stat()
        except FileNotFoundError:
            return None
        file = _try_lock(self._lock_path)
        if file is None:
            return None
        try:
            record = self._read()
            if record is not None:
                return Lease(self, file, record)
        except BaseException:
            file.close()
            raise
        file.close()
        return None


class Lease:
    """An exclusive ownership token, shared by the UI and provider reader."""

    def __init__(self, journal, file, record):
        self.journal = journal
        self._file = file
        self._record = record
        self._mutex = RLock()

    @property
    def record(self):
        with self._mutex:
            return deepcopy(self._record)

    def update(self, **fields):
        with self._mutex:
            if self._file.closed:
                return False
            if not fields.keys() <= ((_FIELDS - {'turn_id'}) | {'followups'}):
                raise ValueError('Invalid or immutable BlendRelay recovery field')
            self._record = self.journal._store({**self._record, **fields})
            return True

    def release(self):
        """Allow the same project to claim this turn after an interruption."""
        with self._mutex:
            self._file.close()

    def clear(self):
        """Forget this turn after it finishes, fails, or is explicitly stopped."""
        with self._mutex:
            if self._file.closed:
                return
            self.journal.path.unlink(missing_ok=True)
            _sync_parent(self.journal.path)
            self._file.close()

    def move_to(self, journal):
        """Transfer the active turn after an intentional Save As."""
        with self._mutex:
            if self._file.closed:
                return None
            if self.journal._identity['workspace_id'] != journal._identity['workspace_id']:
                raise ValueError('An interrupted task cannot move to a different scene workspace')
            if self.journal.path == journal.path:
                return self
            replacement = journal._begin(self._record, replace=False)
            if replacement is None:
                return None
            try:
                self.clear()
            except OSError:
                replacement.clear()
                raise
            return replacement
