"""Exercise direct supplements through Blender and a disposable fake Codex process.

blender --background --factory-startup --offline-mode --disable-autoexec \
  --python-exit-code 1 --python tests/blender_immediate_supplement.py -- DISPOSABLE_DIRECTORY
"""

import base64
import io
import json
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blendrelay_blender import ai_editor, bridge_ui as ui, chat_store, scene_references
from blender_isolation import isolate


SESSION = 'e87d6e90-eeaf-4013-abcb-ef0867286ae1'
REQUEST = '修正石桥和道路之间的接缝。'
SUPPLEMENT = '保留石桥高度，优先检查桥头。'
NEW_DRAFT = '再看一下对面的田块。'
QUEUED = '本轮成功后再检查主路。'
PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNImXYCAAMkAcMgVWSjAAAAAElFTkSuQmCC'


class AgentInput(io.StringIO):
    def __init__(self):
        super().__init__()
        self.prompt = ''
        self.received = Event()

    def close(self):
        if not self.closed:
            self.prompt = self.getvalue()
            self.received.set()
        super().close()


class FakeAgent:
    def __init__(self, args):
        self.args = args
        self.stdin = AgentInput()
        self.stdout = io.StringIO(json.dumps({'type': 'thread.started', 'thread_id': SESSION}) + '\n')
        self.exit_code = None

    def poll(self):
        return self.exit_code

    def await_prompt(self):
        assert self.stdin.received.wait(5), 'The fixture never received its prompt'
        self.agent_reader.join(timeout=5)
        assert not self.agent_reader.is_alive(), 'The fixture reader never finished'
        assert self.agent_session_id == SESSION
        return self.stdin.prompt


class FakeCancelWorker:
    def __init__(self):
        self.drained = False

    def is_alive(self):
        return not self.drained


def prepare_scene(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.temporary_directory = str(folder)
    bpy.context.preferences.filepaths.file_preview_type = 'NONE'
    isolate()
    scene_references.register()
    with (
        patch.object(ui, 'refresh_models_async'),
        patch.object(ui.sketch, 'register_overlay'),
        patch.object(ui.viewport_hud, 'register_hud'),
    ):
        ui.register()
    ui.STATE.update(root=str(folder / 'runtime'), online=True)
    scene = bpy.context.scene
    scene.blendrelay_runtime_dir = ui.STATE['root']
    scene.blendrelay_agent_backend = 'CODEX'
    executable = folder / 'fake-codex'
    executable.touch()
    scene.blendrelay_codex_path = str(executable)
    scene.blendrelay_codex_model = ui.MODEL_CUSTOM
    scene.blendrelay_codex_model_custom = 'fixture-original-model'
    scene.blendrelay_continue_conversation = False
    scene.blendrelay_auto_verify = False
    scene.blendrelay_task_mode = 'DATA'
    for name in ('Original Bridge', 'Supplement Road', 'New Draft Field'):
        scene.collection.objects.link(bpy.data.objects.new(name, None))
    assert bpy.ops.wm.save_as_mainfile(filepath=str(folder / 'project.blend')) == {'FINISHED'}
    return scene


def verify(folder):
    folder.mkdir(parents=True, exist_ok=True)
    assert not any(folder.iterdir()), 'Use an empty directory for these disposable fixtures'
    scene = prepare_scene(folder)
    original_image, supplement_image, new_image = (
        folder / filename for filename in ('original.png', 'supplement.png', 'new-draft.png')
    )
    for image in (original_image, supplement_image, new_image):
        image.write_bytes(base64.b64decode(PNG))

    processes = []
    cancel_worker = FakeCancelWorker()

    def launch(args, **_options):
        assert Path(args[0]) == Path(scene.blendrelay_codex_path)
        process = FakeAgent(args)
        processes.append(process)
        return process

    def select_draft(text, path, object_name):
        scene.blendrelay_codex_prompt = text
        ui.set_reference_images(scene, [path])
        scene.blendrelay_draft_scene_refs.clear()
        scene_references.attach(scene, (scene.objects[object_name],))

    def draft_is_intact():
        assert scene.blendrelay_codex_prompt == NEW_DRAFT
        assert ui.reference_images(scene) == [str(new_image)]
        assert scene_references.snapshot(scene) == (('OBJECT', 'New Draft Field', ''),)

    def submit(text):
        select_draft(text, supplement_image, 'Supplement Road')
        ui.send_supplement(bpy.context, ai_editor.draft_submission(scene))

    def pending_is_held(text):
        assert not ui.STATE.get('pending_supplement')
        entries = ai_editor._queued_for(scene)
        entry = next(entry for entry in entries if entry['draft'] == text)
        assert entry['status'] == 'held' and entry['run'] is None
        assert entry['attachments'] == (str(supplement_image),)
        assert entry['scene_refs'] == (('OBJECT', 'Supplement Road', ''),)

    with (
        patch.object(ui, 'ensure_connected'),
        patch.object(ui, '_CODEX_SOURCE', 'live'),
        patch.object(ui, '_CODEX_OFFERED', set()),
        patch.object(ui.subprocess, 'Popen', side_effect=launch),
        patch.object(ui.agent_process, 'cancel', return_value=cancel_worker) as cancel,
        patch.object(ai_editor, 'finish_queued_followup', wraps=ai_editor.finish_queued_followup) as finish,
        patch.object(ai_editor, 'transfer_queued_followup', wraps=ai_editor.transfer_queued_followup) as transfer,
    ):
        context = bpy.context
        scene.render.image_settings.quality = 67
        select_draft(REQUEST, original_image, 'Original Bridge')
        ui.start_agent(context)
        ui.detach_sent_references(scene)
        assert REQUEST in processes[0].await_prompt()
        initial_copy = processes[0].args[processes[0].args.index('--image') + 1]
        assert scene.render.image_settings.quality == 67
        assert 'resume' not in processes[0].args
        old_run = ui.STATE['active_agent_run_id']
        chat_id = ai_editor.reserve_turn_chat()
        select_draft(QUEUED, original_image, 'Original Bridge')
        assert ai_editor._queue_followup(context)
        queued, = ai_editor._queued_for(scene)
        assert queued['draft'] == QUEUED and queued['run'] == old_run
        assert not scene.blendrelay_codex_prompt
        # The replacement must continue the actual running model, even after a dropdown change.
        scene.blendrelay_codex_model_custom = 'fixture-new-model'
        submit(SUPPLEMENT)
        cancel.assert_called_once()
        assert len(processes) == 1
        assert old_run in ui.STATE['stopped_runs']
        assert ui.scene_changed_since(dict(agent_run_id=old_run))
        assert scene.blendrelay_codex_prompt == SUPPLEMENT, 'Only the caller clears the live composer'
        finish.assert_not_called()
        select_draft(NEW_DRAFT, new_image, 'New Draft Field')
        ui.poll_supplement(context)
        assert len(processes) == 1
        processes[0].exit_code = -15
        ui.poll_supplement(context)
        assert len(processes) == 1, 'The child exited, but cancellation has not drained'

        cancel_worker.drained = True
        ui.poll_supplement(context)
        assert len(processes) == 2
        new_run = ui.STATE['active_agent_run_id']
        assert new_run and new_run != old_run
        transfer.assert_called_once_with(old_run, new_run)
        assert queued['run'] == new_run and queued['status'] == 'waiting'
        assert ai_editor.reserve_turn_chat() == chat_id
        draft_is_intact()

        replacement = processes[1]
        prompt = replacement.await_prompt()
        assert replacement.args[replacement.args.index('resume') + 1] == SESSION
        assert replacement.args[replacement.args.index('--model') + 1] == 'fixture-original-model'
        first = replacement.args.index('--image') + 1
        vision_copy, earlier_attachment = replacement.args[first:first + 2]
        assert Path(vision_copy).is_file() and earlier_attachment == str(original_image)
        assert f'{supplement_image.name}, {original_image.name}' in prompt
        assert Path(vision_copy).name.endswith('-reference-vision.jpg') and vision_copy != initial_copy
        assert scene.render.image_settings.quality == 67
        assert str(new_image) not in replacement.args
        assert all(text in prompt for text in (REQUEST, SUPPLEMENT, 'Original Bridge', 'Supplement Road'))
        assert NEW_DRAFT not in prompt and 'New Draft Field' not in prompt
        messages = [item for item in ai_editor.activity() if item['kind'] == 'user']
        assert [item['text'] for item in messages] == [REQUEST, SUPPLEMENT]
        assert messages[0]['scene_refs'] == [('OBJECT', 'Original Bridge', '')]
        assert messages[-1]['scene_refs'] == [('OBJECT', 'Supplement Road', '')]
        assert messages[-1]['images'] == [str(supplement_image)]
        journal = ui.STATE['recovery_lease'].record
        assert journal['message']['text'] == SUPPLEMENT
        assert journal['message']['scene_refs'] == [['OBJECT', 'Supplement Road', '']]
        assert len(journal['object_refs']) == 2
        assert [entry['draft'] for entry in journal['followups']] == [QUEUED]
        saved = chat_store.load(ai_editor._chat['folder'], chat_id)
        saved_messages = [item for item in saved['items'] if item['kind'] == 'user']
        assert [item['text'] for item in saved_messages] == [REQUEST, SUPPLEMENT]
        assert saved_messages[-1]['scene_refs'] == [['OBJECT', 'Supplement Road', '']]
        ui.poll_supplement(context)
        assert len(processes) == 2, 'A timer polling twice must not send the supplement twice'

        failed = '发送失败的补充也要保留。'
        submit(failed)
        select_draft(NEW_DRAFT, new_image, 'New Draft Field')
        replacement.exit_code = -15
        with patch.object(ui.subprocess, 'Popen', side_effect=RuntimeError('Fixture launch failed')):
            ui.poll_supplement(context)
        assert len(processes) == 2
        pending_is_held(failed)
        assert queued['run'] is None and queued['status'] == 'held'
        draft_is_intact()
        assert finish.call_args.args == (new_run, False)

        # An OpenCode service can refuse interruption even though the CLI is healthy.
        select_draft(REQUEST, original_image, 'Original Bridge')
        ui.start_agent(context)
        ui.detach_sent_references(scene)
        latest = processes[-1]
        latest.await_prompt()
        count = len(processes)
        latest_run = ui.STATE['active_agent_run_id']
        denied = 'OpenCode 无法中断时保留补充。'
        ui.STATE['agent_backend'] = 'OPENCODE'
        cancel.reset_mock()
        with patch.object(ui.agent_process, 'interrupt_opencode', return_value=False) as interrupt:
            submit(denied)
            select_draft(NEW_DRAFT, new_image, 'New Draft Field')
            ui.STATE['pending_supplement']['remote_worker'].join(timeout=5)
            ui.poll_supplement(context)
            interrupt.assert_called_once_with(latest.agent_executable, SESSION)
        cancel.assert_not_called()
        pending_is_held(denied)
        draft_is_intact()
        assert len(processes) == count and ui.STATE['active_agent_run_id'] == latest_run

        stale = '切到另一场景时保留补充。'
        ui.STATE['agent_backend'] = 'CODEX'
        submit(stale)
        select_draft(NEW_DRAFT, new_image, 'New Draft Field')
        latest.exit_code = -15
        other = bpy.data.scenes.new('Unrelated scene')
        context.window.scene = other
        ui.poll_supplement(context)
        assert len(processes) == count
        assert not other.blendrelay_codex_prompt and not ui.reference_images(other)
        context.window.scene = scene
        pending_is_held(stale)
        draft_is_intact()

        select_draft(REQUEST, original_image, 'Original Bridge')
        ui.start_agent(context)
        running = processes[-1]
        running.await_prompt()
        select_draft(QUEUED, new_image, 'New Draft Field')
        assert ai_editor._queue_followup(context)
        Path(ui.STATE['agent_output']).write_text('Fixture finished', encoding='utf-8')
        running.exit_code = 0
        ui.check_agent()
        ai_editor._poll_queued_followup(context)
        assert processes[-1] is not running and 'New Draft Field' in processes[-1].await_prompt()
        last = next(item for item in reversed(ai_editor.activity()) if item['kind'] == 'user')
        assert last['text'] == QUEUED
        assert last['scene_refs'] == [('OBJECT', 'New Draft Field', '')]
        assert last['images'] == [str(new_image)]
        Path(ui.STATE['agent_output']).write_text('Queued fixture finished', encoding='utf-8')
        processes[-1].exit_code = 0
        with patch.object(ai_editor, 'schedule_followups'):
            ui.check_agent()

    legacy = '这里的没修正\n\n场景引用\n物体 · 南院 · 平行后篱\n集合 · 菜地'
    assert scene_references.message_parts({'text': legacy}) == (
        '这里的没修正', [('OBJECT', '南院 · 平行后篱', ''), ('COLLECTION', '菜地', '')])
    assert scene_references.message_parts({'text': legacy, 'scene_refs': []}) == (legacy, [])
    print('PASS immediate supplement waits for cancellation, resumes the original session and model, preserves newer drafts, transfers the queue and keeps undelivered supplements', flush=True)


if __name__ == '__main__':
    verify(Path(sys.argv[sys.argv.index('--') + 1]).resolve())
