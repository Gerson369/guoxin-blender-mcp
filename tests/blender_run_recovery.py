"""Run the seed and reopen phases in separate Blender background processes.

blender --background --factory-startup --offline-mode --disable-autoexec \
  --python-exit-code 1 --python tests/blender_run_recovery.py -- seed DISPOSABLE_DIRECTORY
blender --background --factory-startup --offline-mode --disable-autoexec \
  --python-exit-code 1 --python tests/blender_run_recovery.py -- reopen DISPOSABLE_DIRECTORY
"""

import base64
import io
import json
from pathlib import Path
import sys
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import ai_editor, agent_preferences, bridge_ui as ui, general, hud_preferences
from blendrelay_blender import run_recovery, scene_references


SESSION = 'e87d6e90-eeaf-4013-abcb-ef0867286ae1'
PROMPT = 'Inspect the fixture geometry and report current progress.'
QUEUED = '继续检查这个模型，但保留原材料。'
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


class TestAgent:
    def __init__(self, args):
        self.args = args
        self.stdin = AgentInput()
        self.stdout = io.StringIO(json.dumps({'type': 'thread.started', 'thread_id': SESSION}) + '\n')
        self.done = None

    def poll(self):
        return self.done


def main(phase, folder):
    if phase == 'seed':
        folder.mkdir(parents=True, exist_ok=True)
        assert not any(folder.iterdir()), 'Use an empty directory for these disposable fixtures'
    elif phase != 'reopen' or not (folder / 'project.blend').is_file():
        raise ValueError('Run the seed phase in an empty test directory first')

    data = folder / 'blendrelay-data'
    preferences = folder / 'prefs'
    preferences.mkdir(exist_ok=True)
    for module in (agent_preferences, hud_preferences):
        path = preferences / module.settings_path().name
        module.settings_path = lambda original=path: original

    history = []

    def launch(args, **_options):
        assert Path(args[0]) == folder / 'fake-codex'
        agent = TestAgent(args)
        history.append(agent)
        return agent

    def cancel(agent, **_options):
        agent.done = -15

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.temporary_directory = str(folder)
    ui.refresh_models_async = lambda: None
    ui.sketch.register_overlay = lambda: None
    ui.viewport_hud.register_hud = lambda: None
    ui.viewport_hud.ensure_hud_modal = lambda: None
    ui.ensure_connected = lambda context=None: True
    ui._CODEX_SOURCE = 'live'
    ai_editor.schedule_followups = lambda *_args, **_kwargs: None
    scene_references.register()
    ui.register()
    ui.STATE.update(root=str(data), online=True)

    project = folder / 'project.blend'
    copy = folder / 'same-id-save-copy.blend'
    unrelated = folder / 'unrelated.blend'
    queue_image = folder / 'queued-reference.png'
    if phase == 'seed':
        (folder / 'fake-codex').touch()

    def settings():
        scene = bpy.context.scene
        scene.blendrelay_runtime_dir = str(data)
        scene.blendrelay_agent_backend = 'CODEX'
        scene.blendrelay_codex_path = str(folder / 'fake-codex')
        scene.blendrelay_codex_model = ui.MODEL_DEFAULT
        scene.blendrelay_auto_verify = False
        scene.blendrelay_task_mode = 'DATA'
        return scene

    def save(path, duplicate=False):
        assert bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=duplicate) == {'FINISHED'}

    def open_file(path):
        assert bpy.ops.wm.open_mainfile(filepath=str(path)) == {'FINISHED'}
        assert Path(bpy.data.filepath) == path
        return ui.recover_open_project(bpy.context)

    def start(agent_prompt=PROMPT):
        scene = settings()
        scene.blendrelay_codex_prompt = agent_prompt
        assert bpy.ops.blendrelay.send_to_agent() == {'FINISHED'}
        agent = history[-1]
        assert agent.stdin.received.wait(5) and agent_prompt in agent.stdin.prompt
        return agent

    with patch.object(ui.subprocess, 'Popen', side_effect=launch), patch.object(ui.agent_process, 'cancel', side_effect=cancel):
        if phase == 'seed':
            settings()
            save(unrelated)
            scene = bpy.context.scene
            bpy.ops.mesh.primitive_cube_add()
            bpy.context.active_object.name = 'Saved Cube'
            if 'blendrelay_workspace_id' in scene:
                del scene['blendrelay_workspace_id']
            save(project)
            # The first task should recover even if the workspace ID was only
            # written to the sidecar index, not to the user's .blend yet.
            general.workspace_root(data, scene)
            assert scene.get('blendrelay_workspace_id')
            save(copy, duplicate=True)
            start()
            scene.blendrelay_codex_prompt = '这条排队补充已经撤回。'
            assert ai_editor._queue_followup(bpy.context)
            removed, = ai_editor._queued_for(scene)
            assert ai_editor._return_queued_followup(bpy.context, removed['id'])
            assert not ui.STATE['recovery_lease'].record['followups']
            queue_image.write_bytes(base64.b64decode(PNG))
            scene.blendrelay_codex_prompt = QUEUED
            ui.set_reference_images(scene, (queue_image,))
            scene_references.attach(scene, (scene.objects['Saved Cube'],))
            assert ai_editor._queue_followup(bpy.context)
            assert not scene.blendrelay_codex_prompt and not ui.reference_images(scene)
            # Let the real reader consume the session identifier with the run still active.
            deadline = monotonic() + 5
            while history[-1].agent_session_id != SESSION and monotonic() < deadline:
                sleep(.01)
            assert history[-1].agent_session_id == SESSION
            identity = general.known_workspace_id(scene, data)
            slot = run_recovery.Journal(data / 'workspaces' / identity, str(project), identity)
            assert slot.path.is_file() and slot.claim() is None
            bpy.ops.object.empty_add()
            bpy.context.active_object.name = 'Unsaved Geometry'
            assert len(history) == 1 and history[0].poll() is None
            history[0].agent_reader.join(timeout=5)
            # Exercise the exit handler while the fake provider is patched.
            ui.shutdown_recoverable_agent()
            assert history[0].poll() is not None
            pending = slot.claim()
            assert pending is not None and pending.record['session_id'] == SESSION
            followup, = pending.record['followups']
            assert followup['draft'] == QUEUED and followup['attachments'] == [str(queue_image)]
            assert followup['scene_refs'] == [['OBJECT', 'Saved Cube', '']]
            pending.release()
            print('PASS seed clean exit preserved one in-flight run and did not save the unsaved scene change', flush=True)
            return

        # A fresh Blender process must leave unrelated files and copies with the same
        # workspace ID alone. Only opening the original project can continue it.
        open_file(unrelated)
        open_file(copy)
        assert not history and not ai_editor._queued_for(bpy.context.scene)
        open_file(project)
        assert len(history) == 1
        identity = general.known_workspace_id(bpy.context.scene, data)
        slot = run_recovery.Journal(data / 'workspaces' / identity, str(project), identity)
        resumed = history[0]
        assert resumed.stdin.received.wait(5) and PROMPT in resumed.stdin.prompt
        assert 'resume' in resumed.args and resumed.args[resumed.args.index('resume') + 1] == SESSION
        assert 'Saved Cube' in bpy.data.objects and 'Unsaved Geometry' not in bpy.data.objects
        assert sum(item['kind'] == 'user' for item in ai_editor.activity()) == 1
        followup, = ai_editor._queued_for(bpy.context.scene)
        assert followup['draft'] == QUEUED and followup['run'] == ui.STATE['active_agent_run_id']
        assert followup['attachments'] == (str(queue_image),)
        assert followup['scene_refs'] == (('OBJECT', 'Saved Cube', ''),)
        ui.recover_open_project(bpy.context)
        ui.recover_open_project(bpy.context)
        assert len(history) == 1

        # Moving to another file suspends the run and its pending jobs, and
        # returning to this file may continue it without a synthetic user message.
        old = ui.STATE['active_agent_run_id']
        open_file(unrelated)
        assert resumed.poll() is not None and old in ui.STATE['stopped_runs']
        assert len(history) == 1 and slot.path.is_file()
        assert not ai_editor._queued_for(bpy.context.scene)
        open_file(project)
        assert len(history) == 2
        followup, = ai_editor._queued_for(bpy.context.scene)
        assert followup['run'] == ui.STATE['active_agent_run_id']
        ai_editor._poll_queued_followup(bpy.context)
        assert len(history) == 2, 'Wait for the resumed task to finish before sending the supplement'
        latest = history[-1]
        assert latest.stdin.received.wait(5)
        latest.agent_reader.join(timeout=5)
        Path(ui.STATE['agent_output']).write_text('Resumed task completed', encoding='utf-8')
        latest.done = 0
        ui.check_agent()
        bpy.context.scene.blendrelay_codex_prompt = '保留我还没发出的草稿。'
        ai_editor._poll_queued_followup(bpy.context)
        assert len(history) == 3
        sent = history[-1]
        assert sent.stdin.received.wait(5)
        assert QUEUED in sent.stdin.prompt and 'Saved Cube' in sent.stdin.prompt
        assert 'queued-reference.png' in sent.stdin.prompt
        assert bpy.context.scene.blendrelay_codex_prompt == '保留我还没发出的草稿。'
        assert not ai_editor._queued_for(bpy.context.scene)
        ai_editor._poll_queued_followup(bpy.context)
        assert len(history) == 3
        assert bpy.ops.blendrelay.cancel_agent() == {'FINISHED'}
        assert not slot.path.exists()
        open_file(unrelated)
        open_file(project)
        assert len(history) == 3

        # Genuine completion and provider failures are terminal, even when a
        # previous task in the same project was interrupted.
        for code in (0, 1):
            terminal = start(f'{PROMPT} Fixture exit code {code}.')
            terminal.done = code
            terminal.agent_reader.join(timeout=5)
            ui.check_agent()
            assert not slot.path.exists()
            count = len(history)
            open_file(unrelated)
            open_file(project)
            assert len(history) == count

        start(f'{PROMPT} Save As fixture.')
        bpy.context.scene.blendrelay_codex_prompt = QUEUED
        assert ai_editor._queue_followup(bpy.context)
        renamed = folder / 'saved-under-new-name.blend'
        save(renamed)
        followup, = ai_editor._queued_for(bpy.context.scene)
        assert followup['file'] == str(renamed)
        moved = run_recovery.Journal(data / 'workspaces' / identity, str(renamed), identity)
        assert not slot.path.exists() and moved.path.is_file()
        count = len(history)
        open_file(unrelated)
        open_file(project)
        assert len(history) == count and not ai_editor._queued_for(bpy.context.scene)
        open_file(renamed)
        assert len(history) == count + 1
        followup, = ai_editor._queued_for(bpy.context.scene)
        assert followup['run'] == ui.STATE['active_agent_run_id']
        assert bpy.ops.blendrelay.cancel_agent() == {'FINISHED'} and not moved.path.exists()
        print('PASS cross-process resume, queue delivery, strict file identity, manual stop and Save As', flush=True)


if __name__ == '__main__':
    _phase, _folder = sys.argv[sys.argv.index('--') + 1:]
    main(_phase, Path(_folder).resolve())
