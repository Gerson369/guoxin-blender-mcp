"""Run with Blender in background mode and an empty disposable output folder."""

import base64
from pathlib import Path
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blendrelay_blender import ai_editor, bridge_ui, prompt_rewrite, scene_references, setup_check

DRAFT = '树和石头看着挤成一团，想自然一点。'
REVISED = '调整这一带的树和石头，让它们有疏有密。先找出挤在一起的地方，再调整遮挡和间距。'
PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l1sAAAAASUVORK5CYII='


def wait_for_result():
    deadline = monotonic() + 4
    while ai_editor.STATE['rewrite_job']['replies'].empty() and monotonic() < deadline:
        sleep(.01)
    assert not ai_editor.STATE['rewrite_job']['replies'].empty()


def verify(folder):
    folder.mkdir(parents=True, exist_ok=True)
    reference = folder / '河岸参考.png'
    reference.write_bytes(base64.b64decode(PNG))
    other_reference = folder / '另一张参考.png'
    other_reference.write_bytes(reference.read_bytes())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.temporary_directory = str(folder)
    bpy.types.Scene.blendrelay_codex_prompt = bpy.props.StringProperty(update=ai_editor.draft_updated)
    bpy.types.Scene.blendrelay_codex_path = bpy.props.StringProperty()
    bpy.types.Scene.blendrelay_only_selected = bpy.props.BoolProperty()
    bpy.types.Scene.blendrelay_reference_image = bpy.props.StringProperty()
    bpy.types.Scene.blendrelay_reference_images = bpy.props.StringProperty(default='[]')
    scene_references.register()

    context = bpy.context
    scene = context.scene
    ai_editor.follow_scene(scene)
    ai_editor.add_activity('修一下门口石阶', 'user')
    ai_editor.add_activity('已修整石阶和土路的接缝。', 'final')
    ai_editor.add_activity('', 'end')
    bpy.ops.mesh.primitive_cube_add()
    focus = context.active_object
    focus.name = '河岸石头'
    scene_references.attach(scene, (focus,))
    bridge_ui.set_reference_images(scene, (reference,))
    scene.blendrelay_codex_prompt = DRAFT
    original_matrix = focus.matrix_world.copy()
    expected_turns = len(ai_editor.activity())

    seen = []

    def rewrite(executable, draft, *, context, images):
        seen.append((executable, draft, context, images))
        return REVISED

    with (
        patch.object(setup_check, 'find_executable', return_value='/fixture/codex'),
        patch.object(prompt_rewrite, 'rewrite', side_effect=rewrite),
        patch.object(bridge_ui, 'start_agent', side_effect=AssertionError('Optimization launched scene work')),
    ):
        ai_editor._request_rewrite(context)
        wait_for_result()
        ai_editor._poll_rewrite(scene)
        assert scene.blendrelay_codex_prompt == REVISED and ai_editor._rewrite_original(scene) == DRAFT
        _, sent, hints, images = seen[0]
        assert sent == DRAFT and images == (str(reference),)
        assert hints['scene']['only_selected'] is False
        assert hints['scene']['active_object'] == focus.name
        assert hints['scene']['attached_scene_references'] == [{'kind': 'OBJECT', 'name': focus.name}]
        ai_editor._request_rewrite(context)
        assert scene.blendrelay_codex_prompt == DRAFT and ai_editor._rewrite_original(scene) is None

        for cleared in ('', '  \n'):
            ai_editor._request_rewrite(context)
            wait_for_result()
            ai_editor._poll_rewrite(scene)
            assert ai_editor._rewrite_original(scene) == DRAFT
            scene.blendrelay_codex_prompt = cleared
            assert ai_editor._rewrite_original(scene) is None
            assert ai_editor._rewrite_label(scene) == ai_editor.tr('Optimize prompt')
            scene.blendrelay_codex_prompt = DRAFT
            assert ai_editor._rewrite_original(scene) is None

        ai_editor._request_rewrite(context)
        wait_for_result()
        scene.blendrelay_codex_prompt = ''
        scene.blendrelay_codex_prompt = DRAFT
        ai_editor._poll_rewrite(scene)
        assert scene.blendrelay_codex_prompt == DRAFT and ai_editor._rewrite_original(scene) is None

        ai_editor._request_rewrite(context)
        wait_for_result()
        bridge_ui.set_reference_images(scene, (other_reference,))
        ai_editor._poll_rewrite(scene)
        assert scene.blendrelay_codex_prompt == DRAFT and ai_editor._rewrite_original(scene) is None

        ai_editor._request_rewrite(context)
        wait_for_result()
        ai_editor._chat['id'] = 'b' * 32
        ai_editor._poll_rewrite(scene)
        assert scene.blendrelay_codex_prompt == DRAFT and ai_editor._rewrite_original(scene) is None

        ai_editor._request_rewrite(context)
        wait_for_result()
        scene.blendrelay_only_selected = True
        ai_editor._poll_rewrite(scene)
        assert scene.blendrelay_codex_prompt == DRAFT and ai_editor._rewrite_original(scene) is None

    assert focus.matrix_world == original_matrix and len(ai_editor.activity()) == expected_turns
    print('PASS draft optimization, restore, clearing, stale chat/image/scope rejection, no scene task')

    # The completed turn's target belongs to the resulting suggestion, even if
    # the current draft and Blender selection change while the agent works.
    ai_editor.add_activity('这里的情况，只检查。', 'user', scene_refs=(('OBJECT', focus.name, ''),))
    reply = '还没有核对石块和地面的接触。'
    ai_editor.add_activity(reply, 'final')
    ai_editor.add_activity('', 'end')
    scene.blendrelay_codex_prompt = ''
    choice = f'只检查「{focus.name}」和地面的接触情况。'
    with (
        patch.dict(ai_editor.STATE, handler=object()),
        patch.object(ai_editor.threading, 'Thread', side_effect=lambda *, target, **_: SimpleNamespace(start=target)),
        patch.object(setup_check, 'find_executable', return_value='/fixture/codex'),
        patch.object(prompt_rewrite, 'suggest_next', return_value=(choice,)) as suggest,
    ):
        scope = dict(only_selected=True, selected=['另一处已离开的选择'])
        ai_editor.schedule_followups(scene, reply, scope)
        suggest.assert_not_called()
        bridge_ui.set_reference_images(scene, ())
        scene.blendrelay_draft_scene_refs.clear()
        scope['selected'] = [focus.name]
        ai_editor.schedule_followups(scene, reply, scope)
        hints = suggest.call_args.kwargs['context']
        assert hints['latest_scene_references'] == [{'kind': 'OBJECT', 'name': focus.name}]
        assert hints['scene_scope']['selected_objects'] == (focus.name,)
        ai_editor._poll_followups(scene)
        assert ai_editor._visible_followups(scene) == (choice,)
        scene.blendrelay_only_selected = False
        assert not ai_editor._visible_followups(scene)
    print('PASS next-step uses the completed turn references and respects the captured selection')


if __name__ == '__main__':
    verify(Path(sys.argv[sys.argv.index('--') + 1]).resolve())
