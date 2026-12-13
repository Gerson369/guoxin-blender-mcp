from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import bpy
    from blendrelay_blender import ai_editor as chat, bridge_ui, scene_references
except ImportError:
    bpy = None


@unittest.skipIf(bpy is None, 'Blender Python API is not available')
class QueuedFollowups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene_type = bpy.types.Scene
        scene_type.blendrelay_codex_prompt = bpy.props.StringProperty(update=chat.draft_updated)
        scene_type.blendrelay_reference_image = bpy.props.StringProperty()
        scene_type.blendrelay_reference_images = bpy.props.StringProperty(default='[]')
        scene_type.blendrelay_only_selected = bpy.props.BoolProperty(default=False)
        scene_references.register()
        for name in ('blendrelay_codex_prompt', 'blendrelay_reference_image', 'blendrelay_reference_images',
                     'blendrelay_only_selected'):
            cls.addClassCleanup(delattr, scene_type, name)
        cls.addClassCleanup(scene_references.unregister)

    def setUp(self):
        self.context = bpy.context
        self.scene = self.context.scene
        self.workspace = 'a' * 32
        self.scene['blendrelay_workspace_id'] = self.workspace
        self.addCleanup(self.scene.pop, 'blendrelay_workspace_id')
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = folder / 'queued.png'
        self.image.write_bytes(b'queued image path fixture')
        self.other_image = folder / 'draft.png'
        self.other_image.write_bytes(b'other image path fixture')
        self.obj = bpy.data.objects.new('道路', None)
        self.scene.collection.objects.link(self.obj)
        self.addCleanup(bpy.data.objects.remove, self.obj, do_unlink=True)
        self.enterContext(patch.dict(chat._chat, key=self.workspace, id='queued-chat'))
        self.enterContext(patch.dict(chat.STATE, queued_followups=[], native=None, native_scene=None,
                                     rewrite_originals={}, rewrite_job=None))
        self.enterContext(patch.dict(chat.hud.HUD_STATE))
        self.enterContext(patch.dict(bridge_ui.STATE, active_agent_run_id='initial', agent_process=None,
                                     codex_process=None, stopping_run=None, pending_supplement=None,
                                     turn_references=['active.png']))
        self.enterContext(patch.object(bridge_ui, 'run_is_here', return_value=True))
        self.start = self.enterContext(patch.object(bridge_ui, 'start_agent'))
        self.addCleanup(chat.clear_submitted_draft, self.scene)

    def write_draft(self, text, image=None, reference=False):
        self.scene.blendrelay_codex_prompt = text
        bridge_ui.set_reference_images(self.scene, (image,) if image else ())
        self.scene.blendrelay_draft_scene_refs.clear()
        if reference:
            scene_references.attach(self.scene, (self.obj,))

    def finish(self, run_id, success=True):
        bridge_ui.STATE['active_agent_run_id'] = None
        return chat.finish_queued_followup(run_id, success)

    def test_queue_clears_composer_and_preserves_active_turn_images(self):
        self.write_draft('沿道路检查落差。', self.image, reference=True)
        snapshot = chat.draft_submission(self.scene)
        self.assertTrue(chat._queue_followup(self.context))
        self.assertEqual(chat.draft_submission(self.scene), dict(draft='', attachments=(), scene_refs=()))
        pending, = chat._queued_for(self.scene)
        self.assertEqual({key: pending[key] for key in snapshot}, snapshot)
        self.assertEqual(chat.queued_attachment_paths(), (str(self.image.resolve()),))
        self.assertEqual(bridge_ui.STATE['turn_references'], ['active.png'])

    def test_fifo_send_does_not_touch_a_newer_draft(self):
        for text in ('先检查道路。', '再核对桥头。'):
            self.write_draft(text, self.image)
            self.assertTrue(chat._queue_followup(self.context))
        self.write_draft('等我写完这条。', self.other_image, reference=True)
        live_draft = chat.draft_submission(self.scene)

        def launch(_context, *, submission):
            bridge_ui.STATE['active_agent_run_id'] = 'new-run'
            self.assertEqual(submission['attachments'], (str(self.image.resolve()),))
            self.assertEqual(chat.draft_submission(self.scene), live_draft)

        self.start.side_effect = launch
        self.assertTrue(self.finish('initial'))
        chat._poll_queued_followup(self.context)
        chat._poll_queued_followup(self.context)
        self.assertEqual(self.start.call_count, 1)
        self.assertEqual(self.start.call_args.kwargs['submission']['draft'], '先检查道路。')
        self.assertEqual(chat._queued_for(self.scene)[0]['run'], 'new-run')
        self.assertTrue(self.finish('new-run'))
        chat._poll_queued_followup(self.context)
        self.assertEqual(self.start.call_args.kwargs['submission']['draft'], '再核对桥头。')
        self.assertEqual(chat._queued_for(self.scene), [])
        self.assertEqual(chat.draft_submission(self.scene), live_draft)

    def test_stopped_or_failed_launch_keeps_the_supplement(self):
        self.write_draft('保留这条补充。', self.image, reference=True)
        original = chat.draft_submission(self.scene)
        chat._queue_followup(self.context)
        pending, = chat._queued_for(self.scene)
        self.assertTrue(self.finish('initial'))
        self.start.side_effect = RuntimeError('Fixture failed to start')
        chat._poll_queued_followup(self.context)
        chat._poll_queued_followup(self.context)
        self.start.assert_called_once()
        self.assertEqual(pending['status'], 'held')
        self.write_draft('我的新草稿。')
        self.assertFalse(chat._return_queued_followup(self.context, pending['id']))
        self.assertEqual(self.scene.blendrelay_codex_prompt, '我的新草稿。')
        chat.clear_submitted_draft(self.scene)
        self.assertTrue(chat._return_queued_followup(self.context, pending['id']))
        self.assertEqual(chat.draft_submission(self.scene), original)

    def test_immediate_send_adopts_older_queued_messages(self):
        self.write_draft('排在即时补充之后。')
        chat._queue_followup(self.context)
        chat.transfer_queued_followup('initial', 'replacement')
        self.assertFalse(self.finish('initial'))
        chat._poll_queued_followup(self.context)
        self.start.assert_not_called()
        self.assertFalse(self.finish('replacement', success=False))
        self.assertEqual(chat._queued_for(self.scene)[0]['status'], 'held')

    def test_owned_queue_is_hidden_in_another_chat_and_pauses_on_selection_change(self):
        self.scene.blendrelay_only_selected = True
        self.addCleanup(setattr, self.scene, 'blendrelay_only_selected', False)
        self.write_draft('帮我检查选中的物体。')
        self.obj.select_set(True)
        with patch.object(chat, '_selection_scope', return_value=((self.obj.name, ''),)):
            chat._queue_followup(self.context)
        self.assertTrue(self.finish('initial'))
        with patch.dict(chat._chat, id='different-chat'):
            chat._poll_queued_followup(self.context)
            self.assertFalse(chat._queued_for(self.scene))
        self.obj.select_set(False)
        chat._poll_queued_followup(self.context)
        self.start.assert_not_called()
        self.assertEqual(chat._queued_for(self.scene)[0]['status'], 'held')
