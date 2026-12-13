from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import bpy
    from blendrelay_blender import ai_editor as chat, bridge_ui
except ImportError:
    bpy = None


@unittest.skipIf(bpy is None, 'Blender Python API is not available')
class FollowupActions(unittest.TestCase):
    choices = ('先检查桥头高度。', '核对土路与石桥的接缝。', '补拍两个角度。')

    @classmethod
    def setUpClass(cls):
        bpy.types.Scene.blendrelay_codex_prompt = bpy.props.StringProperty()
        bpy.utils.register_class(bridge_ui.BR_OT_SendToAgent)
        bpy.utils.register_class(chat.BR_OT_UseFollowup)
        cls.addClassCleanup(delattr, bpy.types.Scene, 'blendrelay_codex_prompt')
        cls.addClassCleanup(bpy.utils.unregister_class, bridge_ui.BR_OT_SendToAgent)
        cls.addClassCleanup(bpy.utils.unregister_class, chat.BR_OT_UseFollowup)

    def setUp(self):
        self.context = bpy.context
        self.scene = self.context.scene
        self.scene.blendrelay_codex_prompt = ''
        self.addCleanup(setattr, self.scene, 'blendrelay_codex_prompt', '')
        self.enterContext(patch.dict(chat.STATE, dict(
            bounds={}, followups=(chat._followup_scope(self.scene), self.choices),
            native=None, native_scene=None, native_owner=None, lightbox=None,
            pressed=None, scroll_drag=None, queued_followups=[], rewrite_job=None,
            rewrite_originals={},
        )))
        self.enterContext(patch.dict(bridge_ui.STATE, agent_process=None, codex_process=None))
        self.enterContext(patch.dict(chat.hud.HUD_STATE))
        self.start = self.enterContext(patch.object(bridge_ui, 'start_agent'))
        self.detach = self.enterContext(patch.object(bridge_ui, 'detach_sent_references'))
        self.enterContext(patch.object(chat, '_box'))
        self.enterContext(patch.object(chat, '_text'))
        self.enterContext(patch.object(chat, '_measure', side_effect=lambda text, size: len(text) * size))
        self.enterContext(patch.object(chat.hud, '_draw_text_centered'))
        self.area = self.context.window.screen.areas[0]
        self.region = next(region for region in self.area.regions if region.type == 'WINDOW')

    def draw(self, room):
        region = self.region
        geometry = chat._composer_geometry(
            self.context.window, self.area, region, chat._canvas_width(self.area, region), chat._ui_scale())
        bounds = dict(click={}, clip=set(), geometry=geometry)
        chat._draw_followups(bounds, self.scene, 10, 670, 20, 1, room)
        chat.STATE['bounds'][region.as_pointer()] = bounds
        return bounds['click']

    def click(self, rect):
        x = rect[0] + rect[2] / 2
        y = rect[1] + rect[3] / 2
        for value in ('PRESS', 'RELEASE'):
            event = SimpleNamespace(type='LEFTMOUSE', value=value)
            self.assertEqual(chat.handle_event(self.context, event, self.area, self.region, x, y),
                             {'RUNNING_MODAL'})

    def test_inline_cards_send_the_clicked_suggestion(self):
        for index, choice in enumerate(self.choices):
            with self.subTest(index=index):
                self.start.reset_mock()
                cards = self.draw(room=360)
                self.start.side_effect = lambda context: self.assertEqual(context.scene.blendrelay_codex_prompt, choice)
                self.click(cards[f'followup:{index}'])
                self.start.assert_called_once()
                self.assertEqual(self.scene.blendrelay_codex_prompt, '')
        self.detach.assert_called_with(self.scene)

    def test_collapsed_menu_sends_one_choice(self):
        self.assertEqual(set(self.draw(room=40)), {'followup_menu'})
        actions = []

        def button(operator, **_):
            properties = SimpleNamespace()
            actions.append((operator, properties))
            return properties

        layout = SimpleNamespace(operator=button, separator=lambda: None, label=lambda **_: None)
        fake_context = SimpleNamespace(
            window=self.context.window, scene=self.scene, temp_override=lambda **_: nullcontext(),
            window_manager=SimpleNamespace(popup_menu=lambda draw: draw(SimpleNamespace(layout=layout), self.context)),
        )
        chat._activate(fake_context, self.area, self.region, 'followup_menu')
        self.assertEqual([properties.suggestion for _, properties in actions], list(self.choices))
        self.start.assert_not_called()
        operator, properties = actions[1]
        self.assertEqual(operator, chat.BR_OT_UseFollowup.bl_idname)
        self.start.side_effect = lambda context: self.assertEqual(context.scene.blendrelay_codex_prompt, self.choices[1])
        self.assertEqual(bpy.ops.blendrelay.use_followup(suggestion=properties.suggestion), {'FINISHED'})
        self.start.assert_called_once()
        self.assertEqual(self.scene.blendrelay_codex_prompt, '')

    def test_tab_only_accepts_into_the_draft(self):
        event = SimpleNamespace(type='TAB', value='PRESS', shift=False, ctrl=False, alt=False,
                                oskey=False, mouse_x=self.area.x + 5, mouse_y=self.area.y + 5)
        with patch.object(chat, 'ai_areas', return_value=(self.area,)):
            self.assertTrue(chat.handle_header_event(self.context, event))
        self.assertEqual(self.scene.blendrelay_codex_prompt, self.choices[0])
        self.start.assert_not_called()

    def test_stale_click_keeps_existing_draft(self):
        rect = self.draw(room=360)['followup:0']
        self.scene.blendrelay_codex_prompt = '我自己输入的草稿。'
        self.click(rect)
        self.assertEqual(self.scene.blendrelay_codex_prompt, '我自己输入的草稿。')
        self.start.assert_not_called()

    def test_stale_suggestion_cannot_send_while_another_task_is_running(self):
        rect = self.draw(room=360)['followup:0']
        with patch.dict(bridge_ui.STATE, agent_process=object()):
            self.click(rect)
        self.assertEqual(self.scene.blendrelay_codex_prompt, '')
        self.start.assert_not_called()

    def test_stale_suggestion_keeps_newly_attached_image(self):
        rect = self.draw(room=360)['followup:0']
        with patch.object(bridge_ui, 'reference_images', return_value=['new-reference.png']):
            self.click(rect)
        self.assertEqual(self.scene.blendrelay_codex_prompt, '')
        self.start.assert_not_called()
        self.detach.assert_not_called()

    def test_followup_click_rechecks_selected_only_scope(self):
        with patch.object(chat, '_selection_scope', return_value=(('Old Road', ''),)):
            chat.STATE['followups'] = chat._followup_scope(self.scene), self.choices
            rect = self.draw(room=360)['followup:0']
        with patch.object(chat, '_selection_scope', return_value=(('Another Road', ''),)):
            self.click(rect)
        self.assertEqual(self.scene.blendrelay_codex_prompt, '')
        self.start.assert_not_called()

    def test_native_draft_sync_precedes_suggestion_dispatch(self):
        rect = self.draw(room=360)['followup:0']
        typed = '窗口里刚刚输入的内容。'
        composer = SimpleNamespace(marked=lambda: False,
                                   sync=lambda scene: setattr(scene, 'blendrelay_codex_prompt', typed))
        with patch.dict(chat.STATE, native=composer, native_scene=self.scene):
            self.click(rect)
        self.assertEqual(self.scene.blendrelay_codex_prompt, typed)
        self.start.assert_not_called()

    def test_suggestion_cannot_send_in_another_scene(self):
        other = bpy.data.scenes.new('Other scene for follow-up test')
        self.addCleanup(bpy.data.scenes.remove, other)
        with self.context.temp_override(scene=other):
            self.assertEqual(bpy.ops.blendrelay.use_followup(suggestion=self.choices[0]), {'CANCELLED'})
        self.assertEqual(other.blendrelay_codex_prompt, '')
        self.start.assert_not_called()

    def test_failed_send_keeps_suggestion_as_a_draft(self):
        rect = self.draw(room=360)['followup:0']
        self.start.side_effect = RuntimeError('Fixture agent could not start')
        self.click(rect)
        self.start.assert_called_once()
        self.detach.assert_not_called()
        self.assertEqual(self.scene.blendrelay_codex_prompt, self.choices[0])
