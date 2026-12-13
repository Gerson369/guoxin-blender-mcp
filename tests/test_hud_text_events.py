from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from blendrelay_blender import viewport_hud as hud
except ImportError:
    hud = None


@unittest.skipIf(hud is None, 'Blender Python API is not available')
class HudTextEvents(unittest.TestCase):
    def setUp(self):
        self.saved = dict(hud.HUD_STATE)
        hud.HUD_STATE.update(prompt_editors={}, typing=False, text_drag=None, text_region=None, text_window=None)
        self.context = SimpleNamespace(scene=SimpleNamespace(blendrelay_codex_prompt='abcdef'),
                                       window_manager=SimpleNamespace(clipboard=''))
        self.bounds = {'prompt': (0, 0, 100, 70), 'prompt_clear': (85, 48, 14, 16),
                       'prompt_editor': dict(x=0, top=50, width=40, visible=3,
                                             bottom=5, size=13, line_height=16, region=1)}
        self.measure = patch.object(hud, '_prompt_measure', side_effect=lambda text, size: len(text))
        self.measure.start()

    def tearDown(self):
        self.measure.stop()
        hud.HUD_STATE.clear()
        hud.HUD_STATE.update(self.saved)

    def event(self, kind, x=2, y=55, value='PRESS', ctrl=False, shift=False, text='', region=1, oskey=False,
              **callbacks):
        event = SimpleNamespace(type=kind, value=value, ctrl=ctrl, shift=shift,
                                alt=False, oskey=oskey, unicode=text, ascii=text)
        return hud._handle_prompt_event(self.context, event, self.bounds, x, y, region, **callbacks)

    def focus(self):
        self.event('LEFTMOUSE')
        self.event('LEFTMOUSE', value='RELEASE')

    def test_click_arrow_and_type_edits_at_clicked_position(self):
        self.focus()
        self.event('RIGHT_ARROW')
        self.event('X', text='X')
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'abcXdef')

    def test_drag_select_copy_cut_paste_and_undo(self):
        self.event('LEFTMOUSE', x=1)
        self.event('MOUSEMOVE', x=4, value='NOTHING')
        self.event('LEFTMOUSE', value='RELEASE')
        self.event('C', ctrl=True)
        self.assertEqual(self.context.window_manager.clipboard, 'bcd')
        self.event('X', ctrl=True)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'aef')
        self.context.window_manager.clipboard = '  hi\r\nthere '
        self.event('V', ctrl=True)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'a  hi\nthere ef')
        self.event('Z', ctrl=True)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'aef')

    def test_command_copy_preserves_chinese_multiline_draft_outside_field(self):
        text = '地是布被顶起来的，\n看看旁边的河岸。'
        self.context.scene.blendrelay_codex_prompt = text
        self.focus()
        self.event('A', oskey=True)
        self.event('C', x=120, oskey=True)
        self.assertEqual(self.context.window_manager.clipboard, text)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, text)

    def test_select_all_can_focus_the_draft_from_its_context_menu(self):
        text = '第一行 🙂\n第二行草稿。'
        self.context.scene.blendrelay_codex_prompt = text
        self.context.window = SimpleNamespace(as_pointer=lambda: 42)
        hud.select_draft_text(self.context, 1)
        self.assertEqual(hud._prompt_editor(self.context.scene, 1).selection, (0, len(text)))
        self.assertEqual(hud.HUD_STATE['text_window'], 42)
        self.assertEqual(hud.HUD_STATE['text_region'], 1)
        self.assertEqual(self.context.window_manager.clipboard, '')
        self.event('X', x=120, ctrl=True)
        self.assertEqual(self.context.window_manager.clipboard, text)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, '')

    def test_other_window_does_not_intercept_copy(self):
        self.context.window = SimpleNamespace(as_pointer=lambda: 10)
        self.focus()
        self.event('A', oskey=True)
        self.context.window = SimpleNamespace(as_pointer=lambda: 20)
        self.assertIsNone(self.event('C', oskey=True))
        self.assertEqual(self.context.window_manager.clipboard, '')

    def test_other_editor_render_keeps_current_selection(self):
        self.focus()
        self.event('A', oskey=True)
        another_scene = SimpleNamespace(blendrelay_codex_prompt='其他草稿')
        hud._prompt_editor(another_scene, 2)
        self.event('C', oskey=True)
        self.assertEqual(self.context.window_manager.clipboard, 'abcdef')

    def test_chat_shortcut_uses_chat_submit_and_does_not_overwrite_tab(self):
        self.focus()
        with patch.object(hud, '_submit_agent_prompt') as default:
            submitted = []
            self.event('RET', oskey=True, on_submit=submitted.append)
            self.assertEqual(submitted, [self.context])
            default.assert_not_called()

        def use_suggestion():
            self.context.scene.blendrelay_codex_prompt = '检查选中的模型'
            return True

        self.event('TAB', on_tab=use_suggestion)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, '检查选中的模型')

    def test_enter_inserts_newline_ctrl_enter_submits(self):
        self.focus()
        self.event('RET')
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'ab\ncdef')
        with patch.object(hud, '_submit_agent_prompt') as submit:
            self.event('RET', ctrl=True)
            submit.assert_called_once_with(self.context)

    def test_click_outside_releases_focus_and_passes_to_hud(self):
        self.focus()
        self.assertIsNone(self.event('LEFTMOUSE', x=110))
        self.assertFalse(hud.HUD_STATE['typing'])

    def test_clear_is_undoable_and_keeps_editor_focus(self):
        self.focus()
        self.event('LEFTMOUSE', x=90)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, '')
        self.event('Z', ctrl=True)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'abcdef')

    def test_wheel_scrolls_without_changing_text(self):
        text = '\n'.join(str(i) for i in range(20))
        self.context.scene.blendrelay_codex_prompt = text
        self.event('WHEELUPMOUSE')
        self.assertEqual(hud._prompt_editor(self.context.scene, 1).scroll, 14)
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, text)

    def test_keyboard_in_other_viewport_does_not_edit_focused_prompt(self):
        self.focus()
        self.assertIsNone(self.event('X', text='X', region=2))
        self.assertEqual(self.context.scene.blendrelay_codex_prompt, 'abcdef')


if __name__ == '__main__':
    unittest.main()


@unittest.skipIf(hud is None, 'Blender Python API is not available')
class HudHeightLayout(unittest.TestCase):
    def test_height_changes_without_scaling_text_or_width(self):
        for adaptive in (True, False):
            small = hud._hud_layout_metrics(1600, 900, 780, 1, adaptive, 90)
            large = hud._hud_layout_metrics(1600, 900, 780, 1, adaptive, 320)
            self.assertGreater(large['height'], small['height'])
            self.assertEqual(large['scale'], small['scale'])
            self.assertEqual(large['width'], small['width'])

    def test_height_fits_short_viewport(self):
        metrics = hud._hud_layout_metrics(900, 200, 780, 1, True, 900)
        self.assertLessEqual(metrics['height'], 176)

    def test_minimum_height_keeps_a_prompt_line(self):
        metrics = hud._hud_layout_metrics(1600, 900, 780, 1, False, 0)
        self.assertEqual(metrics['height'], 90)
