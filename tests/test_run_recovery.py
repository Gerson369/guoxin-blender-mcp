import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from blendrelay_blender import run_recovery


class RunRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='blendrelay-recovery-')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.project = self.folder / '试用场景.blend'
        self.workspace_id = '0' * 32
        self.journal = run_recovery.Journal(self.folder, self.project, self.workspace_id)
        self.task = dict(prompt='调整桥头和地面的衔接。', agent='CODEX', model='gpt-6.2-sol',
                         chat_id='1' * 32, session_id='thread-123', checkpoint='2' * 32,
                         task_mode='EDIT', context={'target': '桥头'},
                         images=['/test/reference.png'], object_refs=[('OBJECT', '石桥', '')])

    def begin(self, journal=None):
        lease = (journal or self.journal).begin(**self.task)
        self.assertIsNotNone(lease)
        self.addCleanup(lease.release)
        return lease

    def claim(self, journal=None):
        lease = (journal or self.journal).claim()
        self.assertIsNotNone(lease)
        self.addCleanup(lease.release)
        return lease

    def test_resume_keeps_full_turn_and_latest_provider_session(self):
        first = self.begin()
        self.assertTrue(first.update(session_id='thread-456', verification_pass=True))
        turn_id = first.record['turn_id']
        first.release()
        second = self.claim()
        self.assertEqual(second.record, {**self.task, 'session_id': 'thread-456',
                                         'object_refs': [['OBJECT', '石桥', '']],
                                         'verification_pass': True, 'turn_id': turn_id})
        second.release()
        third = self.claim()
        self.assertEqual(third.record['turn_id'], turn_id)

    def test_explicit_stop_and_late_reader_cannot_recreate_record(self):
        active = self.begin()
        self.assertIsNone(self.journal.claim())
        self.assertIsNone(self.journal.begin(**self.task))
        active.clear()
        self.assertFalse(active.update(session_id='late-provider-event'))
        self.assertIsNone(self.journal.claim())

    def test_project_and_scene_identity_are_both_required(self):
        active = self.begin()
        active.release()
        other_file = run_recovery.Journal(self.folder, self.folder / '另存.blend', self.workspace_id)
        other_scene = run_recovery.Journal(self.folder, self.project, 'f' * 32)
        self.assertIsNone(other_file.claim())
        self.assertIsNone(other_scene.claim())
        # Even a misplaced journal belongs to the identity written inside it.
        other_file.path.write_bytes(self.journal.path.read_bytes())
        self.assertIsNone(other_file.claim())
        self.claim()
        with self.assertRaises(ValueError):
            run_recovery.Journal(self.folder, '', self.workspace_id)

    def test_corrupt_or_unknown_journal_is_ignored_and_can_be_replaced(self):
        old = self.begin()
        old.release()
        self.journal.path.write_text('{broken', encoding='utf-8')
        self.assertIsNone(self.journal.claim())
        fresh = self.begin()
        self.assertNotEqual(fresh.record['turn_id'], old.record['turn_id'])
        fresh.release()
        invalid = json.loads(self.journal.path.read_text(encoding='utf-8'))
        invalid['record']['agent'] = 'WRONG'
        self.journal.path.write_text(json.dumps(invalid), encoding='utf-8')
        self.assertIsNone(self.journal.claim())

    def test_failed_update_leaves_the_previous_record(self):
        lease = self.begin()
        with self.assertRaises(TypeError):
            lease.update(context={'not_json': object()})
        with self.assertRaises(ValueError):
            lease.update(turn_id='3' * 32)
        lease.release()
        reread = self.claim()
        self.assertEqual(reread.record['context'], self.task['context'])

    def test_save_as_preserves_identity_of_turn_and_updates_project(self):
        old = self.begin()
        new = run_recovery.Journal(self.folder, self.folder / '另存.blend', self.workspace_id)
        moved = old.move_to(new)
        self.assertIsNotNone(moved)
        self.addCleanup(moved.release)
        self.assertEqual(moved.record, old.record)
        self.assertIsNone(self.journal.claim())
        self.assertIsNone(new.claim())
        moved.release()
        self.assertEqual(self.claim(new).record['turn_id'], old.record['turn_id'])

    def test_save_as_does_not_replace_another_pending_turn(self):
        old = self.begin()
        target = run_recovery.Journal(self.folder, self.folder / '另存.blend', self.workspace_id)
        existing = self.begin(target)
        existing.release()
        self.assertIsNone(old.move_to(target))
        self.assertEqual(self.claim(target).record, existing.record)

    def test_os_releases_a_crashed_blender_process_claim(self):
        writer = self.begin()
        writer.release()
        script = (
            'import sys\n'
            'from blendrelay_blender.run_recovery import Journal\n'
            'lease = Journal(*sys.argv[1:]).claim()\n'
            'print("locked" if lease else "missing", flush=True)\n'
            'sys.stdin.read()\n'
        )
        with subprocess.Popen([sys.executable, '-c', script, str(self.folder),
                               str(self.project), self.workspace_id],
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline(), 'locked\n')
                self.assertIsNone(self.journal.claim())
            finally:
                child.kill()
                child.wait(timeout=5)
        self.assertEqual(self.claim().record['turn_id'], writer.record['turn_id'])


if __name__ == '__main__':
    unittest.main()
