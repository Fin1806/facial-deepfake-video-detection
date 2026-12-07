import unittest

from deepfake.manifests import parse_test_line, recording_keys
from deepfake.sampling import sample_indices


class ProtocolTests(unittest.TestCase):
    def test_official_list_label_polarity(self):
        self.assertEqual(parse_test_line('1 Celeb-real/id9_0000.mp4')[1], 0)
        self.assertEqual(parse_test_line('0 Celeb-synthesis/id9_id2_0000.mp4')[1], 1)
        with self.assertRaises(ValueError):
            parse_test_line('1 Celeb-synthesis/id9_id2_0000.mp4')

    def test_celeb_triplet_links_only_target_recording(self):
        keys = recording_keys('Celeb-synthesis/id9_id2_0000.mp4')
        self.assertIn('celeb:id9_0000', keys)
        self.assertEqual(keys, ('celeb:id9_0000',))

    def test_uniform_frame_selection(self):
        self.assertEqual(sample_indices(5), list(range(5)))
        self.assertEqual(sample_indices(0), [])
        indices = sample_indices(100)
        self.assertEqual(len(set(indices)), 32)
        self.assertEqual((indices[0], indices[-1]), (0, 99))
