"""Validate SEG timing and preserve discontinuities through BIDS and epoching."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import mne_bids
import numpy

from sEEGnal.io import ant
from sEEGnal.io.recordings import validate_recordings, RecordingsValidationError
from sEEGnal.standardize.standardize import standardize_eeg_file
from sEEGnal.preprocess.artifact_detection import _read_acquisition_artifacts
from tests.test_ant_input import container, mock_raw


class TestAntSegments(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'recording.cnt'
        self.path.write_bytes(container())
        self.seg = self.path.with_suffix('.seg')
        self.headers = {
            b'eeph': '[Samples]\n100\n[Sampling Rate]\n100\n',
            b'info': '[StartDate]\n45000\n[StartFraction]\n0\n',
        }
        self.seg.write_text('NumberSegments=2\n45000.000023148146 0 50\n')

    def test_segment_count_offsets_and_wall_clock_gaps(self):
        meta = ant._read_segments(self.path, self.headers)
        self.assertEqual([r['start_sample'] for r in meta['Segments']], [0, 50])
        self.assertEqual([r['sample_count'] for r in meta['Segments']], [50, 50])
        second = meta['Segments'][1]
        self.assertAlmostEqual(second['acquisition_onset'], 2, places=5)
        self.assertAlmostEqual(second['gap_before'], 1.5, places=5)
        self.assertEqual(second['onset'], 0.5)

    def test_invalid_seg_rejected(self):
        cases = [
            '', 'NumberSegments=0\n', 'NumberSegments=2\n',
            'NumberSegments=1\n45000 0 1\n',
            'NumberSegments=2\nNaN 0 50\n',
            'NumberSegments=2\n45000 inf 50\n',
            'NumberSegments=2\n45000 0 -1\n',
            'NumberSegments=2\n45000 0 1.5\n',
            'NumberSegments=2\n45000 0.9 100\n',
            'NumberSegments=2\n45000 0.1 50\n',
            'NumberSegments=3\n45000 0.9 30\n45000 0.8 30\n',
        ]
        for content in cases:
            with self.subTest(content=content):
                self.seg.write_text(content)
                with self.assertRaises(ValueError):
                    ant._read_segments(self.path, self.headers)

    def test_missing_and_single_segment(self):
        self.seg.unlink()
        self.assertIsNone(ant._read_segments(self.path, self.headers))
        self.seg.write_text('NumberSegments=1\n')
        rows = ant._read_segments(self.path, self.headers)['Segments']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['sample_count'], 100)

    def test_invalid_seg_fails_manifest_before_native_read(self):
        manifest = self.root / 'recordings.tsv'
        manifest.write_text('file\tsubject\tsession\ttask\trun\nrecording.cnt\t01\t01\trest\t1\n')
        config = {'path': {'data_root': str(self.root), 'sourcedata': str(self.root), 'recordings': str(manifest)}}
        self.seg.write_text('NumberSegments=2\n')
        with patch.object(ant, '_check_container', return_value=self.headers):
            with patch.object(mne.io, 'read_raw_ant') as reader:
                with self.assertRaisesRegex(RecordingsValidationError, 'SEG'):
                    validate_recordings(config)
                reader.assert_not_called()

    def test_boundaries_bids_provenance_and_epoch_rejection(self):
        raw = mock_raw()
        raw.set_meas_date(datetime(2023, 3, 15, tzinfo=timezone.utc))
        raw.set_annotations(mne.Annotations([0.25, 0.75], [0, 0], ['first', 'second']))
        config = {
            'path': {'sourcedata': str(self.root)},
            'global': {'channels_to_include': 'eeg', 'channels_to_exclude': [], 'line_freq': 50},
            'preprocess': {'standardization': {'format': 'BrainVision', 'overwrite': 0}},
        }
        bids = mne_bids.BIDSPath(subject='01', session='01', task='rest', run='01', datatype='eeg', suffix='eeg', extension='.vhdr', root=self.root / 'bids')
        with patch.object(ant, '_check_container', return_value=self.headers):
            with patch.object(mne.io, 'read_raw_ant', side_effect=lambda *a, **k: raw.copy()):
                adapted = ant.read_raw_ant(self.path)
                standardize_eeg_file(config, self.path.name, bids)
        self.assertEqual(list(adapted.annotations.description), ['first', 'BAD_ACQ_SKIP', 'second'])
        numpy.testing.assert_allclose(adapted.annotations.onset, [0.25, 0.5, 0.75])
        loaded = mne_bids.read_raw_bids(bids, verbose=False)
        numpy.testing.assert_allclose(loaded.annotations.onset, adapted.annotations.onset)
        numpy.testing.assert_array_equal(loaded.annotations.description, adapted.annotations.description)
        metadata = json.loads(bids.copy().update(extension='.json').fpath.read_text())
        self.assertEqual(metadata['ANTNeuroSegments']['Segments'][1]['start_sample'], 50)
        self.assertAlmostEqual(metadata['ANTNeuroSegments']['Segments'][1]['gap_before'], 1.5, places=5)
        acquisition = _read_acquisition_artifacts(bids)
        self.assertEqual(list(acquisition.description), ['BAD_ACQ_SKIP'])
        self.assertEqual(list(acquisition.duration), [0])
        # Windows [0,.39] and [.6,.99] stay within segments; [.3,.69] crosses.
        epochs = mne.Epochs(loaded, numpy.array([[0, 0, 1], [30, 0, 1], [60, 0, 1]]),
                            tmin=0, tmax=0.39, baseline=None, preload=True,
                            reject_by_annotation=True, verbose=False)
        self.assertEqual(list(epochs.selection), [0, 2])
        self.assertIn('BAD_ACQ_SKIP', epochs.drop_log[1])
