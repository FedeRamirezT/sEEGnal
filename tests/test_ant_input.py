"""ANT validation, channel typing and optional private-recording acceptance."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import mne
import mne_bids
import numpy

from sEEGnal.io import ant
from sEEGnal.io.read_source_files import read_source_files
from sEEGnal.io.recordings import RecordingsValidationError, validate_recordings
from sEEGnal.standardize.standardize import standardize_eeg_file


def container(width=8):
    """Create structural chunks only; the native reader must be mocked."""
    def chunk(label, data):
        return label + len(data).to_bytes(width, 'little') + data + bytes(len(data) % 2)
    children = b''.join(chunk(label, b'') for label in (b'chan', b'data', b'ep  '))
    body = b'CNT ' + chunk(b'LIST', b'raw3' + children) + chunk(b'eeph', b'header')
    return (b'RF64' if width == 8 else b'RIFF') + len(body).to_bytes(width, 'little') + body


def mock_raw():
    names = ['Cz', 'VEOGL', 'CLAV', 'EMG1', 'BIP1']
    info = mne.create_info(names, 100, ['eeg', 'eog', 'eeg', 'eeg', 'misc'])
    raw = mne.io.RawArray(numpy.zeros((5, 100)), info, verbose=False)
    raw._raw_extras[0]['orig_ch_units'] = ['uv'] * 5
    raw.set_annotations(mne.Annotations([0.5], [0], ['impedance']))
    return raw


class TestAntInput(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'test.CNT'
        self.path.write_bytes(container())
        self.manifest = self.root / 'recordings.tsv'
        self.manifest.write_text('file\tsubject\tsession\ttask\trun\ntest.CNT\t01\t01\trest\t1\n')
        self.config = {'path': {'data_root': str(self.root), 'sourcedata': str(self.root), 'recordings': str(self.manifest)}}

    def test_riff_and_rf64_bounds(self):
        for width in (4, 8):
            self.path.write_bytes(container(width))
            ant._check_container(self.path)
        for content in (b'Neuroscan', container()[:-1], container() + b'extra'):
            self.path.write_bytes(content)
            with self.assertRaises(ValueError):
                ant._check_container(self.path)

    def test_inner_chunk_overrun_is_rejected(self):
        data = bytearray(container())
        data[20:28] = (10000).to_bytes(8, 'little')
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'beyond'):
            ant._check_container(self.path)

    def test_invalid_evt_rejected_before_native_reader(self):
        evt = self.path.with_suffix('.evt')
        evt.write_bytes(b'bad')
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant') as reader:
            with self.assertRaises(ValueError):
                ant.read_raw_ant(self.path)
            reader.assert_not_called()
<<<<<<< HEAD
=======

    def test_trg_annotations_are_read_and_preserve_codes(self):
        self.path.with_suffix('.trg').write_text(
            '0.01 264\n0.000 900 01\n0.990 900 A_2\n'
        )
        raw = mock_raw()
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            returned = ant.read_raw_ant(self.path)
        self.assertIs(returned, raw)
        self.assertEqual(list(raw.annotations.description), ['01', 'A_2'])
        self.assertEqual(list(raw.annotations.onset), [0.0, 0.99])

    def test_trg_is_not_merged_with_native_annotations_when_evt_exists(self):
        signature = b'\xff\xff\xff\xff\x17class dcEventsLibrary_c'
        self.path.with_suffix('.evt').write_bytes(
            bytes(12) + struct.pack('<iii', 104, 0, 0) + signature + b'\x00'
            + struct.pack('<i', 1) + bytes(4)
        )
        self.path.with_suffix('.trg').write_text('0.01 264\n0.5 900 TRIGGER\n')
        raw = mock_raw()
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            ant.read_raw_ant(self.path)
        self.assertEqual(list(raw.annotations.description), ['impedance'])

    def test_trg_is_used_when_evt_contains_no_events(self):
        signature = b'\xff\xff\xff\xff\x17class dcEventsLibrary_c'
        self.path.with_suffix('.evt').write_bytes(
            bytes(12) + struct.pack('<iii', 104, 0, 0) + signature + b'\x00' + bytes(4)
        )
        self.path.with_suffix('.trg').write_text('0.01 264\n0.5 900 TRIGGER\n')
        raw = mock_raw()
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            ant.read_raw_ant(self.path)
        self.assertEqual(list(raw.annotations.description), ['TRIGGER'])

    def test_invalid_trg_rows_and_header_are_rejected(self):
        invalid = [
            '', 'interval 264\n', '0.01 0\n', '0.02 264\n0.5 1 X\n',
            '0.01 264\nNaN 1 X\n', '0.01 264\n1.0 1 X\n',
            '0.01 264\n0.5 -1 X\n', '0.01 264\n0.5 1 TOO_LONG_9\n',
            '0.01 264\n0.5 1\n',
        ]
        for content in invalid:
            with self.subTest(content=content):
                self.path.with_suffix('.trg').write_text(content)
                with self.assertRaises(ValueError):
                    ant._read_triggers(self.path, 100, 100)
>>>>>>> features/io-import-ANT-CNT

    def test_uppercase_dispatch_types_and_annotations(self):
        raw = mock_raw()
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw) as reader:
            returned = read_source_files(self.path, preload=False)
        reader.assert_called_once_with(self.path, eog=r'.*EOG.*', preload=False)
        self.assertIs(returned, raw)
        self.assertEqual(raw.get_channel_types(), ['eeg', 'eog', 'ecg', 'emg', 'misc'])
        self.assertEqual(list(raw.annotations.description), ['impedance'])
        self.assertEqual(raw.annotations.duration[0], 0)

    def test_evt_header_and_portable_filename_validation(self):
        evt = self.path.with_suffix('.evt')
        signature = b'\xff\xff\xff\xff\x17class dcEventsLibrary_c'
        for version, compression, encryption in ((103, 0, 0), (104, 1, 0), (104, 0, 1)):
            evt.write_bytes(bytes(12) + struct.pack('<iii', version, compression, encryption) + signature)
            with self.assertRaisesRegex(ValueError, 'version 104'):
                ant._check_companions(self.path)
        evt.write_bytes(bytes(12) + struct.pack('<iii', 104, 0, 0) + signature + b'\x00' + bytes(4))
        ant._check_companions(self.path)
        # An uppercase EVT can be silently missed on case-sensitive platforms.
        upper = self.path.with_suffix('.EVT')
        evt.rename(upper)
        with self.assertRaisesRegex(ValueError, 'lowercase'):
            ant._check_companions(self.path)

    def test_preload_is_forwarded_after_validation(self):
        raw = mock_raw()
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            with patch.object(raw, 'load_data', return_value=raw) as load:
                ant.read_raw_ant(self.path, preload=True)
                load.assert_called_once_with()

    def test_invalid_sampling_rate_is_rejected(self):
        raw = mock_raw()
        with raw.info._unlock():
            raw.info['sfreq'] = float('nan')
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            with self.assertRaisesRegex(ValueError, 'sampling rate'):
                ant.read_raw_ant(self.path)

    def test_manifest_accepts_cnt_without_evt(self):
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=mock_raw()):
            rows = validate_recordings(self.config)
        self.assertEqual(rows[0]['file'], 'test.CNT')

    def test_manifest_aggregates_reader_failure(self):
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', side_effect=RuntimeError('invalid signal header')):
            with self.assertRaisesRegex(RecordingsValidationError, 'row 2:.*invalid signal header'):
                validate_recordings(self.config)
        self.assertFalse((self.root / 'sub-01').exists())

    def test_unknown_units_fail(self):
        raw = mock_raw()
        raw._raw_extras[0]['orig_ch_units'][0] = 'unknown'
        with patch('sEEGnal.io.ant.mne.io.read_raw_ant', return_value=raw):
            with self.assertRaisesRegex(ValueError, 'microvolt'):
                ant.read_raw_ant(self.path)


@unittest.skipUnless(os.environ.get('SEEGNAL_ANT_TEST_FILE'), 'optional local ANT acceptance file')
class TestAntRealRecording(unittest.TestCase):
    def test_manifest_to_bids_roundtrip(self):
        source = Path(os.environ['SEEGNAL_ANT_TEST_FILE']).resolve()
        def digest(path):
            with path.open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').digest()
        sources = [source]
        if source.with_suffix('.evt').exists():
            sources.append(source.with_suffix('.evt'))
        if source.with_suffix('.seg').exists():
            sources.append(source.with_suffix('.seg'))
        before = [digest(path) for path in sources]
        raw = read_source_files(source, preload=False)
        self.assertEqual(Counter(raw.get_channel_types()), {'eeg': 126, 'eog': 1, 'ecg': 1, 'emg': 2})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'recordings.tsv'
            manifest.write_text('file\tsubject\tsession\ttask\trun\n' + source.name + '\t01\t01\trest\t1\n')
            config = {
                'path': {'data_root': str(root), 'sourcedata': str(source.parent), 'recordings': str(manifest)},
                'global': {'channels_to_include': 'eeg', 'channels_to_exclude': ['M1', 'M2'], 'line_freq': 50},
                'preprocess': {'standardization': {'format': 'BrainVision', 'overwrite': 0}},
            }
            recording = validate_recordings(config)[0]
            standardize_eeg_file(config, source.name, recording['bids_path'])
            loaded = mne_bids.read_raw_bids(recording['bids_path'], verbose=False)
            raw.pick('eeg').drop_channels(['M1', 'M2'])
            self.assertEqual(loaded.ch_names, raw.ch_names)
            self.assertEqual(len(loaded.ch_names), 124)
            self.assertEqual(loaded.n_times, raw.n_times)
            self.assertEqual(loaded.info['sfreq'], raw.info['sfreq'])
            # Compare the entire recording in bounded windows.
            for start in range(0, raw.n_times, 40000):
                stop = min(start + 40000, raw.n_times)
                numpy.testing.assert_allclose(loaded.get_data(start=start, stop=stop), raw.get_data(start=start, stop=stop), rtol=2e-7, atol=1e-11)
            numpy.testing.assert_allclose(loaded.annotations.onset, raw.annotations.onset, atol=1/raw.info['sfreq'])
            numpy.testing.assert_array_equal(loaded.annotations.description, raw.annotations.description)
            numpy.testing.assert_array_equal(loaded.annotations.duration, raw.annotations.duration)
            metadata = json.loads(recording['bids_path'].copy().update(extension='.json').fpath.read_text())
            self.assertEqual(metadata['Manufacturer'], 'ANT Neuro')
            if source.with_suffix('.seg').exists():
                segments = metadata['ANTNeuroSegments']['Segments']
                self.assertEqual(sum(s['sample_count'] for s in segments), raw.n_times)
                expected = [s['onset'] for s in segments[1:]]
                actual = loaded.annotations.onset[loaded.annotations.description == 'BAD_ACQ_SKIP']
                numpy.testing.assert_allclose(actual, expected, atol=1/raw.info['sfreq'])
            self.assertEqual(loaded.info['subject_info']['his_id'], 'sub-01')
        self.assertEqual(before, [digest(path) for path in sources])
