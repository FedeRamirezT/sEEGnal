"""Read continuous ANT Neuro EEProbe CNT recordings through MNE/antio."""

import math
from pathlib import Path
import re
import struct

import mne


def _check_container(path):
    """Check RIFF/RF64 chunk bounds without reading compressed signal data."""

    with path.open('rb') as stream:
        headers = {}
        size = path.stat().st_size
        magic = stream.read(4)
        if magic not in (b'RIFF', b'RF64'):
            raise ValueError('expected ANT Neuro RIFF/RF64 CNT; Neuroscan CNT is unsupported')
        width = 4 if magic == b'RIFF' else 8
        length = stream.read(width)
        if len(length) != width or stream.read(4) != b'CNT ':
            raise ValueError('invalid ANT CNT container header')
        if int.from_bytes(length, 'little') + 4 + width != size:
            raise ValueError('CNT container size mismatch (truncated or trailing data)')

        def walk(end, depth=0):
            if depth > 8:
                raise ValueError('CNT chunk nesting is too deep')
            found = set()
            while stream.tell() < end:
                if end - stream.tell() < 4 + width:
                    raise ValueError('truncated CNT chunk header')
                label = stream.read(4)
                count = int.from_bytes(stream.read(width), 'little')
                stop = stream.tell() + count
                padded_stop = stop + count % 2
                if padded_stop > end:
                    raise ValueError('CNT chunk extends beyond its container')
                if label == b'LIST':
                    if count < 4:
                        raise ValueError('invalid CNT LIST chunk')
                    kind = stream.read(4)
                    children = walk(stop, depth + 1)
                    if kind == b'raw3' and not {b'chan', b'data', b'ep  '} <= children:
                        raise ValueError('CNT raw3 is missing chan, data or ep chunks')
                    found.add(kind)
                else:
                    found.add(label)
                    if depth == 0 and label in (b'eeph', b'info'):
                        if count > 1024 * 1024:
                            raise ValueError('CNT metadata chunk is too large')
                        headers[label] = stream.read(count).decode('latin-1')
                stream.seek(padded_stop)
            return found

        if not {b'eeph', b'raw3'} <= walk(size):
            raise ValueError('CNT is missing eeph or raw3 chunks')
        return headers


def _check_companions(path):
    """Reject unsupported or ambiguously named automatically discovered sidecars."""

    evt_event_count = None
    for companion in path.parent.iterdir():
        if companion.stem.casefold() != path.stem.casefold():
            continue
        suffix = companion.suffix.casefold()
<<<<<<< HEAD
        # TRG belongs to the older EEP workflow and is intentionally ignored.
        if suffix == '.trg':
            continue
        if suffix == '.seg':
            if companion.name != path.with_suffix('.seg').name:
                raise ValueError('SEG companion must have the exact CNT stem and lowercase .seg suffix')
            if not companion.is_file() or companion.resolve().parent != path.resolve().parent:
                raise ValueError('SEG companion must be a file inside the CNT directory')
            continue
        if suffix != '.evt':
=======
        if suffix not in ('.evt', '.seg', '.trg'):
>>>>>>> features/io-import-ANT-CNT
            continue
        if companion.name != path.with_suffix(suffix).name:
            raise ValueError(f'{suffix} companion must have the exact CNT stem and lowercase suffix')
        if not companion.is_file() or companion.resolve().parent != path.resolve().parent:
            raise ValueError('ANT companion must be a file inside the CNT directory')
        if suffix in ('.seg', '.trg'):
            continue
        with companion.open('rb') as stream:
            header = stream.read(24)
            if len(header) != 24:
                raise ValueError('truncated EVT header')
            version, compression, encryption = struct.unpack('<iii', header[12:])
            if version != 104 or compression or encryption:
                raise ValueError('only uncompressed, unencrypted EVT version 104 is validated')
            signature = b'\xff\xff\xff\xff\x17class dcEventsLibrary_c'
            if stream.read(len(signature)) != signature:
                raise ValueError('invalid EVT event-library header')
            name_length = stream.read(1)
            if not name_length or name_length[0] == 255:
                raise ValueError('invalid EVT library name')
            if len(stream.read(name_length[0])) != name_length[0]:
                raise ValueError('truncated EVT library name')
            count_bytes = stream.read(4)
            if len(count_bytes) != 4:
                raise ValueError('truncated EVT event count')
            event_count = int.from_bytes(count_bytes, 'little')
            if event_count > (companion.stat().st_size - stream.tell()) // 4:
                raise ValueError('truncated EVT event entries')
            evt_event_count = event_count
    return evt_event_count


def _read_triggers(path, sfreq, n_times):
    """Read and validate an EEProbe ASCII TRG file as MNE annotations."""
    trg = path.with_suffix('.trg')
    if not trg.exists():
        return None
    if trg.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('TRG exceeds the 16 MiB validation limit')
    try:
        lines = trg.read_text(encoding='ascii').splitlines()
    except UnicodeDecodeError as error:
        raise ValueError('TRG must be an ASCII text file') from error
    if not lines:
        raise ValueError('TRG is empty; expected interval and blocksize header')
    header = lines[0].split()
    if len(header) != 2:
        raise ValueError('TRG header must contain interval and blocksize')
    try:
        interval = float(header[0])
        blocksize = int(header[1])
    except ValueError as error:
        raise ValueError('invalid TRG interval or blocksize') from error
    if not math.isfinite(interval) or interval <= 0 or blocksize <= 0:
        raise ValueError('TRG interval and blocksize must be positive finite values')
    if not math.isclose(interval * sfreq, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError('TRG sampling interval does not match CNT sampling rate')

    onsets, durations, descriptions = [], [], []
    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f'TRG row {line_number} must contain time, offset and code')
        time_text, offset_text, code = fields
        try:
            onset, offset = float(time_text), int(offset_text)
        except ValueError as error:
            raise ValueError(f'invalid numeric value in TRG row {line_number}') from error
        if (not math.isfinite(onset) or onset < 0 or offset < 0
                or re.fullmatch(r'[A-Za-z0-9_]{1,8}', code) is None):
            raise ValueError(f'invalid time, offset or code in TRG row {line_number}')
        sample = round(onset * sfreq)
        if sample >= n_times:
            raise ValueError(f'TRG event in row {line_number} is outside CNT samples')
        onsets.append(sample / sfreq)
        durations.append(0.0)
        descriptions.append(code)
    return mne.Annotations(onsets, durations, descriptions)


def _read_segments(path, headers):
    """Validate SEG against CNT metadata before libeep opens external events.

    SEG lists N-1 segments; the first count is the remaining CNT sample count.
    Timestamps are Excel days plus fractional seconds. Output onsets and gaps
    are seconds relative to CNT acquisition start, not absolute subject dates.
    """
    seg = path.with_suffix('.seg')
    if not seg.exists():
        return None
    if seg.stat().st_size > 1024 * 1024:
        raise ValueError('SEG exceeds the 1 MiB validation limit')
    lines = seg.read_text(encoding='ascii').splitlines()
    if not lines or re.fullmatch(r'NumberSegments=\s*[1-9][0-9]*\s*', lines[0]) is None:
        raise ValueError('invalid SEG NumberSegments header')
    count = int(lines[0].split('=')[1])
    if len(lines) != count:
        raise ValueError('SEG must contain exactly NumberSegments - 1 rows')

    def field(chunk, name):
        match = re.search(r'\[' + name + r'\]\s*([^\[\r\n]+)', headers.get(chunk, ''))
        if match is None:
            raise ValueError(f'CNT is missing {name} required by SEG')
        return match[1].strip()

    def timestamp(day, fraction):
        day, fraction = float(day), float(fraction)
        if not (math.isfinite(day) and 27538 <= day <= 2958464
                and math.isfinite(fraction) and 0 <= fraction < 1):
            raise ValueError('invalid SEG/CNT timestamp')
        return day * 86400 - 2209161600 + fraction

    total = int(field(b'eeph', 'Samples'))
    sfreq = float(field(b'eeph', 'Sampling Rate'))
    if total <= 0 or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError('invalid CNT sample count or rate for SEG')
    start = timestamp(field(b'info', 'StartDate'), field(b'info', 'StartFraction'))
    starts, counts = [start], []
    for line in lines[1:]:
        values = line.split()
        if len(values) != 3 or re.fullmatch(r'[1-9][0-9]*', values[2]) is None:
            raise ValueError('SEG rows need date, fraction and positive integer sample count')
        starts.append(timestamp(*values[:2]))
        counts.append(int(values[2]))
    counts.insert(0, total - sum(counts))
    if counts[0] <= 0:
        raise ValueError('SEG sample counts leave no samples for the first segment')
    segments, offset = [], 0
    for index, (current, length) in enumerate(zip(starts, counts)):
        gap = 0 if index == 0 else current - starts[index - 1] - counts[index - 1] / sfreq
        # Allow sub-sample timestamp precision errors, never genuine overlaps.
        if index and (current <= starts[index - 1] or gap < -1 / sfreq):
            raise ValueError('SEG timestamps overlap or are not increasing')
        segments.append({
            'start_sample': offset, 'sample_count': length,
            'onset': offset / sfreq, 'duration': length / sfreq,
            'acquisition_onset': current - start, 'gap_before': max(0.0, gap),
        })
        offset += length
    return {'SamplingFrequency': sfreq, 'TimeUnits': 's',
            'SampleIndexBase': 0, 'TimeReference': 'CNT acquisition start',
            'Storage': 'Concatenated segments; pauses contain no stored samples',
            'Segments': segments}


def _read_segments(path, headers):
    """Validate SEG against CNT metadata and describe stored sample segments.

    SEG lists N-1 later segments. Their sample counts are listed explicitly;
    the first segment contains the remaining samples declared in the CNT.
    Timestamps are Excel days plus fractional seconds.
    """
    seg = path.with_suffix('.seg')
    if not seg.exists():
        return None
    if seg.stat().st_size > 1024 * 1024:
        raise ValueError('SEG exceeds the 1 MiB validation limit')
    try:
        lines = seg.read_text(encoding='ascii').splitlines()
    except UnicodeDecodeError as error:
        raise ValueError('SEG must be an ASCII text file') from error
    if not lines or re.fullmatch(r'NumberSegments=\s*[1-9][0-9]*\s*', lines[0]) is None:
        raise ValueError('invalid SEG NumberSegments header')
    count = int(lines[0].split('=')[1])
    if len(lines) != count:
        raise ValueError('SEG must contain exactly NumberSegments - 1 rows')

    def field(chunk, name):
        match = re.search(r'\[' + name + r'\]\s*([^\[\r\n]+)', headers.get(chunk, ''))
        if match is None:
            raise ValueError(f'CNT is missing {name} required by SEG')
        return match[1].strip()

    def timestamp(day, fraction):
        try:
            day, fraction = float(day), float(fraction)
        except ValueError as error:
            raise ValueError('invalid SEG/CNT timestamp') from error
        if not (math.isfinite(day) and 27538 <= day <= 2958464
                and math.isfinite(fraction) and 0 <= fraction < 1):
            raise ValueError('invalid SEG/CNT timestamp')
        return day * 86400 - 2209161600 + fraction

    try:
        total = int(field(b'eeph', 'Samples'))
        sfreq = float(field(b'eeph', 'Sampling Rate'))
    except ValueError as error:
        raise ValueError('invalid CNT sample count or rate for SEG') from error
    if total <= 0 or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError('invalid CNT sample count or rate for SEG')
    start = timestamp(field(b'info', 'StartDate'), field(b'info', 'StartFraction'))
    starts, counts = [start], []
    for line in lines[1:]:
        values = line.split()
        if len(values) != 3 or re.fullmatch(r'[1-9][0-9]*', values[2]) is None:
            raise ValueError('SEG rows need date, fraction and positive integer sample count')
        starts.append(timestamp(values[0], values[1]))
        counts.append(int(values[2]))
    counts.insert(0, total - sum(counts))
    if counts[0] <= 0:
        raise ValueError('SEG sample counts leave no samples for the first segment')

    segments, offset = [], 0
    for index, (current, length) in enumerate(zip(starts, counts)):
        gap = 0 if index == 0 else current - starts[index - 1] - counts[index - 1] / sfreq
        if index and (current <= starts[index - 1] or gap < -1 / sfreq):
            raise ValueError('SEG timestamps overlap or are not increasing')
        segments.append({
            'start_sample': offset,
            'sample_count': length,
            'onset': offset / sfreq,
            'duration': length / sfreq,
            'acquisition_onset': current - start,
            'gap_before': max(0.0, gap),
        })
        offset += length
    return {
        'SamplingFrequency': sfreq,
        'TimeUnits': 's',
        'SampleIndexBase': 0,
        'TimeReference': 'CNT acquisition start',
        'Storage': 'Concatenated segments; pauses contain no stored samples',
        'Segments': segments,
    }


def read_raw_ant(source_filepath, preload=True):
    """Read ANT CNT signal and native annotations, with auxiliary channel types.

    Parameters
    ----------
    source_filepath : str | pathlib.Path
<<<<<<< HEAD
        ANT RIFF/RF64 CNT file. Same-stem lowercase ``.evt`` and ``.seg``
        companions are optional. Same-stem ``.trg`` files are ignored.
=======
        ANT RIFF/RF64 CNT file. Same-stem lowercase ``.evt``, ``.seg`` and
        ``.trg`` companions are optional.
>>>>>>> features/io-import-ANT-CNT
    preload : bool
        Whether to load the signal into memory.

    Returns
    -------
    raw : mne.io.BaseRaw
        Calibrated signal in volts. EOG names, CLAV and EMG names follow the
        existing sEEGnal channel conventions; BIP channels remain miscellaneous.
        Native annotation descriptions and durations are retained. Impedance
        values are not yet exported. SEG boundaries become zero-duration
        BAD_ACQ_SKIP annotations; acquisition timing is kept in source metadata.
    """

    path = Path(source_filepath)
    headers = _check_container(path)
<<<<<<< HEAD
    _check_companions(path)
=======
    evt_event_count = _check_companions(path)
>>>>>>> features/io-import-ANT-CNT
    segments = _read_segments(path, headers)
    raw = mne.io.read_raw_ant(path, eog=r'.*EOG.*', preload=False)
    try:
        sfreq = raw.info['sfreq']
        if (
            not raw.ch_names or raw.n_times <= 0
            or not math.isfinite(sfreq) or sfreq <= 0
        ):
            raise ValueError('CNT must contain channels and samples at a positive sampling rate')
<<<<<<< HEAD
        if segments is not None:
            rows = segments['Segments']
            if (sum(row['sample_count'] for row in rows) != raw.n_times
                    or segments['SamplingFrequency'] != sfreq):
                raise ValueError('SEG/CNT metadata disagree with the ANT reader')
            raw._seegnal_source_bids_metadata = {
                'Manufacturer': 'ANT Neuro',
                'ANTNeuroSegments': segments,
            }
            # The ANT backend already maps EVT times onto stored samples using
            # SEG. Mark boundaries without shifting events or padding the data.
            for row in rows[1:]:
                raw.annotations.append(row['onset'], 0, 'BAD_ACQ_SKIP')
=======
        if path.with_suffix('.trg').exists():
            triggers = _read_triggers(path, sfreq, raw.n_times)
            # The ANT reader gives EVT precedence over TRG. If EVT is absent,
            # TRG is the selected external event source and replaces embedded
            # CNT annotations rather than being merged with them.
            if not evt_event_count:
                raw.set_annotations(triggers)
>>>>>>> features/io-import-ANT-CNT
        # Unknown units must not silently pass through MNE without conversion.
        units = raw._raw_extras[0]['orig_ch_units']
        if any(unit.lower() not in ('uv', 'µv') for unit in units):
            raise ValueError('only microvolt ANT channel units are currently supported')
        channel_types = {}
        for name in raw.ch_names:
            if 'CLAV' in name:
                channel_types[name] = 'ecg'
            if 'EMG' in name:
                channel_types[name] = 'emg'
        if channel_types:
            raw.set_channel_types(channel_types)
        # Prevent the BrainVision output format from misidentifying the device.
<<<<<<< HEAD
        raw._seegnal_source_bids_metadata = getattr(
            raw, '_seegnal_source_bids_metadata', {'Manufacturer': 'ANT Neuro'}
        )
=======
        raw._seegnal_source_bids_metadata = {'Manufacturer': 'ANT Neuro'}
        if segments is not None:
            rows = segments['Segments']
            if (sum(row['sample_count'] for row in rows) != raw.n_times
                    or segments['SamplingFrequency'] != sfreq):
                raise ValueError('SEG/CNT metadata disagree with the ANT reader')
            raw._seegnal_source_bids_metadata['ANTNeuroSegments'] = segments
            # libeep already maps EVT timestamps through SEG onto stored samples.
            # Add boundaries only; do not shift existing events or pad the signal.
            for row in rows[1:]:
                raw.annotations.append(row['onset'], 0, 'BAD_ACQ_SKIP')
>>>>>>> features/io-import-ANT-CNT
        if preload:
            raw.load_data()
        return raw
    except Exception:
        raw.close()
        raise


def validate_ant_file(source_path, source_root):
    """Return manifest errors after structural checks and a lazy reader probe."""

    try:
        source_path.resolve().relative_to(source_root.resolve())
        raw = read_raw_ant(source_path, preload=False)
        raw.close()
    except (OSError, ValueError, RuntimeError, ImportError, IndexError, KeyError) as error:
        return [f'cannot read ANT Neuro CNT {source_path.name!r}: {error}']
    return []
