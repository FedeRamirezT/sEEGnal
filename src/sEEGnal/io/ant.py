"""Read continuous ANT Neuro EEProbe CNT recordings through MNE/antio."""

import math
from pathlib import Path
import struct

import mne


def _check_container(path):
    """Check RIFF/RF64 chunk bounds without reading compressed signal data."""

    with path.open('rb') as stream:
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
                stream.seek(padded_stop)
            return found

        if not {b'eeph', b'raw3'} <= walk(size):
            raise ValueError('CNT is missing eeph or raw3 chunks')


def _check_companions(path):
    """Reject unsupported or ambiguously named automatically discovered sidecars."""

    for companion in path.parent.iterdir():
        if companion.stem.casefold() != path.stem.casefold():
            continue
        suffix = companion.suffix.casefold()
        if suffix in ('.seg', '.trg'):
            raise ValueError(f'{companion.name}: SEG/TRG companions are not yet supported')
        if suffix != '.evt':
            continue
        if companion.name != path.with_suffix('.evt').name:
            raise ValueError('EVT companion must have the exact CNT stem and lowercase .evt suffix')
        if not companion.is_file() or companion.resolve().parent != path.resolve().parent:
            raise ValueError('EVT companion must be a file inside the CNT directory')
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


def read_raw_ant(source_filepath, preload=True):
    """Read ANT CNT signal and native annotations, with auxiliary channel types.

    Parameters
    ----------
    source_filepath : str | pathlib.Path
        ANT RIFF/RF64 CNT file. A same-stem lowercase ``.evt`` is optional.
    preload : bool
        Whether to load the signal into memory.

    Returns
    -------
    raw : mne.io.BaseRaw
        Calibrated signal in volts. EOG names, CLAV and EMG names follow the
        existing sEEGnal channel conventions; BIP channels remain miscellaneous.
        Native annotation descriptions and durations are retained. Impedance
        values and segmented recordings are not supported by this initial adapter.
    """

    path = Path(source_filepath)
    _check_container(path)
    _check_companions(path)
    raw = mne.io.read_raw_ant(path, eog=r'.*EOG.*', preload=False)
    try:
        sfreq = raw.info['sfreq']
        if (
            not raw.ch_names or raw.n_times <= 0
            or not math.isfinite(sfreq) or sfreq <= 0
        ):
            raise ValueError('CNT must contain channels and samples at a positive sampling rate')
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
        raw._seegnal_source_bids_metadata = {'Manufacturer': 'ANT Neuro'}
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
