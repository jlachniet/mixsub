import struct

import numpy as np
import pytest

from mixsub import audio
from mixsub.cli import main


def wav_bytes(
    samples=(0.5,), *, format_tag=3, bits=32, channels=1, rate=44100, mask=None
):
    if format_tag == 1 and bits in (16, 24, 32):
        integers = np.asarray(np.multiply(samples, 2 ** (bits - 1)), dtype="<i4")
        # Keep the low bytes of each sample.
        data = integers.reshape(-1, 1).view(np.uint8)[:, : bits // 8].tobytes()
    else:
        data = np.asarray(samples, dtype="<f8" if bits == 64 else "<f4").tobytes()
    block = channels * bits // 8
    fmt = struct.pack("<HHIIHH", format_tag, channels, rate, rate * block, block, bits)
    if mask is not None:
        # Change the format to WAVE_FORMAT_EXTENSIBLE, which has a channel mask.
        guid = struct.pack("<H", format_tag) + bytes.fromhex(
            "000000001000800000aa00389b71"
        )
        fmt = struct.pack("<H", 0xFFFE) + fmt[2:]
        fmt += struct.pack("<HHI", 22, bits, mask) + guid
    return riff_bytes((b"fmt ", fmt), (b"data", data))


def riff_bytes(*chunks):
    body = b"WAVE" + b"".join(
        name + struct.pack("<I", len(data)) + data for name, data in chunks
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def rf64_bytes(wav):
    # Change a WAV to RF64, which has the actual sizes in a ds64 chunk.
    data_start = wav.index(b"data") + 8
    sizes = struct.pack("<QQQI", len(wav) + 28, len(wav) - data_start, 0, 0)
    return (
        b"RF64\xff\xff\xff\xffWAVEds64"
        + struct.pack("<I", len(sizes))
        + sizes
        + wav[12 : data_start - 4]
        + b"\xff\xff\xff\xff"
        + wav[data_start:]
    )


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run(mix, element, output="out.wav"):
        (tmp_path / "mix.wav").write_bytes(mix)
        (tmp_path / "element.wav").write_bytes(element)
        monkeypatch.setattr("sys.argv", ["mixsub", "mix.wav", "element.wav", output])
        main()

    return run


def assert_fails(run, mix, element, message, **kwargs):
    with pytest.raises(SystemExit) as error:
        run(mix, element, **kwargs)
    # Python prints a string exit code to stderr and exits with code 1.
    assert error.value.code == message


@pytest.mark.parametrize(
    ("mix_channels", "element_channels"),
    [(1, 1), (2, 1), (2, 2), (3, 3), (6, 6), (8, 8)],
)
def test_subtracts_exactly(run, mix_channels, element_channels):
    # Longer than one chunk, with results beyond +/-1.0.
    rng = np.random.default_rng(0)
    mix = rng.uniform(-2, 2, (150_001, mix_channels)).astype(np.float32)
    element = rng.uniform(-2, 2, (150_001, element_channels)).astype(np.float32)

    run(
        wav_bytes(mix, channels=mix_channels, rate=48000),
        wav_bytes(element, channels=element_channels, rate=48000),
    )

    samples, rate, _ = audio.read("out.wav")
    assert rate == 48000
    assert samples.dtype == np.float64
    assert samples.shape == (150_001, mix_channels)
    np.testing.assert_array_equal(samples, mix - element)


def test_mono_mix_with_identical_element_channels(run):
    run(wav_bytes([0.75, 0.5]), wav_bytes([0.25, 0.25, 0.5, 0.5], channels=2))
    np.testing.assert_array_equal(audio.read("out.wav")[0], [[0.5], [0.0]])


@pytest.mark.parametrize("bits", [16, 24, 32])
@pytest.mark.parametrize("mask", [None, 0x4])
def test_reads_integer_samples(tmp_path, bits, mask):
    step = 2.0 ** (1 - bits)
    expected = [-1, -0.5, -step, 0, step, 0.5, 1 - step]
    path = tmp_path / "in.wav"
    path.write_bytes(wav_bytes(expected, format_tag=1, bits=bits, mask=mask))
    samples, _, _ = audio.read(str(path))
    assert samples.dtype == np.float64
    np.testing.assert_array_equal(samples[:, 0], expected)


def test_reads_64_bit_float_samples(tmp_path):
    # These can't be represented exactly in 32-bit float.
    expected = [0.1, -1.7, 1 + 2**-52]
    path = tmp_path / "in.wav"
    path.write_bytes(wav_bytes(expected, bits=64))
    samples, _, _ = audio.read(str(path))
    np.testing.assert_array_equal(samples[:, 0], expected)


def test_mixed_sample_formats(run):
    run(
        wav_bytes([0.75, -1], format_tag=1, bits=24),
        wav_bytes([0.25, 0.5], format_tag=1, bits=16),
    )
    np.testing.assert_array_equal(audio.read("out.wav")[0], [[0.5], [-1.5]])


@pytest.mark.parametrize(
    ("format_tag", "bits"), [(1, 16), (1, 24), (1, 32), (3, 32), (3, 64)]
)
def test_rf64_input(run, tmp_path, format_tag, bits):
    mix = wav_bytes([0.75, 0.5], format_tag=format_tag, bits=bits)
    run(rf64_bytes(mix), wav_bytes([0.25, 0.5]))
    np.testing.assert_array_equal(audio.read("out.wav")[0], [[0.5], [0.0]])
    # The output is small enough to be a normal WAV.
    assert (tmp_path / "out.wav").read_bytes()[:4] == b"RIFF"


@pytest.mark.parametrize(
    ("mix_mask", "element_mask", "layout"),
    [
        (0x3F, 0x60F, "5.1"),
        (0x60F, 0x3F, "5.1(side)"),
        (0x3F, None, "5.1"),
        (None, 0x3F, "6 channels"),
    ],
)
def test_uses_layout_of_mix(run, mix_mask, element_mask, layout):
    run(
        wav_bytes([0.75] * 6, channels=6, mask=mix_mask),
        wav_bytes([0.25] * 6, channels=6, mask=element_mask),
    )
    samples, _, out_layout = audio.read("out.wav")
    np.testing.assert_array_equal(samples, [[0.5] * 6])
    assert out_layout.name == layout


@pytest.mark.parametrize(
    ("mix_channels", "element_channels", "counts"),
    [
        (1, 2, "1 channel, 2 channels"),
        (1, 6, "1 channel, 6 channels"),
        (2, 6, "2 channels, 6 channels"),
        (6, 1, "6 channels, 1 channel"),
        (6, 2, "6 channels, 2 channels"),
        (6, 8, "6 channels, 8 channels"),
    ],
)
def test_rejects_different_channel_counts(
    run, tmp_path, mix_channels, element_channels, counts
):
    assert_fails(
        run,
        wav_bytes(np.arange(mix_channels), channels=mix_channels),
        wav_bytes(np.arange(element_channels), channels=element_channels),
        f"mix.wav and element.wav have different numbers of channels ({counts})",
    )
    assert not (tmp_path / "out.wav").exists()


def test_ignores_metadata(run):
    plain = wav_bytes([0.75, 0.5])
    info = b"INFOINAM" + struct.pack("<I", 4) + b"abc\0"
    body = plain[8:] + b"LIST" + struct.pack("<I", len(info)) + info
    run(b"RIFF" + struct.pack("<I", len(body)) + body, wav_bytes([0.25, 0.5]))
    np.testing.assert_array_equal(audio.read("out.wav")[0], [[0.5], [0.0]])


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (b"", "is not a WAV file"),
        (b"RIFX" + wav_bytes()[4:], "is not a WAV file"),
        (b"RIFF\0\0\0\0AVI ", "is not a WAV file"),
        (wav_bytes(format_tag=1, bits=8), "has an unsupported sample format (pcm_u8)"),
        (wav_bytes(channels=0), "has 0 channels"),
        (wav_bytes([]), "is 0 samples long"),
    ],
)
def test_rejects_invalid_input(run, tmp_path, bad, message):
    assert_fails(run, bad, wav_bytes(), f"mix.wav {message}")
    assert_fails(run, wav_bytes(), bad, f"element.wav {message}")
    assert not (tmp_path / "out.wav").exists()


def test_rejects_different_sample_rates(run, tmp_path):
    assert_fails(
        run,
        wav_bytes(rate=44100),
        wav_bytes(rate=48000),
        "mix.wav and element.wav have different sample rates (44100 Hz, 48000 Hz)",
    )
    assert not (tmp_path / "out.wav").exists()


def test_rejects_different_lengths(run, tmp_path):
    assert_fails(
        run,
        wav_bytes([0.5]),
        wav_bytes([0.5, 0.5]),
        "mix.wav and element.wav are different lengths (1 sample, 2 samples)",
    )
    assert not (tmp_path / "out.wav").exists()


@pytest.mark.parametrize("output", ["out", "out.flac", "out.wavas", "outwav"])
def test_rejects_wrong_output_extension(run, tmp_path, output):
    message = f"{output} does not end with .wav"
    assert_fails(run, wav_bytes(), wav_bytes(), message, output=output)
    assert not (tmp_path / output).exists()


def test_accepts_uppercase_output_extension(run):
    run(wav_bytes([0.75]), wav_bytes([0.25]), output="OUT.WAV")
    np.testing.assert_array_equal(audio.read("OUT.WAV")[0], [[0.5]])


def test_keeps_existing_output(run, tmp_path):
    (tmp_path / "out.wav").write_bytes(b"keep")
    assert_fails(run, wav_bytes(), wav_bytes(), "out.wav already exists")
    assert (tmp_path / "out.wav").read_bytes() == b"keep"


def test_missing_input(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["mixsub", "a.wav", "b.wav", "out.wav"])
    with pytest.raises(SystemExit) as error:
        main()
    assert "a.wav" in error.value.code
    assert not (tmp_path / "out.wav").exists()
