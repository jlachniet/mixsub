import av
import numpy as np

# Number of samples sent to FFmpeg at a time when writing a file.
CHUNK_SAMPLES = 65536


class AudioError(Exception):
    pass


def read(path: str) -> tuple[np.ndarray, int]:
    """Read a mono 32-bit float WAV, returning its samples and sample rate."""
    # FFmpeg also reads RF64 files as "wav", so check the header directly.
    with open(path, "rb") as file:
        header = file.read(12)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise AudioError(f"{path} is not a RIFF WAV file")

    with av.open(path, format="wav") as container:
        streams = container.streams.audio
        if len(streams) == 0:
            raise AudioError(f"{path} has 0 audio streams")
        if len(streams) > 1:
            raise AudioError(f"{path} has more than 1 audio stream")

        codec = streams[0].codec_context
        if codec.name != "pcm_f32le":
            raise AudioError(f"{path} is not 32-bit float")
        if codec.channels == 0:
            raise AudioError(f"{path} has 0 channels")
        if codec.channels > 1:
            raise AudioError(f"{path} has more than 1 channel")

        sample_rate = codec.sample_rate
        frames = [frame.to_ndarray()[0] for frame in container.decode(streams[0])]

    if not frames:
        raise AudioError(f"{path} is 0 samples long")
    return np.concatenate(frames), sample_rate


def write(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """Write samples to a mono 32-bit float WAV."""
    with av.open(path, "w", format="wav") as container:
        stream = container.add_stream("pcm_f32le", rate=sample_rate, layout="mono")
        for start in range(0, len(samples), CHUNK_SAMPLES):
            chunk = samples[start : start + CHUNK_SAMPLES]
            frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="flt", layout="mono"
            )
            frame.sample_rate = sample_rate
            frame.pts = start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
