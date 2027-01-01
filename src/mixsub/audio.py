import av
import numpy as np

# Number of samples sent to FFmpeg at a time when writing a file.
CHUNK_SAMPLES = 65536


class AudioError(Exception):
    pass


def read(path: str) -> tuple[np.ndarray, int, av.AudioLayout]:
    """Read a 32-bit float WAV.

    Returns a 64-bit float array of shape (samples, channels), the sample
    rate, and the channel layout.
    """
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

        sample_rate = codec.sample_rate
        layout = codec.layout
        # The samples of each channel are interleaved.
        frames = [
            frame.to_ndarray().reshape(-1, codec.channels)
            for frame in container.decode(streams[0])
        ]

    if not frames:
        raise AudioError(f"{path} is 0 samples long")
    # Process in 64-bit so that rounding errors don't build up across steps.
    return np.concatenate(frames, dtype=np.float64), sample_rate, layout


def write(
    path: str, samples: np.ndarray, sample_rate: int, layout: av.AudioLayout
) -> None:
    """Write an array of shape (samples, channels) to a 32-bit float WAV."""
    with av.open(path, "w", format="wav") as container:
        stream = container.add_stream("pcm_f32le", rate=sample_rate, layout=layout)
        for start in range(0, len(samples), CHUNK_SAMPLES):
            chunk = samples[start : start + CHUNK_SAMPLES].astype(np.float32)
            frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="flt", layout=layout
            )
            frame.sample_rate = sample_rate
            frame.pts = start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
