import av
import numpy as np

# Number of samples sent to FFmpeg at a time when writing a file.
CHUNK_SAMPLES = 65536


class AudioError(Exception):
    pass


def read(path: str) -> tuple[np.ndarray, int]:
    """Read a mono or stereo 32-bit float WAV.

    Returns an array of shape (samples, channels), and the sample rate.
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
        if codec.channels > 2:
            raise AudioError(f"{path} has more than 2 channels")

        sample_rate = codec.sample_rate
        # The samples of each channel are interleaved.
        frames = [
            frame.to_ndarray().reshape(-1, codec.channels)
            for frame in container.decode(streams[0])
        ]

    if not frames:
        raise AudioError(f"{path} is 0 samples long")
    return np.concatenate(frames), sample_rate


def write(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """Write an array of shape (samples, channels) to a 32-bit float WAV."""
    layout = "mono" if samples.shape[1] == 1 else "stereo"
    with av.open(path, "w", format="wav") as container:
        stream = container.add_stream("pcm_f32le", rate=sample_rate, layout=layout)
        for start in range(0, len(samples), CHUNK_SAMPLES):
            chunk = samples[start : start + CHUNK_SAMPLES]
            frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="flt", layout=layout
            )
            frame.sample_rate = sample_rate
            frame.pts = start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
