import numpy as np

from core.audio_pipeline import AudioPipeline


class TestAudioPipelineTriggerWindow:
    def test_trigger_window_keeps_small_preroll_and_post_trigger_audio(self):
        pipeline = AudioPipeline()
        pipeline._recent_chunks.extend(
            [
                (10.70, np.array([1.0], dtype=np.float32)),
                (10.82, np.array([2.0], dtype=np.float32)),
                (10.96, np.array([3.0], dtype=np.float32)),
                (11.02, np.array([4.0], dtype=np.float32)),
            ]
        )

        seeded = pipeline._capture_trigger_window(10.98)

        assert [float(chunk[0]) for chunk in seeded] == [3.0, 4.0]

    def test_trigger_window_returns_copies(self):
        pipeline = AudioPipeline()
        original = np.array([7.0], dtype=np.float32)
        pipeline._recent_chunks.append((5.0, original))

        seeded = pipeline._capture_trigger_window(5.0)
        seeded[0][0] = 99.0

        assert original[0] == 7.0
