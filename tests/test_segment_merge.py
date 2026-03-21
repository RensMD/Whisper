"""Test segment merge buffer."""
import numpy as np
import pytest
from core.audio_pipeline import SegmentMergeBuffer


class TestSegmentMerge:
    def test_single_segment_emitted_on_flush(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        audio = np.zeros(16000, dtype=np.float32)  # 1 second
        buf.add_segment(audio)
        merged = buf.flush()
        assert len(merged) == 1
        assert len(merged[0]) == 16000

    def test_close_segments_merged(self):
        """Two segments 0.5s apart should merge into one."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        seg1 = np.ones(16000, dtype=np.float32)  # 1s
        seg2 = np.ones(8000, dtype=np.float32) * 2  # 0.5s
        buf.add_segment(seg1)
        buf.add_gap(0.5)  # 0.5s gap
        buf.add_segment(seg2)
        merged = buf.flush()
        assert len(merged) == 1
        assert len(merged[0]) == 16000 + 8000 + 8000  # seg1 + silence + seg2

    def test_long_gap_splits_segments(self):
        """Two segments 3s apart should stay separate."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        seg1 = np.ones(16000, dtype=np.float32)
        seg2 = np.ones(16000, dtype=np.float32)
        buf.add_segment(seg1)
        buf.add_gap(3.0)  # 3s gap > 2s threshold
        buf.add_segment(seg2)
        merged = buf.flush()
        assert len(merged) == 2

    def test_multiple_close_segments_merge(self):
        """Three segments with short gaps all merge."""
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        for i in range(3):
            buf.add_segment(np.ones(16000, dtype=np.float32))
            if i < 2:
                buf.add_gap(0.8)
        merged = buf.flush()
        assert len(merged) == 1

    def test_empty_flush(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        merged = buf.flush()
        assert merged == []

    def test_reset_clears_buffer(self):
        buf = SegmentMergeBuffer(merge_threshold_sec=2.0, sample_rate=16000)
        buf.add_segment(np.ones(16000, dtype=np.float32))
        buf.reset()
        assert buf.flush() == []
