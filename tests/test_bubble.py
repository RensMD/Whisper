from ui.bubble import mode_palette


def test_mode_palette_returns_expected_active_colors():
    assert mode_palette("normal")[0] == (225, 75, 120)
    assert mode_palette("correction")[0] == (236, 146, 78)
    assert mode_palette("redictate")[0] == (241, 213, 82)


def test_unknown_mode_falls_back_to_normal_palette():
    assert mode_palette("unknown") == mode_palette("normal")
