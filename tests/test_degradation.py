import numpy as np
import pytest

from src.degradation import GROUPS, LEVELS, MAX_GT_COVER, cover_fractions, degrade

BOTTLE = (120, 20, 200, 340)
DEFECTS = [(140, 20, 180, 50), (122, 100, 198, 108), (125, 160, 195, 230)]


def picture():
    return np.random.default_rng(0).integers(40, 200, (360, 320, 3), dtype=np.uint8)


@pytest.mark.parametrize("group,kind", [(g, k) for g, (_, kinds) in GROUPS.items() for k in kinds])
@pytest.mark.parametrize("level", LEVELS)
def test_degradation_keeps_geometry_labels_visible_and_is_reproducible(group, kind, level):
    image = picture()
    before = image.copy()
    out, info = degrade(image, group, kind, level, 7, BOTTLE, DEFECTS)
    again, _ = degrade(image, group, kind, level, 7, BOTTLE, DEFECTS)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.array_equal(image, before) and np.array_equal(out, again)
    assert not np.array_equal(out, image)
    assert info["max_defect_cover"] <= MAX_GT_COVER


def test_local_marks_leave_far_background_unchanged():
    image = picture()
    for group in ("coloring", "drawing"):
        for kind in GROUPS[group][1]:
            out, _ = degrade(image, group, kind, 3, 1, BOTTLE)
            assert np.array_equal(out[:, :40], image[:, :40])


def test_cover_and_invalid_arguments():
    mask = np.zeros((10, 10), bool)
    mask[:5] = True
    assert cover_fractions(mask, [(0, 0, 10, 10), (0, 5, 10, 10)]) == [.5, 0.]
    with pytest.raises(ValueError):
        degrade(picture(), "lighting", "tape", 1, 0, BOTTLE)
