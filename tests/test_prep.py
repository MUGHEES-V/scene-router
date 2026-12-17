import numpy as np
import pytest

from scene import noise, room
from scene_router import prep


def test_prepare_gives_a_256_square_for_any_shape():
    for h, w in ((300, 400), (400, 300), (256, 256), (100, 90), (1080, 1920)):
        out = prep.prepare(room(h, w))
        assert out.shape == (256, 256, 3) and out.dtype == np.uint8


def test_centre_square_keeps_the_middle():
    img = np.zeros((200, 600, 3), np.uint8)
    img[:, 250:350] = 255                       # a white band in the middle
    out = prep.centre_square(img, 100)
    assert out[:, 30:70].mean() > 250 and out[:, :5].mean() < 5


def test_short_side_is_scaled_not_cropped_first():
    img = np.zeros((100, 400, 3), np.uint8)
    img[:, :, 0] = np.arange(400)[None, :] // 2        # a ramp along the long side
    out = prep.centre_square(img, 50)
    assert out.shape == (50, 50, 3)
    assert out[:, 0, 0].mean() < out[:, -1, 0].mean()


def test_jpeg_round_trip_changes_pixels_a_little():
    img = noise(256, 256)
    out = prep.jpeg_round_trip(img)
    assert out.shape == img.shape and 0 < np.abs(out.astype(int) - img).mean() < 80


def test_small_jpeg_photos_are_not_recompressed():
    img = noise(256, 256)
    assert np.array_equal(prep.prepare(img, already_small_jpeg=True), img)
    assert not np.array_equal(prep.prepare(img, already_small_jpeg=False), img)


def test_prepare_refuses_wrong_input():
    with pytest.raises(ValueError):
        prep.prepare(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        prep.prepare(np.zeros((10, 10, 3), np.float32))


def test_to_input_shape_and_normalisation():
    x = prep.to_input(np.full((256, 256, 3), 255, np.uint8))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, 0], (1 - prep.MEAN[0]) / prep.STD[0], atol=1e-5)
    assert np.allclose(x[0, 2], (1 - prep.MEAN[2]) / prep.STD[2], atol=1e-5)
