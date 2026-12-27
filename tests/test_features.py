import numpy as np

from features import hand_to_vector, resample

BODY = (np.array([0.5, 0.8]), 0.3)  # middle of the shoulders, shoulder width


def make_hand():
  # 21 random points, always the same because the seed is fixed
  return np.random.default_rng(0).random((21, 3))


def test_shape_does_not_depend_on_place_and_size():
  hand = make_hand()
  moved_and_bigger = hand * 2 + 0.1

  shape = hand_to_vector(hand, BODY)[:63]
  new_shape = hand_to_vector(moved_and_bigger, BODY)[:63]

  assert np.allclose(shape, new_shape)


def test_position_changes_when_the_hand_moves():
  hand = make_hand()
  moved = hand + np.array([0.3, 0, 0])

  position = hand_to_vector(hand, BODY)[63:]
  new_position = hand_to_vector(moved, BODY)[63:]

  assert np.allclose(new_position - position, [1, 0])


def test_missing_hand_gives_zeros():
  vector = hand_to_vector(None, BODY)

  assert vector.shape == (65,)
  assert np.all(vector == 0)


def test_resample_gives_30_frames():
  long_sign = np.zeros((47, 191))
  short_sign = np.zeros((12, 191))

  assert resample(long_sign).shape == (30, 191)
  assert resample(short_sign).shape == (30, 191)