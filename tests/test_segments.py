from video_utils import find_segments

NO_HAND = float("nan")


def test_finds_one_sign():
  heights = [NO_HAND] * 20 + [0.5] * 40 + [NO_HAND] * 20

  assert len(find_segments(heights)) == 1


def test_short_gap_does_not_split_a_sign():
  heights = [NO_HAND] * 20 + [0.5] * 20 + [NO_HAND] * 5 + [0.5] * 20 + [NO_HAND] * 20

  assert len(find_segments(heights)) == 1


def test_long_gap_splits_two_signs():
  heights = [NO_HAND] * 20 + [0.5] * 20 + [NO_HAND] * 20 + [0.5] * 20 + [NO_HAND] * 20

  assert len(find_segments(heights)) == 2


def test_too_short_sign_is_ignored():
  heights = [NO_HAND] * 20 + [0.5] * 5 + [NO_HAND] * 20

  assert len(find_segments(heights)) == 0