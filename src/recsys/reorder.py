"""Reordering: diversity by a cap on videos per category in the final feed."""

from collections import Counter


def cap_per_category(ranked: list, category: dict, k: int = 10, cap: int = 3) -> list:
    """Walk down the ranked list, skipping a video once its category already has `cap` in the feed.

    If the list runs out before k videos (too few categories), the skipped videos fill the rest in
    their ranked order, so the feed is never shorter than it would be without the cap.
    """
    feed, n = [], Counter()
    for v in ranked:
        if n[category[v]] < cap:
            feed.append(v)
            n[category[v]] += 1
            if len(feed) == k:
                return feed
    return feed + [v for v in ranked if v not in feed][: k - len(feed)]
