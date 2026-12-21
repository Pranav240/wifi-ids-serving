# Deviations and additions

Changes to `PLAN.md` after the tag `serving-plan-v1`, and runs that did not count.

**A1, addition (before any test score was read).** The new feature list contains `wlan.seq`, a packet counter, and the signal strength.
Almost every window is therefore unique, and "no exact copy" is easy to satisfy. `src/near_copies.py` counts test windows that equal a training window once
these two are ignored: 15,229 of 34,102 (44.7%). The plan's split and tests are unchanged. Accuracy is also reported without these near-copies.
