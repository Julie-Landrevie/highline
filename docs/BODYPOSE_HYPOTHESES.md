# Body Pose hypotheses — pre-registered

Written on 16 October 2026, before any run of `highline` on the Body Pose data in full mode.
Status: **exploratory**. Only 2 matches (1925299 and 1996435) have Body Pose data; no conclusion is expected, the aim is to show what could be tested with more matches.

## Definitions
- Trunk orientation: angle of the shoulder vector (25 frames/s, attached to the 10 Hz tracking by `T = pose_frame*2//5`), oriented by the running direction.
- "Turned towards own goal" (`a_turned`): defender of the defending team, close to the ball (< 10 m), trunk oriented towards their own goal.
- "Facing play" (`b_forward`): attacker close to the ball, trunk oriented towards the opponent's goal.

## Hypotheses
- **H1**: more defenders close to the ball turned towards their own goal ⇒ more opponent shots within 15 s.
- **H2**: more attackers close to the ball facing play ⇒ more opponent shots within 15 s.

## Power
With 46 opponent shots and 15 team shots over 2 matches, the minimal detectable effect (MDE = 2.8 × standard error) is 1.0 to 2.2 on the log odds-ratio scale: only very large effects would be visible. A null result therefore refutes nothing. About 10 matches would be needed for opponent shots (H1, H2).

## Reading rule
The result is reported with its interval and its power, labelled "exploratory", whatever its direction.


## Addendum of 20 October 2026 (post hoc, does not change the hypotheses)
- Hypotheses H1 and H2, their definition and their reading rule are unchanged; the registered quality threshold remains **20 cm** (p90 error of the shoulders).
- `highline/pose.py` now displays the share of nearby players with a valid pose and a **post hoc sensitivity analysis** (10, 20, 30 cm). It is not an initial hypothesis and is not used to choose a threshold.
- Three measures are kept separate: the pose (observed, with its error), the trunk orientation (interpreted: perpendicular to the shoulder line, **not a gaze**) and the identity (pose player = tracking player by `player_id`). A player without a valid pose is excluded, never imputed.
- The distance "to own goal" now starts from the **goal line** (not from the goalkeeper's median position, which was off by 9 to 18 m), which changes the whole set of retained moments, hence the sample sizes of H1 and H2; the tests are rerun as they were on the new definition.
