# Live test on two phones

An Android app in which two phones derive fingerprints from their own sensors and run real pairings, while an
attacker submits one fixed string to every session. It was written for a Poco F1 and a Pixel 8 Pro.

* **Walk:** BANDANA's 32-bit gait fingerprint, one session every 12 gait cycles (about 14 s).
* **Desk:** Miettinen et al.'s light fingerprint, one session every 2 h (120 s snapshots) and one every 5 min (5 s snapshots).
* **Drive:** records the sensors only. The Poco F1 has no barometer, so FastZIP's pressure fingerprint can be computed on the Pixel alone.

Each phone is attacked in its own sessions. It announces a session, with the positions of the 32 bits in use and the
times of its gait cycles, and runs the same protocol twice: with the other phone, which answers from its own sensors,
and with the attacker, which answers with the string in `core/gl/cs/context/Guesses.java`. The attacker
(`Attacker.java`) reads no sensor. It listens on the other phone, on a laptop (`java -cp core.jar:jars/bcprov.jar
gl.cs.context.Attacker`), or on the same phone if no other device is reachable. An attack counts as successful only if both sides then hold the same key.

## What is fixed before any live recording

* The gait guess, chosen by `select_guess.py` on the 15 walkers of the public RealWorld dataset with this app's own code:
  `01` repeated for 22 bits, then `10` for 26 bits. On a walker left out of the choice, it was accepted in 486 of 4,673 sessions
  (10.4%, and 7.0 to 14.0% by person).
* The light guess: 60 zeros, i.e. no change.
* The tolerances: 8 of 32 bits for gait and 6 of 60 for light, as in the paper.
* The rule for leaving out a window in which nobody walks: vertical acceleration with a standard deviation below 0.5 m/s2, or an
  autocorrelation below 0.3 at one gait cycle. It left out 52 windows of the public walks. Every other session counts.

## Differences from the published schemes

* The pairing protocol is ours. It follows the fuzzy PAKE of Dupont et al. (EUROCRYPT 2018) and accepts exactly the strings within the tolerance, so
  that the rates depend only on the fingerprint. It omits their one-time signature and is not meant for deployment.
* The phone under attack sends the times of its gait cycles, so that both phones cut their signals at the same instants. This
  helps the genuine pair. The attacker ignores them.
* Gravity is the acceleration below 0.3 Hz rather than the output of Madgwick's filter, as in `../schemes/bandana.py`.

## Build and test

```
sh build.sh BUILD_DIR                       # context-test.apk and core.jar; needs a JDK, curl and unzip, not the Android SDK
adb install BUILD_DIR/context-test.apk

python ../schemes/fetch.py CTX_DATA_DIR gait
python test/export_realworld.py CTX_DATA_DIR/gait REPLAY_DIR
javac -cp BUILD_DIR/core:BUILD_DIR/jars/bcprov.jar -d BUILD_DIR/test test/*.java
java -cp BUILD_DIR/test:BUILD_DIR/core:BUILD_DIR/jars/bcprov.jar gl.cs.context.Check REPLAY_DIR
sh test/replay_all.sh BUILD_DIR/test:BUILD_DIR/core:BUILD_DIR/jars/bcprov.jar REPLAY_DIR LOG_DIR
python select_guess.py LOG_DIR
```

| Test | What it shows |
|---|---|
| `test/Check.java` | The gait code gives the same cycles and bits as `../schemes/bandana.py` on all 105 public recordings, and two sides end with one key exactly when at most the tolerated number of bits differ |
| `test/Replay.java` | Two simulated phones walk with one person of the RealWorld dataset and pair over TCP |
| `test/app/` | The app itself on Robolectric's Android 10 and 16, with a public recording in place of the sensors (Robolectric 4.16.1, JUnit 4) |

None of these replaces a trial on the phones: sensor rates, recording with the screen off and discovery over Wi-Fi depend on the device.

## Analysis

```
python analyse.py RECORDING.zip ...         # needs numpy, scipy and pandas; writes live_sessions.csv
```

It gives the acceptance rates with intervals, compares every decision of the phones with the acceptance rule, and recomputes the
gait bits from the raw acceleration. With volunteers, it resamples whole people once there are ten.
