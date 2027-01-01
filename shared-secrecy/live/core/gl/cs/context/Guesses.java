package gl.cs.context;

/** Fixed before any live recording. Chosen by select_guess.py on the public recordings only; do not edit afterwards. */
final class Guesses {
    /** 12 gait cycles of 4 bits: the bits alternate, with one slip, after five and a half cycles */
    static final String GAIT = "010101010101010101010110101010101010101010101010";
    /** no change of light in any of the 60 snapshots */
    static final String LIGHT = "000000000000000000000000000000000000000000000000000000000000";

    private Guesses() {}
}
