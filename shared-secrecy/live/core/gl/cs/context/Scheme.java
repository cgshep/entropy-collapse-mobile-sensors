package gl.cs.context;

import java.util.Arrays;

/** The fingerprints that the phones pair with, and the one string that the attacker submits for each. */
public enum Scheme {
    GAIT(Gait.BITS, Gait.KEEP, Gait.TOLERANCE, Guesses.GAIT, 0),
    LIGHT_120S(Light.BITS, Light.BITS, Light.TOLERANCE, Guesses.LIGHT, 120),
    LIGHT_5S(Light.BITS, Light.BITS, Light.TOLERANCE, Guesses.LIGHT, 5);

    public final int length, keep, tolerance;
    public final long snapshot;                                    // ns, light only
    private final String guess;

    Scheme(int length, int keep, int tolerance, String guess, int seconds) {
        this.length = length;
        this.keep = keep;
        this.tolerance = tolerance;
        this.snapshot = seconds * 1_000_000_000L;
        this.guess = guess;
    }

    public String guess() {
        return guess;
    }

    static byte[] bits(String s) {
        byte[] b = new byte[s.length()];
        for (int i = 0; i < b.length; i++) b[i] = (byte) (s.charAt(i) - '0');
        return b;
    }

    static String text(byte[] b) {
        StringBuilder s = new StringBuilder();
        for (byte x : b) s.append(x);
        return s.toString();
    }

    static byte[] pick(byte[] bits, int[] kept) {
        byte[] out = new byte[kept.length];
        for (int i = 0; i < out.length; i++) out[i] = bits[kept[i]];
        return out;
    }

    static int[] all(int n) {
        int[] k = new int[n];
        Arrays.setAll(k, i -> i);
        return k;
    }
}
