package gl.cs.context;

/** Miettinen et al. (CCS 2014): a bit is 1 if the mean light of a snapshot differs from that of the previous one. */
public final class Light {
    public static final int BITS = 60, TOLERANCE = 6;
    public static final double RELATIVE = 0.1, ABSOLUTE = 10;      // thresholds of Fomichev et al. (2019), as in the paper

    private Light() {}

    /** bits of the n snapshots that follow the one starting at `start`, or null if there is no reading for it */
    static byte[] fingerprint(Samples lux, long start, long snapshot, int n) {
        byte[] bits = new byte[n];
        double last = lux.held(start, start + snapshot);
        if (Double.isNaN(last)) return null;
        for (int i = 0; i < n; i++) {
            double x = lux.held(start + (i + 1) * snapshot, start + (i + 2) * snapshot), d = Math.abs(x - last);
            bits[i] = (byte) (d > ABSOLUTE && d > RELATIVE * Math.max(last, 1e-6) ? 1 : 0);
            last = x;
        }
        return bits;
    }
}
