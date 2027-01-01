package gl.cs.context;

/** BANDANA's 32-bit gait fingerprint (Schuermann et al., 2017 and 2018): a port of ../schemes/bandana.py. */
public final class Gait {
    public static final int FS = 50, RHO = 40, B = 4, CYCLES = 12, BITS = CYCLES * B, KEEP = 32, TOLERANCE = 8;
    public static final double MARGIN = 5.0;                       // seconds of signal filtered on either side

    // cheby2(4, 40, [0.5, 12], "band", fs=50) and butter(2, 0.3, "low", fs=50) as second-order sections, with sosfilt_zi
    static final double[][] BAND = {
        {0.03765452260498593, 0.05277543180166215, 0.03765452260498593, 1.0, -0.7582226236559538, 0.20446967472414543},
        {1.0, 0.023048559874656812, 0.9999999999999997, 1.0, -0.9664213159311323, 0.6371105890586007},
        {1.0, -1.9993872231332797, 1.0, 1.0, -1.796436661614062, 0.8102519538194413},
        {1.0, -1.9965986228034522, 0.9999999999999999, 1.0, -1.9252464191247927, 0.9383082233329789}};
    static final double[][] BAND_ZI = {
        {0.24937141225561493, -0.021033576933354878}, {0.5787511506423847, -0.264569814077645},
        {-0.8273755691364905, 0.8346621818374036}, {-0.02840151636649639, 0.029018434133166533}};
    static final double[][] GRAVITY = {
        {0.00034604133763910385, 0.0006920826752782077, 0.00034604133763910385, 1.0, -1.9466975407561833, 0.9480817061067397}};
    static final double[][] GRAVITY_ZI = {{0.9996539586623651, -0.9477356647691043}};

    private Gait() {}

    private static void pass(double[] x, double[][] sos, double[][] zi) {
        double scale = x[0];
        for (int s = 0; s < sos.length; s++) {
            double[] c = sos[s];
            double z0 = zi[s][0] * scale, z1 = zi[s][1] * scale;
            for (int i = 0; i < x.length; i++) {
                double in = x[i], y = c[0] * in + z0;
                z0 = c[1] * in - c[4] * y + z1;
                z1 = c[2] * in - c[5] * y;
                x[i] = y;
            }
        }
    }

    private static void reverse(double[] x) {
        for (int i = 0, j = x.length - 1; i < j; i++, j--) {
            double v = x[i];
            x[i] = x[j];
            x[j] = v;
        }
    }

    /** scipy.signal.sosfiltfilt with its default odd padding */
    static double[] filtfilt(double[] x, double[][] sos, double[][] zi) {
        int p = 3 * (2 * sos.length + 1), n = x.length;
        if (n <= p) throw new IllegalArgumentException("signal too short");
        double[] e = new double[n + 2 * p];
        for (int i = 0; i < p; i++) {
            e[i] = 2 * x[0] - x[p - i];
            e[n + p + i] = 2 * x[n - 1] - x[n - 2 - i];
        }
        System.arraycopy(x, 0, e, p, n);
        pass(e, sos, zi);
        reverse(e);
        pass(e, sos, zi);
        reverse(e);
        double[] y = new double[n];
        System.arraycopy(e, p, y, 0, n);
        return y;
    }

    /** band-passed vertical acceleration of one device, sampled at FS; acc is {x, y, z} */
    public static double[] vertical(double[][] acc) {
        int n = acc[0].length;
        double[][] g = new double[3][];
        for (int k = 0; k < 3; k++) g[k] = filtfilt(acc[k], GRAVITY, GRAVITY_ZI);
        double[] z = new double[n];
        for (int i = 0; i < n; i++)
            z[i] = (acc[0][i] * g[0][i] + acc[1][i] * g[1][i] + acc[2][i] * g[2][i])
                    / Math.sqrt(g[0][i] * g[0][i] + g[1][i] * g[1][i] + g[2][i] * g[2][i]);
        return filtfilt(z, BAND, BAND_ZI);
    }

    /** samples per gait cycle (two steps), from the autocorrelation of v[from, to) */
    public static int cycle(double[] v, int from, int to) {
        int lo = (int) (0.8 * FS), hi = (int) (1.5 * FS), best = lo;
        double top = Double.NEGATIVE_INFINITY;
        for (int l = lo; l < hi && l < to - from; l++) {
            double s = 0;
            for (int i = from; i + l < to; i++) s += v[i] * v[i + l];
            if (s > top) {
                top = s;
                best = l;
            }
        }
        return best;
    }

    static int argmin(double[] v, int from, int to) {
        int k = from;
        for (int i = from; i < to; i++) if (v[i] < v[k]) k = i;
        return k;
    }

    /** the minimum that ends the cycle which starts at c, or -1 if the search window passes `end` */
    public static int next(double[] v, int c, int cycle, int end) {
        int s = c + (int) (0.8 * cycle), e = c + (int) (1.2 * cycle) + 1;
        return e > end ? -1 : argmin(v, s, e);
    }

    /** bits (1 if the cycle lies below the mean cycle in that quarter) and their reliabilities */
    public static byte[] fingerprint(double[] v, double[] cuts, double[] reliability) {
        int q = cuts.length - 1;
        double[][] z = new double[q][RHO];
        double[] m = new double[RHO];
        for (int c = 0; c < q; c++) {
            double step = (cuts[c + 1] - cuts[c]) / RHO;
            for (int r = 0; r < RHO; r++) {
                double at = cuts[c] + r * step;
                int i = Math.max(0, Math.min(v.length - 2, (int) at));
                z[c][r] = v[i] + (at - i) * (v[i + 1] - v[i]);
                m[r] += z[c][r] / q;
            }
        }
        byte[] bits = new byte[q * B];
        int w = RHO / B;
        for (int c = 0; c < q; c++)
            for (int b = 0; b < B; b++) {
                double d = 0;
                for (int r = b * w; r < (b + 1) * w; r++) d += m[r] - z[c][r];
                bits[c * B + b] = (byte) (d > 0 ? 1 : 0);
                reliability[c * B + b] = Math.abs(d);
            }
        return bits;
    }

    /** positions of the `keep` most reliable bits, in ascending order; the first wins a tie */
    public static int[] kept(double[] reliability, int keep) {
        int n = reliability.length;
        boolean[] in = new boolean[n];
        for (int k = 0; k < keep; k++) {
            int best = -1;
            for (int i = 0; i < n; i++) if (!in[i] && (best < 0 || reliability[i] > reliability[best])) best = i;
            in[best] = true;
        }
        int[] out = new int[keep];
        for (int i = 0, k = 0; i < n; i++) if (in[i]) out[k++] = i;
        return out;
    }

    /** standard deviation of v[from, to) and the height of its autocorrelation at one gait cycle */
    public static double[] rhythm(double[] v, int from, int to, int cycle) {
        double e = 0, s = 0;
        for (int i = from; i < to; i++) e += v[i] * v[i];
        for (int i = from; i + cycle < to; i++) s += v[i] * v[i + cycle];
        int n = to - from;
        return new double[] {Math.sqrt(e / n), e == 0 ? 0 : s / (n - cycle) / (e / n)};
    }
}
