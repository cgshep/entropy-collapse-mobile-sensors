package gl.cs.context;

/** The last few minutes of one sensor: times in nanoseconds of one clock and up to three axes. */
final class Samples {
    private final long[] t;
    private final float[][] v;
    private int head, size;

    Samples(int capacity, int axes) {
        t = new long[capacity];
        v = new float[axes][capacity];
    }

    synchronized void add(long time, float... x) {
        if (size > 0 && time <= t[at(size - 1)]) return;
        int i = (head + size) % t.length;
        if (size == t.length) head = (head + 1) % t.length;
        else size++;
        t[i] = time;
        for (int k = 0; k < v.length; k++) v[k][i] = x[k];
    }

    private int at(int i) {
        return (head + i) % t.length;
    }

    synchronized void clear() {
        head = size = 0;
    }

    synchronized long first() {
        return size == 0 ? Long.MAX_VALUE : t[head];
    }

    synchronized long last() {
        return size == 0 ? Long.MIN_VALUE : t[at(size - 1)];
    }

    /** the longest time without a sample between two times, which must lie within the recording */
    synchronized long longestGap(long from, long to) {
        long gap = 0;
        for (int i = Math.max(1, after(from)); i < size && t[at(i - 1)] < to; i++) gap = Math.max(gap, t[at(i)] - t[at(i - 1)]);
        return gap;
    }

    private int after(long time) {                                 // first sample later than `time`
        int lo = 0, hi = size;
        while (lo < hi) {
            int m = (lo + hi) >>> 1;
            if (t[at(m)] <= time) lo = m + 1;
            else hi = m;
        }
        return lo;
    }

    /** Linear interpolation at start + i * step, or null if the samples do not span it. Faster recordings are
     *  first smoothed with weights 1/4, 1/2, 1/4, which removes what would alias at twice the step. */
    synchronized double[][] resample(long start, long step, int n) {
        if (size < 3 || first() > start || last() < start + (n - 1) * step) return null;
        int a = Math.max(0, after(start) - 2), b = Math.min(size - 1, after(start + (n - 1) * step) + 1);
        boolean smooth = (t[at(b)] - t[at(a)]) / (double) (b - a) < 0.75 * step;
        double[][] out = new double[v.length][n];
        int j = a;
        for (int i = 0; i < n; i++) {
            long g = start + i * step;
            while (j + 1 < size - 1 && t[at(j + 1)] <= g) j++;
            double w = (g - t[at(j)]) / (double) (t[at(j + 1)] - t[at(j)]);
            for (int k = 0; k < v.length; k++)
                out[k][i] = (1 - w) * value(k, j, smooth) + w * value(k, j + 1, smooth);
        }
        return out;
    }

    private double value(int k, int i, boolean smooth) {
        double x = v[k][at(i)];
        return !smooth || i == 0 || i == size - 1 ? x : (v[k][at(i - 1)] + 2 * x + v[k][at(i + 1)]) / 4;
    }

    /** Mean over [from, to) of a sensor that reports only changes, i.e. each value holds until the next. */
    synchronized double held(long from, long to) {
        if (size == 0 || first() > from) return Double.NaN;
        int i = after(from) - 1;
        double s = 0;
        for (long at = from; at < to; i++) {
            long end = i + 1 < size ? Math.min(to, t[at(i + 1)]) : to;
            s += v[0][at(i)] * (double) (end - at);
            at = end;
        }
        return s / (to - from);
    }
}
