package gl.cs.context;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.Arrays;
import org.bouncycastle.asn1.x9.X9ECParameters;
import org.bouncycastle.crypto.ec.CustomNamedCurves;
import org.bouncycastle.math.ec.ECPoint;
import org.bouncycastle.math.ec.FixedPointCombMultiplier;

/**
 * Key agreement between two devices whose strings differ in at most t of n bits, after the second construction of
 * Dupont et al., "Fuzzy Password-Authenticated Key Exchange" (EUROCRYPT 2018): one PAKE per bit (SPAKE2, RFC 9382,
 * without key confirmation) encrypts one share of a secret, and a Reed-Solomon code corrects t wrong shares.
 * It leaves out their one-time signature, which protects against an active man in the middle, and replaces it with
 * key confirmation. It exists to run the paper's acceptance rule end to end and is not meant for deployment.
 */
public final class Pairing {
    static final long P = (1L << 31) - 1;                          // field of the shares
    private static final X9ECParameters EC = CustomNamedCurves.getByName("P-256");
    private static final ECPoint M = point("02886e2f97ace46e55ba9dd7242579f2993b64e16ef3dcab95afd497333d8fa12f");
    private static final ECPoint N = point("03d8bbd6c639c62937b04d997f38c3770719c629d7014d49a24b4f98baa1292b49");
    private static final SecureRandom RANDOM = new SecureRandom();

    private Pairing() {}

    private static ECPoint point(String hex) {
        return EC.getCurve().decodePoint(new BigInteger(hex, 16).toByteArray());
    }

    static byte[] sha(byte[]... parts) {
        try {
            MessageDigest d = MessageDigest.getInstance("SHA-256");
            for (byte[] p : parts) {
                d.update(ByteBuffer.allocate(4).putInt(p.length).array());
                d.update(p);
            }
            return d.digest();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static byte[] tag(String s) {
        return s.getBytes(StandardCharsets.US_ASCII);
    }

    private static byte[] number(long v) {
        return ByteBuffer.allocate(8).putLong(v).array();
    }

    private static BigInteger scalar() {
        return new BigInteger(EC.getN().bitLength() + 64, RANDOM).mod(EC.getN());
    }

    private static ECPoint base(BigInteger k) {
        return new FixedPointCombMultiplier().multiply(EC.getG(), k);
    }

    private static byte[][] exchange(DataInputStream in, DataOutputStream out, byte[][] mine, boolean first) throws IOException {
        if (first) send(out, mine);
        byte[][] theirs = new byte[mine.length][33];
        for (byte[] b : theirs) in.readFully(b);
        if (!first) send(out, mine);
        return theirs;
    }

    private static void send(DataOutputStream out, byte[][] v) throws IOException {
        for (byte[] b : v) out.write(b);
        out.flush();
    }

    /** One key per bit; the two sides hold the same key i if and only if their bits i are equal. */
    private static long[] shares(DataInputStream in, DataOutputStream out, byte[] bits, byte[] context, boolean victim) throws IOException {
        int n = bits.length;
        ECPoint mask = victim ? M : N, other = victim ? N : M;
        BigInteger[] x = new BigInteger[n];
        ECPoint[] p = new ECPoint[n];
        for (int i = 0; i < n; i++) {
            x[i] = scalar();
            p[i] = base(x[i]);
            if (bits[i] == 1) p[i] = p[i].add(mask);
        }
        EC.getCurve().normalizeAll(p);
        byte[][] mine = new byte[n][];
        for (int i = 0; i < n; i++) mine[i] = p[i].getEncoded(true);
        byte[][] theirs = exchange(in, out, mine, victim);
        for (int i = 0; i < n; i++) {
            ECPoint q = EC.getCurve().decodePoint(theirs[i]);      // rejects anything that is not on the curve
            if (q.isInfinity()) throw new IOException("bad point");
            if (bits[i] == 1) q = q.subtract(other);
            p[i] = q.multiply(x[i]);
        }
        EC.getCurve().normalizeAll(p);
        long[] k = new long[n];
        for (int i = 0; i < n; i++) {
            byte[] h = sha(tag("bit"), context, number(i), victim ? mine[i] : theirs[i], victim ? theirs[i] : mine[i],
                    new byte[] {bits[i]}, p[i].getEncoded(true));
            k[i] = (ByteBuffer.wrap(h).getLong() >>> 1) % P;
        }
        return k;
    }

    /** The device under attack. Returns the key if the other side proves that it holds the same one, else null. */
    public static byte[] victim(DataInputStream in, DataOutputStream out, byte[] bits, int t, byte[] context) throws IOException {
        int n = bits.length;
        long[] k = shares(in, out, bits, context, true), secret = new long[n - 2 * t];
        for (int i = 0; i < secret.length; i++) secret[i] = new BigInteger(95, RANDOM).mod(BigInteger.valueOf(P)).longValue();
        long[] c = encode(secret, n);
        for (int i = 0; i < n; i++) out.writeInt((int) ((c[i] + k[i]) % P));
        out.flush();
        byte[] key = key(secret, context), proof = new byte[32];
        in.readFully(proof);
        boolean ok = MessageDigest.isEqual(proof, sha(tag("responder"), key));
        out.write(ok ? sha(tag("victim"), key) : new byte[32]);
        out.flush();
        return ok ? key : null;
    }

    /** The device that claims to share the context. Returns the key if the victim confirms it, else null. */
    public static byte[] responder(DataInputStream in, DataOutputStream out, byte[] bits, int t, byte[] context) throws IOException {
        int n = bits.length;
        long[] k = shares(in, out, bits, context, false), r = new long[n];
        for (int i = 0; i < n; i++) r[i] = Math.floorMod(in.readInt() - k[i], P);
        long[] secret = decode(r, n - 2 * t, t);
        byte[] key = secret == null ? sha(number(RANDOM.nextLong())) : key(secret, context), proof = new byte[32];
        out.write(sha(tag("responder"), key));
        out.flush();
        in.readFully(proof);
        return MessageDigest.isEqual(proof, sha(tag("victim"), key)) ? key : null;
    }

    private static byte[] key(long[] secret, byte[] context) {
        ByteBuffer b = ByteBuffer.allocate(8 * secret.length);
        for (long s : secret) b.putLong(s);
        return sha(tag("key"), context, b.array());
    }

    // ---- Reed-Solomon over GF(2^31 - 1), evaluated at 1..n ----

    static long power(long a, long e) {
        long r = 1;
        for (a %= P; e > 0; e >>= 1, a = a * a % P) if ((e & 1) == 1) r = r * a % P;
        return r;
    }

    static long[] encode(long[] m, int n) {
        long[] c = new long[n];
        for (int i = 0; i < n; i++) for (int j = m.length - 1; j >= 0; j--) c[i] = (c[i] * (i + 1) + m[j]) % P;
        return c;
    }

    /** Berlekamp-Welch: the k message symbols if at most t of the n symbols of r are wrong, else null. */
    static long[] decode(long[] r, int k, int t) {
        int n = r.length, u = k + 2 * t;                           // unknowns: Q of degree < k + t, E monic of degree t
        long[][] a = new long[n][u + 1];
        for (int i = 0; i < n; i++) {
            long x = 1;
            for (int j = 0; j < k + t; j++, x = x * (i + 1) % P) a[i][j] = x;
            x = 1;
            for (int j = 0; j < t; j++, x = x * (i + 1) % P) a[i][k + t + j] = (P - r[i] * x % P) % P;
            a[i][u] = r[i] * x % P;
        }
        int[] where = new int[u];
        Arrays.fill(where, -1);
        int row = 0;
        for (int c = 0; c < u && row < n; c++) {
            int p = row;
            while (p < n && a[p][c] == 0) p++;
            if (p == n) continue;
            long[] s = a[p];
            a[p] = a[row];
            a[row] = s;
            long inv = power(s[c], P - 2);
            for (int j = c; j <= u; j++) s[j] = s[j] * inv % P;
            for (int i = 0; i < n; i++)
                if (i != row && a[i][c] != 0) {
                    long f = P - a[i][c];
                    for (int j = c; j <= u; j++) a[i][j] = (a[i][j] + f * s[j]) % P;
                }
            where[c] = row++;
        }
        for (int i = row; i < n; i++) if (a[i][u] != 0) return null;
        long[] q = new long[k + t], e = new long[t + 1], m = new long[k];
        for (int j = 0; j < k + t; j++) q[j] = where[j] < 0 ? 0 : a[where[j]][u];
        for (int j = 0; j < t; j++) e[j] = where[k + t + j] < 0 ? 0 : a[where[k + t + j]][u];
        e[t] = 1;
        for (int j = k - 1; j >= 0; j--) {                         // m = Q / E
            m[j] = q[j + t];
            for (int i = 0; i <= t; i++) q[j + i] = Math.floorMod(q[j + i] - m[j] * e[i] % P, P);
        }
        int wrong = 0;
        long[] c = encode(m, n);
        for (int i = 0; i < n; i++) if (c[i] != r[i]) wrong++;
        return wrong <= t ? m : null;
    }
}
