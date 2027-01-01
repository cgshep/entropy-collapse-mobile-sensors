import com.android.apksig.ApkSigner;
import com.android.apksig.ApkVerifier;
import java.io.File;
import java.io.FileInputStream;
import java.security.KeyStore;
import java.security.PrivateKey;
import java.security.cert.X509Certificate;
import java.util.Collections;

/** java Sign IN.apk OUT.apk KEYSTORE      (password "android", alias "debug", as Android's own debug keys) */
public final class Sign {
    public static void main(String[] a) throws Exception {
        KeyStore k = KeyStore.getInstance("PKCS12");
        try (FileInputStream in = new FileInputStream(a[2])) {
            k.load(in, "android".toCharArray());
        }
        ApkSigner.SignerConfig c = new ApkSigner.SignerConfig.Builder("debug", (PrivateKey) k.getKey("debug", "android".toCharArray()),
                Collections.singletonList((X509Certificate) k.getCertificate("debug"))).build();
        new ApkSigner.Builder(Collections.singletonList(c)).setInputApk(new File(a[0])).setOutputApk(new File(a[1])).setMinSdkVersion(26).build().sign();
        ApkVerifier.Result r = new ApkVerifier.Builder(new File(a[1])).setMinCheckedPlatformVersion(26).build().verify();
        if (!r.isVerified()) throw new IllegalStateException("signature does not verify: " + r.getErrors());
        System.out.println("signed; v1 " + r.isVerifiedUsingV1Scheme() + ", v2 " + r.isVerifiedUsingV2Scheme() + ", v3 " + r.isVerifiedUsingV3Scheme());
    }
}
