package gl.cs.context.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.net.Uri;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import gl.cs.context.Node;
import gl.cs.context.Scheme;
import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** Records the sensors with the screen off and, while walking or on a desk, pairs with the other phone and the attacker. */
public final class CaptureService extends Service implements SensorEventListener {
    static final String STOP = "stop", MODE = "mode", PERSON = "person", PLACE = "place", PEER = "peer", ATTACKER = "attacker", NOISE = "noise";
    static final String WALK = "walk", DESK = "desk", DRIVE = "drive";
    static volatile CaptureService current;
    static volatile String lastResult = "";
    static volatile Uri lastExport;

    private static final int[] MOTION = {Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE, Sensor.TYPE_MAGNETIC_FIELD};
    private static final int[] SLOW = {Sensor.TYPE_LIGHT, Sensor.TYPE_PRESSURE, Sensor.TYPE_PROXIMITY};

    private final long[] events = new long[64], correction = new long[64];
    private final boolean[] seen = new boolean[64];
    private final StringBuilder row = new StringBuilder();
    private SensorManager sensors;
    private HandlerThread thread;
    private Handler handler;
    private PowerManager.WakeLock wake;
    private WifiManager.WifiLock wifi;
    private WifiManager.MulticastLock multicast;
    private Recording recording;
    private Node node;
    private Peers peers;
    private String mode;
    private long started, screenOffLight, lastLight;
    private volatile float lux = Float.NaN;
    private volatile String peer = "none yet";
    private volatile double noise = Double.NaN;
    private volatile boolean running;

    @Override
    public IBinder onBind(Intent i) {
        return null;
    }

    @Override
    public int onStartCommand(Intent i, int flags, int id) {
        if (i == null || STOP.equals(i.getAction())) {
            finish();
            stopSelf();
            return START_NOT_STICKY;
        }
        notification();
        if (!running)
            try {
                begin(i);
            } catch (IOException | RuntimeException e) {
                finish();
                lastResult = "Could not start: " + e;
                stopSelf();
                return START_NOT_STICKY;
            }
        return START_REDELIVER_INTENT;                             // Android restarts a killed recording as a new one
    }

    private void notification() {
        NotificationManager m = getSystemService(NotificationManager.class);
        m.createNotificationChannel(new NotificationChannel("capture", "Recording", NotificationManager.IMPORTANCE_LOW));
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE);
        startForeground(1, new Notification.Builder(this, "capture").setSmallIcon(android.R.drawable.ic_menu_compass)
                .setContentTitle("Context test is recording").setContentIntent(open).setOngoing(true).build());
    }

    private static String extra(Intent i, String key) {
        String s = i.getStringExtra(key);
        return s == null ? "" : s.trim().replaceAll("[^A-Za-z0-9.:-]", "-");
    }

    private void begin(Intent i) throws IOException {
        running = true;
        current = this;
        mode = extra(i, MODE);
        started = SystemClock.elapsedRealtimeNanos();
        String phone = Build.MODEL.replaceAll("[^A-Za-z0-9]", ""), stamp = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(new Date());
        recording = new Recording(new File(getExternalFilesDir(null), extra(i, PERSON) + "_" + extra(i, PLACE) + "_" + phone + "_" + mode + "_" + stamp));
        sensors = getSystemService(SensorManager.class);
        StringBuilder list = new StringBuilder();
        for (int[] group : new int[][] {MOTION, SLOW})
            for (int type : group) {
                Sensor s = sensors.getDefaultSensor(type);
                if (s != null)
                    list.append(list.length() == 0 ? "" : ",").append("{\"type\":\"").append(name(type)).append("\",\"name\":\"").append(String.valueOf(s.getName()).replaceAll("[\"\\\\]", ""))
                            .append("\",\"min_delay_us\":").append(s.getMinDelay()).append(",\"resolution\":").append(s.getResolution()).append("}");
            }
        recording.event("{\"event\":\"start\",\"version\":1,\"phone\":\"" + phone + "\",\"android\":" + Build.VERSION.SDK_INT + ",\"person\":\"" + extra(i, PERSON)
                + "\",\"placement\":\"" + extra(i, PLACE) + "\",\"mode\":\"" + mode + "\",\"t\":" + started + ",\"wall_ms\":" + System.currentTimeMillis()
                + ",\"gait_guess\":\"" + Scheme.GAIT.guess() + "\",\"sensors\":[" + list + "]}");

        PowerManager p = getSystemService(PowerManager.class);
        wake = p.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "context:capture");
        wake.acquire();
        WifiManager w = (WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE);
        if (w != null) {
            wifi = w.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "context:wifi");
            wifi.acquire();
            multicast = w.createMulticastLock("context:peers");
            multicast.acquire();
        }
        if (!mode.equals(DRIVE)) {
            node = new Node(phone, stamp, SystemClock::elapsedRealtimeNanos, recording::event, Node.PORT, mode.equals(WALK));
            node.start();
            if (!extra(i, ATTACKER).isEmpty()) node.attacker(extra(i, ATTACKER));
            String fixed = extra(i, PEER);
            if (!fixed.isEmpty()) {
                node.peer(fixed, Node.PORT);
                peer = fixed;
            } else {
                peers = new Peers(phone, (address, name) -> {
                    peer = name + " at " + address;
                    Node n = node;
                    if (n != null) n.peer(address, Node.PORT);
                });
                peers.start();
            }
        }
        thread = new HandlerThread("sensors", android.os.Process.THREAD_PRIORITY_URGENT_AUDIO);
        thread.start();
        handler = new Handler(thread.getLooper());
        if (!mode.equals(DESK)) for (int type : MOTION) listen(type, 10_000);
        for (int type : SLOW) listen(type, mode.equals(DESK) ? 200_000 : 20_000);
        handler.post(new Runnable() {
            private int n;

            @Override
            public void run() {
                if (!running) return;
                if (node != null && mode.equals(DESK)) node.tick(SystemClock.elapsedRealtimeNanos());
                if (++n % 10 == 0) recording.flush();
                handler.postDelayed(this, 1000);
            }
        });
        if (i.getBooleanExtra(NOISE, false)) noise();
    }

    private void listen(int type, int period) {
        Sensor s = sensors.getDefaultSensor(type);
        if (s != null) sensors.registerListener(this, s, period, handler);
    }

    static String name(int type) {
        switch (type) {
            case Sensor.TYPE_ACCELEROMETER: return "acc";
            case Sensor.TYPE_GYROSCOPE: return "gyr";
            case Sensor.TYPE_MAGNETIC_FIELD: return "mag";
            case Sensor.TYPE_LIGHT: return "light";
            case Sensor.TYPE_PRESSURE: return "pressure";
            case Sensor.TYPE_PROXIMITY: return "proximity";
            default: return "sensor" + type;
        }
    }

    @Override
    public void onSensorChanged(SensorEvent e) {
        int type = e.sensor.getType();
        if (!running || type >= events.length) return;
        if (!seen[type]) {                                         // some phones count from another origin
            seen[type] = true;
            long now = SystemClock.elapsedRealtimeNanos(), off = now - e.timestamp;
            long asleep = now - SystemClock.uptimeMillis() * 1_000_000;
            boolean reportsChanges = e.sensor.getReportingMode() == Sensor.REPORTING_MODE_ON_CHANGE;      // the first value can be old
            correction[type] = Math.abs(off) < 1_000_000_000L || reportsChanges && off > 0 ? 0 : Math.abs(off - asleep) < 1_000_000_000L ? asleep : off;
            recording.event("{\"event\":\"sensor\",\"type\":\"" + name(type) + "\",\"delay_ns\":" + off + ",\"correction_ns\":" + correction[type] + "}");
        }
        long t = e.timestamp + correction[type];
        events[type]++;
        row.setLength(0);
        row.append(t);
        int axes = type == Sensor.TYPE_LIGHT || type == Sensor.TYPE_PRESSURE || type == Sensor.TYPE_PROXIMITY ? 1 : 3;
        for (int k = 0; k < axes; k++) row.append(',').append(e.values[k]);
        recording.row(name(type), row.append('\n').toString());
        if (type == Sensor.TYPE_LIGHT) {
            lux = e.values[0];
            lastLight = SystemClock.elapsedRealtimeNanos();
            if (!getSystemService(PowerManager.class).isInteractive()) screenOffLight++;
            if (node != null) node.onLight(Math.max(t, started), lux);
        } else if (type == Sensor.TYPE_ACCELEROMETER && node != null) node.onAcceleration(t, e.values[0], e.values[1], e.values[2]);
    }

    @Override
    public void onAccuracyChanged(Sensor s, int a) {}

    /** Logs the loudness of each second. The samples are overwritten at once and never stored or sent. */
    private void noise() {
        int rate = 16_000;
        Thread t = new Thread(() -> {
            AudioRecord a = null;
            try {
                int size = Math.max(AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), rate);
                a = new AudioRecord(MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, size);
                a.startRecording();
                short[] b = new short[rate];
                while (running) {
                    int n = 0;
                    while (n < rate && running) {
                        int k = a.read(b, n, rate - n);
                        if (k <= 0) throw new IOException("microphone error " + k);
                        n += k;
                    }
                    double sum = 0, square = 0;
                    for (int k = 0; k < n; k++) {
                        sum += Math.abs(b[k]);
                        square += (double) b[k] * b[k];
                    }
                    if (n == 0) break;
                    noise = sum / n;
                    recording.row("noise", String.format(Locale.ROOT, "%d,%.2f,%.2f\n", SystemClock.elapsedRealtimeNanos(), sum / n, Math.sqrt(square / n)));
                }
            } catch (IOException | RuntimeException e) {
                recording.event("{\"event\":\"error\",\"where\":\"microphone\",\"what\":\"" + String.valueOf(e.getMessage()).replaceAll("[^A-Za-z0-9 .:_-]", " ") + "\"}");
            } finally {
                if (a != null) a.release();
            }
        }, "noise");
        t.setDaemon(true);
        t.start();
    }

    private void finish() {
        if (!running) return;
        running = false;
        if (sensors != null) sensors.unregisterListener(this);
        if (peers != null) peers.stop();
        if (node != null) node.stop();
        if (thread != null) thread.quitSafely();
        if (recording != null) {
            recording.event("{\"event\":\"stop\",\"t\":" + SystemClock.elapsedRealtimeNanos() + ",\"wall_ms\":" + System.currentTimeMillis() + "}");
            String summary = status();
            try {
                recording.close();
                lastExport = recording.export(this);
                lastResult = "Saved to Download/ContextTest/" + recording.dir.getName() + ".zip\n\n" + summary;
            } catch (IOException | RuntimeException e) {
                lastResult = "The recording stays in " + recording.dir + ", because it could not be copied to Download: " + e.getMessage();
            }
        }
        if (wake != null && wake.isHeld()) wake.release();
        if (wifi != null && wifi.isHeld()) wifi.release();
        if (multicast != null && multicast.isHeld()) multicast.release();
        current = null;
        stopForeground(true);
    }

    @Override
    public void onDestroy() {
        finish();
        super.onDestroy();
    }

    Looper looper() {
        return thread.getLooper();
    }

    /** what the screen shows while recording */
    String status() {
        double s = (SystemClock.elapsedRealtimeNanos() - started) / 1e9;
        StringBuilder b = new StringBuilder();
        b.append(String.format(Locale.ROOT, "%s, %d:%02d:%02d, %.1f MB%s\n", mode, (int) s / 3600, (int) s / 60 % 60, (int) s % 60, recording.bytes() / 1e6, recording.failed() && running ? "\nSTORAGE FAILED" : ""));
        for (int type : MOTION) if (seen[type]) b.append(String.format(Locale.ROOT, "%s %.0f Hz   ", name(type), events[type] / s));
        if (seen[Sensor.TYPE_PRESSURE]) b.append(String.format(Locale.ROOT, "pressure %.0f Hz", events[Sensor.TYPE_PRESSURE] / s));
        b.append(String.format(Locale.ROOT, "\nlight %.0f lux, last change %s, %d changes with the screen off\n", lux,
                lastLight == 0 ? "never" : (SystemClock.elapsedRealtimeNanos() - lastLight) / 1_000_000_000L + " s ago", screenOffLight));
        if (!Double.isNaN(noise)) b.append(String.format(Locale.ROOT, "noise level %.0f\n", noise));
        if (node != null) {
            b.append("other phone: ").append(peer).append(node.synced() ? ", clocks compared" : ", not connected").append("\n");
            for (Scheme x : Scheme.values()) {
                if (mode.equals(WALK) != (x == Scheme.GAIT)) continue;
                int[] c = node.counts(x);
                b.append(String.format(Locale.ROOT, "\n%s: %d sessions\n  fixed guess accepted: %d of %d\n  other phone accepted: %d of %d\n", x, c[0], c[3], c[5], c[2], c[1]));
                if (x == Scheme.GAIT) b.append("  windows without walking: ").append(c[4]).append("\n");
            }
        }
        return b.toString();
    }
}
