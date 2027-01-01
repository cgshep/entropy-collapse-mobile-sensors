package gl.cs.context.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.robolectric.Shadows.shadowOf;

import android.content.Context;
import android.content.Intent;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorManager;
import android.os.Looper;
import android.os.SystemClock;
import gl.cs.context.Node;
import gl.cs.context.Scheme;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.time.Duration;
import java.util.zip.GZIPInputStream;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.android.controller.ServiceController;
import org.robolectric.annotation.Config;
import org.robolectric.shadows.SensorEventBuilder;
import org.robolectric.shadows.ShadowSensor;
import org.robolectric.shadows.ShadowSensorManager;

/** Drives the screen and the recording service with a public gait recording in place of the sensors. */
@RunWith(RobolectricTestRunner.class)
@Config(manifest = Config.NONE)
public final class AppTest {
    private static byte[] read(InputStream in) throws IOException {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        byte[] b = new byte[1 << 16];
        for (int n; (n = in.read(b)) > 0; ) o.write(b, 0, n);
        return o.toByteArray();
    }

    private static Sensor add(ShadowSensorManager m, int type) {
        Sensor s = ShadowSensor.newInstance(type);
        m.addSensor(s);
        return s;
    }

    private static void send(ShadowSensorManager m, Sensor s, long t, float... v) {
        m.sendSensorEventToListeners(SensorEventBuilder.newBuilder().setSensor(s).setTimestamp(t).setValues(v).build());
    }

    @Test
    public void walkIsRecordedAttackedAndExported() throws Exception {
        Context c = RuntimeEnvironment.getApplication();
        ShadowSensorManager m = shadowOf(c.getSystemService(SensorManager.class));
        Sensor acc = add(m, Sensor.TYPE_ACCELEROMETER), light = add(m, Sensor.TYPE_LIGHT);

        ActivityController<MainActivity> a = Robolectric.buildActivity(MainActivity.class).setup();
        assertEquals("Start", a.get().start.getText().toString());
        a.get().person.setText("P07");
        a.get().start.performClick();
        Intent i = shadowOf(RuntimeEnvironment.getApplication()).getNextStartedService();
        assertNotNull("the button starts the service", i);
        assertEquals("walk", i.getStringExtra(CaptureService.MODE));

        ServiceController<CaptureService> s = Robolectric.buildService(CaptureService.class, i).create().startCommand(0, 1);
        assertNotNull(CaptureService.lastResult, CaptureService.current);
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(new File(System.getProperty("replay"), "01_waist.bin").toPath()));
        int n = Math.min(b.getInt(), 120 * 50);
        long base = SystemClock.elapsedRealtimeNanos();
        for (int k = 0; k < n; k++) {
            shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(20));
            send(m, acc, SystemClock.elapsedRealtimeNanos(), b.getFloat(), b.getFloat(), b.getFloat());
            if (k % 500 == 0) send(m, light, SystemClock.elapsedRealtimeNanos(), 100 + k);
        }
        Thread.sleep(3000);                                        // real time for the sessions' sockets
        a.get().show();
        String shown = a.get().status.getText().toString();
        System.out.println(android.os.Build.VERSION.SDK_INT + "\n" + shown);
        assertTrue(shown, shown.contains("GAIT: 8 sessions") || shown.contains("GAIT: 7 sessions"));
        assertTrue(shown, shown.matches("(?s).*fixed guess accepted: \\d of [78]\n.*"));
        assertTrue("about " + n + " samples in " + (SystemClock.elapsedRealtimeNanos() - base) / 1e9 + " s", shown.contains("acc 50 Hz"));
        assertEquals("Stop and save", a.get().start.getText().toString());

        File[] dirs = c.getExternalFilesDir(null).listFiles();
        assertEquals(1, dirs.length);
        assertTrue(dirs[0].getName(), dirs[0].getName().startsWith("P07_trouser-pocket_"));
        a.get().start.performClick();
        assertEquals(CaptureService.STOP, shadowOf(RuntimeEnvironment.getApplication()).getNextStartedService().getAction());
        s.withIntent(new Intent(c, CaptureService.class).setAction(CaptureService.STOP)).startCommand(0, 2);
        assertNull(CaptureService.current);
        a.get().show();
        System.out.println(a.get().status.getText().toString().split("\n")[0]);

        String events = new String(Files.readAllBytes(new File(dirs[0], "events.jsonl").toPath()), "UTF-8");
        assertTrue(events, events.startsWith("{\"event\":\"start\"") && events.trim().endsWith("}") && events.contains("\"event\":\"stop\""));
        assertTrue("no errors: " + events, !events.contains("\"event\":\"error\""));
        String rows = new String(read(new GZIPInputStream(new FileInputStream(new File(dirs[0], "acc.csv.gz")))), "UTF-8");
        assertEquals(n, rows.split("\n").length);
        File keep = new File(System.getProperty("out"), "sdk" + android.os.Build.VERSION.SDK_INT + "/" + dirs[0].getName());
        keep.mkdirs();
        for (File f : dirs[0].listFiles()) Files.copy(f.toPath(), new File(keep, f.getName()).toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
    }

    @Test
    public void deskPairsOnLight() throws Exception {
        Context c = RuntimeEnvironment.getApplication();
        ShadowSensorManager m = shadowOf(c.getSystemService(SensorManager.class));
        Sensor light = add(m, Sensor.TYPE_LIGHT);
        Intent i = new Intent(c, CaptureService.class).putExtra(CaptureService.MODE, "desk").putExtra(CaptureService.PERSON, "P01").putExtra(CaptureService.PLACE, "desk");
        ServiceController<CaptureService> s = Robolectric.buildService(CaptureService.class, i).create().startCommand(0, 1);
        assertNotNull(CaptureService.lastResult, CaptureService.current);
        send(m, light, SystemClock.elapsedRealtimeNanos(), 250);
        for (int k = 0; k < 2 * 3600 + 400; k++) {                 // constant light, then a change in every 5 s snapshot
            shadowOf(CaptureService.current.looper()).idleFor(Duration.ofSeconds(1));
            shadowOf(Looper.getMainLooper()).idle();               // delivers the sensor events
            if (k > 3600 && k % 5 == 0) send(m, light, SystemClock.elapsedRealtimeNanos(), k % 10 == 0 ? 100 : 400);
        }
        Thread.sleep(2000);
        String shown = CaptureService.current.status();
        System.out.println(shown);
        assertTrue(shown, shown.contains("LIGHT_120S: 1 sessions\n  fixed guess accepted: 1 of 1"));
        assertTrue(shown, shown.matches("(?s).*LIGHT_5S: (24|25) sessions\n  fixed guess accepted: (11|12) of (24|25).*"));
        s.destroy();
        assertNull(CaptureService.current);
    }
}
