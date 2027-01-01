#!/bin/sh
# Builds context-test.apk and core.jar with a JDK (11 or later), curl and unzip. Usage: sh build.sh [BUILD_DIR]
# The Android SDK is not needed: the platform classes are Robolectric's build of the Android source, and aapt2, d8 and
# apksig come from Google's Maven repository. Keep BUILD_DIR/debug.p12: an update must be signed with the same key.
set -e
here=$(cd "$(dirname "$0")" && pwd)
B=${1:-$here/build}
jdk=${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}     # d8 takes java.* from the JDK
mkdir -p "$B/jars" && cd "$B"
M=https://repo.maven.apache.org/maven2 G=https://dl.google.com/dl/android/maven2
get() { [ -s "jars/$2" ] || { curl -fsS --retry 5 --retry-delay 10 -o "jars/$2.part" "$1" && mv "jars/$2.part" "jars/$2"; }; }
get $M/org/bouncycastle/bcprov-jdk15to18/1.87/bcprov-jdk15to18-1.87.jar bcprov.jar
get $M/org/robolectric/android-all/14-robolectric-10818077/android-all-14-robolectric-10818077.jar android.jar
get $G/com/android/tools/r8/8.13.25/r8-8.13.25.jar r8.jar
get $G/com/android/tools/build/apksig/8.13.2/apksig-8.13.2.jar apksig.jar
get $G/com/android/tools/build/aapt2/8.13.2-14304508/aapt2-8.13.2-14304508-linux.jar aapt2.jar
[ -x aapt2 ] || { unzip -qo jars/aapt2.jar aapt2 && chmod +x aapt2; }
rm -rf classes core apk && mkdir -p classes core apk
javac -nowarn --release 8 -encoding UTF-8 -cp jars/bcprov.jar -d core "$here"/core/gl/cs/context/*.java
javac -nowarn --release 8 -encoding UTF-8 -cp core:jars/bcprov.jar:jars/android.jar -d classes "$here"/app/gl/cs/context/app/*.java
jar cf core.jar -C core .
jar cf app.jar -C core . -C classes .
java -cp jars/r8.jar com.android.tools.r8.D8 --release --min-api 26 --lib "$jdk" --lib jars/android.jar --output apk app.jar jars/bcprov.jar
./aapt2 link -o unsigned.apk -I jars/android.jar --manifest "$here/app/AndroidManifest.xml" --min-sdk-version 26 --target-sdk-version 29 --version-code 1 --version-name 1.0
(cd apk && zip -q -0 ../unsigned.apk classes*.dex)
[ -s debug.p12 ] || keytool -genkeypair -keystore debug.p12 -storetype PKCS12 -storepass android -alias debug -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Context test"
javac -nowarn -cp jars/apksig.jar -d . "$here/tools/Sign.java"
java -cp .:jars/apksig.jar Sign unsigned.apk context-test.apk debug.p12
