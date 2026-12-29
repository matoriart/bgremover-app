#!/usr/bin/env bash
# Run inside the Flutter project. Turns assets/icon.png into the Android app icons.
set -euo pipefail
ICON=assets/icon.png
RES=android/app/src/main/res
[ -f "$ICON" ] || { echo "Missing $ICON"; exit 1; }
[ -d "$RES" ] || { echo "Run this inside your Flutter project folder"; exit 1; }
IM=$(command -v magick || command -v convert) || { echo "Install ImageMagick first"; exit 1; }

# Icons for older Android versions
for s in mdpi:48 hdpi:72 xhdpi:96 xxhdpi:144 xxxhdpi:192; do
  n=${s#*:}
  "$IM" "$ICON" -resize "${n}x${n}^" -gravity center -extent "${n}x${n}" "$RES/mipmap-${s%:*}/ic_launcher.png"
done

# Adaptive icon for Android 8 and newer: picture in the middle of a white background
"$IM" "$ICON" -resize 300x300 -background none -gravity center -extent 432x432 \
  "$RES/mipmap-xxxhdpi/ic_launcher_foreground.png"
mkdir -p "$RES/mipmap-anydpi-v26"
cat > "$RES/mipmap-anydpi-v26/ic_launcher.xml" <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@android:color/white"/>
    <foreground android:drawable="@mipmap/ic_launcher_foreground"/>
</adaptive-icon>
XML
echo "Icons created. Now build the APK again."
