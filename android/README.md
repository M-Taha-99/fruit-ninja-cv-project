# AI Fruit Ninja for Android

This is the Android port of the webcam CV game in the repository root. It uses the front camera and runs MediaPipe Hand Landmarker locally on camera frames. No video is uploaded.

## Build

Open this `android` directory in Android Studio, let Gradle sync, and build the `app` debug variant. The APK is written to `app/build/outputs/apk/debug/app-debug.apk`. Android 10 or newer is required. The checked-in `hand_landmarker.task` model and fruit PNG files are bundled in the APK.

## Play

Hold the phone in landscape with your hand visible to its front camera. Point with your index finger and swipe through fruit. Hold an open palm for 0.6 seconds to pause. Point at a menu button for 0.8 seconds to activate it, or tap a menu button. The Android Back button pauses or resumes. Touching fruit does not slice it.

## CV pipeline

CameraX supplies front-camera frames. MediaPipe produces 21 landmarks for one hand. The app classifies extended fingers using the desktop game's reach-to-length method with thresholds tuned for phone cameras, tracks landmark 8 (index fingertip), then checks a fast fingertip segment against fruit sprite masks. Hand tracking runs on device.

The Android tracker allows brief uncertainty in pointing classification and longer gaps between camera results. Open-palm pause requires four clearly extended fingers for several frames. Menus retain a target through brief tracking flicker and use a 0.65-second hold. The app still requires a real tracked pointing gesture to slice.

## Device testing

Use a physical ARM Android phone for the final demo. The installed x86_64 emulator can launch the app but MediaPipe 0.10.21 does not include its vision JNI library for x86_64, so it displays an unsupported-device message. Test the camera preview, mirrored cursor, gesture controls, slicing, and frame rate on the presentation phone before class.
