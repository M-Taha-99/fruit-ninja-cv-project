package com.fruitninjacv;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.activity.ComponentActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker;
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends ComponentActivity {
    private PreviewView preview;private GameView view;private GameEngine game;private HandLandmarker landmarker;private ExecutorService cameraExecutor;private TextView error;private long lastResult;private boolean destroyed;private final HandClassifier classifier=new HandClassifier();
    private final ActivityResultLauncher<String> cameraPermission=registerForActivityResult(new ActivityResultContracts.RequestPermission(),granted->{if(granted)startCamera();else error.setText("Camera permission is required for hand-controlled play.");});
    @Override public void onCreate(Bundle state){super.onCreate(state);getWindow().setFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN,WindowManager.LayoutParams.FLAG_FULLSCREEN);getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN|View.SYSTEM_UI_FLAG_HIDE_NAVIGATION|View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);Map<String,Bitmap> sprites=new HashMap<>();try{for(String name:GameEngine.NAMES){int id=getResources().getIdentifier(name,"drawable",getPackageName());sprites.put(name,BitmapFactory.decodeResource(getResources(),id));}sprites.put("bomb",BitmapFactory.decodeResource(getResources(),R.drawable.bomb));}catch(Exception ex){throw new IllegalStateException("Missing game artwork",ex);}game=new GameEngine(sprites);FrameLayout root=new FrameLayout(this);preview=new PreviewView(this);preview.setScaleType(PreviewView.ScaleType.FIT_CENTER);root.addView(preview,new FrameLayout.LayoutParams(-1,-1));view=new GameView(this,game);root.addView(view,new FrameLayout.LayoutParams(-1,-1));error=new TextView(this);error.setTextColor(0xffffffff);error.setBackgroundColor(0xcc171e27);error.setGravity(Gravity.CENTER);error.setTextSize(18);root.addView(error,new FrameLayout.LayoutParams(-1,-1));error.setVisibility(View.GONE);setContentView(root);cameraExecutor=Executors.newSingleThreadExecutor();try{BaseOptions base=BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build();landmarker=HandLandmarker.createFromOptions(this,HandLandmarker.HandLandmarkerOptions.builder().setBaseOptions(base).setRunningMode(RunningMode.LIVE_STREAM).setNumHands(1).setMinHandDetectionConfidence(.5f).setMinHandPresenceConfidence(.5f).setMinTrackingConfidence(.5f).setResultListener((result,input)->handleResult(result)).build());}catch(Throwable ex){error.setText("Hand tracking unavailable on this device: "+ex.getMessage());error.setVisibility(View.VISIBLE);return;}lastResult=SystemClock.elapsedRealtime();trackingWatchdog();if(ContextCompat.checkSelfPermission(this,Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED)startCamera();else cameraPermission.launch(Manifest.permission.CAMERA);}
    private void startCamera(){if(landmarker==null)return;ListenableFuture<ProcessCameraProvider> future=ProcessCameraProvider.getInstance(this);future.addListener(()->{try{ProcessCameraProvider provider=future.get();ResolutionSelector resolution=new ResolutionSelector.Builder().setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY).build();Preview pv=new Preview.Builder().setResolutionSelector(resolution).build();pv.setSurfaceProvider(preview.getSurfaceProvider());ImageAnalysis analysis=new ImageAnalysis.Builder().setResolutionSelector(resolution).setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build();analysis.setAnalyzer(cameraExecutor,image->{try{Bitmap bitmap=image.toBitmap();int rotation=image.getImageInfo().getRotationDegrees();if(rotation!=0){Matrix matrix=new Matrix();matrix.postRotate(rotation);bitmap=Bitmap.createBitmap(bitmap,0,0,bitmap.getWidth(),bitmap.getHeight(),matrix,true);}long stamp=SystemClock.elapsedRealtime();landmarker.detectAsync(new BitmapImageBuilder(bitmap).build(),stamp);}catch(Exception ex){android.util.Log.e("FruitNinjaCV","Camera analysis failed",ex);}finally{image.close();}});provider.unbindAll();provider.bindToLifecycle(this,CameraSelector.DEFAULT_FRONT_CAMERA,pv,analysis);error.setVisibility(View.GONE);}catch(Exception ex){error.setText("Front camera could not start: "+ex.getMessage());error.setVisibility(View.VISIBLE);}},ContextCompat.getMainExecutor(this));}
    private void handleResult(HandLandmarkerResult result){
        GameEngine.Hand hand=null;
        if(!result.landmarks().isEmpty()){
            List<NormalizedLandmark> points=result.landmarks().get(0);
            float[][] coordinates=new float[points.size()][3];
            for(int i=0;i<points.size();i++){
                NormalizedLandmark point=points.get(i);
                coordinates[i][0]=point.x();coordinates[i][1]=point.y();coordinates[i][2]=point.z();
            }
            hand=classifier.classify(coordinates);
        }else classifier.reset();
        final GameEngine.Hand sample=hand;
        runOnUiThread(()->{long now=SystemClock.elapsedRealtime();lastResult=now;game.update(now,sample);view.invalidate();});
    }
    private void trackingWatchdog(){
        if(destroyed)return;
        long now=SystemClock.elapsedRealtime();
        if(now-lastResult>300){classifier.reset();game.update(now,null);view.invalidate();}
        view.postDelayed(this::trackingWatchdog,80);
    }
    @Override public void onBackPressed(){if(game.finished)game.reset();else game.pause(!game.paused);view.invalidate();}
    @Override protected void onDestroy(){destroyed=true;super.onDestroy();if(landmarker!=null)landmarker.close();if(cameraExecutor!=null)cameraExecutor.shutdown();}
}
