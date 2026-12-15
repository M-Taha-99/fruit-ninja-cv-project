package com.fruitninjacv;

import org.junit.Test;
import static org.junit.Assert.*;

public class HandClassifierTest {
    private float[][] hand(boolean index, boolean middle, boolean ring, boolean pinky) {
        float[][] points=new float[21][3];
        int[] bases={5,9,13,17};
        boolean[] open={index,middle,ring,pinky};
        for(int i=0;i<4;i++){
            int base=bases[i];float x=.2f+i*.18f;
            for(int j=0;j<4;j++){
                points[base+j][0]=open[i]?x:x+(j%2)*.035f;
                points[base+j][1]=open[i]?.7f-j*.08f:.7f-(j%2)*.015f;
            }
        }
        return points;
    }

    @Test public void pointingSurvivesOneUncertainFrame(){
        HandClassifier classifier=new HandClassifier();
        assertTrue(classifier.classify(hand(true,false,false,false)).pointing);
        assertTrue(classifier.classify(hand(false,false,false,false)).pointing);
        assertFalse(classifier.classify(hand(false,false,false,false)).pointing);
    }

    @Test public void openPalmDoesNotBecomePointing(){
        HandClassifier classifier=new HandClassifier();
        classifier.classify(hand(true,true,true,true));
        classifier.classify(hand(true,true,true,true));
        GameEngine.Hand result=classifier.classify(hand(true,true,true,true));
        assertTrue(result.palm);assertFalse(result.pointing);
    }

    @Test public void partlyCurledFingersDoNotTriggerPalm(){
        HandClassifier classifier=new HandClassifier();
        float[][] points=hand(true,true,true,true);
        for(int base:new int[]{9,13,17}){
            points[base+3][0]+=.08f;
            points[base+3][1]=.52f;
        }
        for(int i=0;i<5;i++){
            GameEngine.Hand result=classifier.classify(points);
            assertTrue(result.pointing);
            assertFalse(result.palm);
        }
    }

    @Test public void missingHandClearsGesture(){
        HandClassifier classifier=new HandClassifier();
        classifier.classify(hand(true,false,false,false));
        assertNull(classifier.classify(null));
        assertFalse(classifier.classify(hand(false,false,false,false)).pointing);
    }
}
