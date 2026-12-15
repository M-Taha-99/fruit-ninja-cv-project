package com.fruitninjacv;

import org.junit.Test;
import java.util.Collections;
import static org.junit.Assert.*;

public class GameEngineTest {
    @Test public void spawnAndSettingsMatchDesktopRules(){GameEngine g=new GameEngine(Collections.emptyMap());g.random.setSeed(42);g.action("count+");g.action("count+");g.action("flight+");g.action("bombs");g.spawn();assertEquals(3,g.fruits.size());for(GameEngine.Fruit f:g.fruits){assertEquals(1.25f,f.speed,0.001f);assertFalse(f.bomb);assertTrue(f.vy<0);}g.action("defaults");assertEquals(1,g.count);assertEquals(1,g.flight);assertTrue(g.bombs);}
    @Test public void missedFruitEndsRoundAndPreservesBest(){GameEngine g=new GameEngine(Collections.emptyMap());g.best=55;g.lives=1;g.fruits.add(new GameEngine.Fruit("apple",300,800,0,100,48,1,11,false));g.update(1000,null);g.update(1040,null);assertTrue(g.finished);assertEquals("Out of lives",g.reason);assertEquals(55,g.best);}
    @Test public void pausedRoundDoesNotAdvance(){GameEngine g=new GameEngine(Collections.emptyMap());g.update(1000,null);g.update(1040,null);float time=g.roundTime;g.pause(true);g.update(1080,null);g.update(1120,null);assertEquals(time,g.roundTime,0.001f);g.action("resume");assertFalse(g.paused);}
    @Test public void menuHoldSurvivesBriefPointingLoss(){GameEngine g=new GameEngine(Collections.emptyMap());g.pause(true);g.palmReleased=true;GameEngine.Hand resume=new GameEngine.Hand(510,530,false,true);g.update(1000,resume);g.update(1250,null);g.update(1300,resume);g.update(1400,resume);g.update(1500,resume);assertTrue(g.paused);g.update(1660,resume);assertFalse(g.paused);}
}
