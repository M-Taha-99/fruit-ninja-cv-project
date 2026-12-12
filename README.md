# Webcam Fruit Slicer

Use your webcam and index finger to slice flying fruit. Swiping through several fruits in quick succession increases your combo multiplier. Missed fruit cost a life, and slicing a bomb ends the round.

## Run locally

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.main
```

## Controls

| Action | Hand control | Keyboard |
| --- | --- | --- |
| Slice | Point with your index finger and swipe through fruit | |
| Pause | Hold an open palm for 0.6 seconds | `P` |
| Resume | Lower your palm, then point at **Resume** for 0.8 seconds | `P` |
| End the round | Pause, then point at **End Round** for 0.8 seconds | `E` while paused |
| Play again | Point at **Play Again** for 0.8 seconds | `A` or `R` on the results screen |
| Quit | | `Q` |

The results show your final score, session best, fruit sliced, and why the round ended. The session best resets when you close the game.

## Pause menu settings

Click a control or point and hold to adjust the game while it is paused. Move off a control before pointing at it again.

- **Throw pace** controls how often a new wave launches, from Relaxed to Turbo.
- **Fruit per wave** sets how many fruit launch together, from one to four.
- **Flight speed** changes how quickly newly thrown fruit and bombs move through the same arc.
- **Bombs** controls whether new waves can include a bomb alongside the fruit.

Changes apply to new throws and carry over when you play again. **Restore Defaults** resets all four settings.
