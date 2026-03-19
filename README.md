# sdapp

## Compilation

```
pyinstaller --onefile --windowed --add-data "model/sharktrack.pt:model" --add-data "scripts/process_video.py:scripts" --add-data "assets/sp.png:assets" --add-data "assets/sp_pulse.gif:assets" --icon=assets/SD.icns --hidden-import cv2 --hidden-import torch --hidden-import torchvision --hidden-import ultralytics --hidden-import numpy --hidden-import pandas --hidden-import PyQt5 ui/main.py
```
