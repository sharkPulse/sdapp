# sdapp

## Compilation

### Mac
```
pyinstaller \
  --onefile \
  --windowed \
  --add-data "model/sharktrack.pt:model" \
  --add-data "model/flat_model.pt:model" \
  --add-data "model/flat_label.json:model" \
  --add-data "model/taxonomy_tree.json:model" \
  --add-data "model/taxonomy.csv:model" \
  --add-data "scripts/process_video.py:scripts" \
  --add-data "assets/SharkByte_.png:assets" \
  --add-data "assets/sp_pulse.gif:assets" \
  --icon=assets/SharkByte.icns \
  --hidden-import=cv2 \
  --hidden-import=torch \
  --hidden-import=torchvision.transforms \
  --hidden-import=ultralytics \
  --hidden-import=numpy \
  --hidden-import=pandas \
  --hidden-import=PyQt5 \
  ui/SharkByte.py
```

### Windows
```
pyinstaller --onefile --windowed `
--add-data "model/sharktrack.pt:model" `
--add-data "scripts/process_video.py:scripts" `
--add-data "assets/SharkByte_.png:assets" `
--add-data "assets/sp_pulse.gif:assets" `
--add-data "model/flat_label.json:model" `
--add-data "model/flat_model.pt:model" `
--add-data "model/taxonomy_tree.json:model" `
--add-data "model/taxonomy.csv:model" `
--icon=assets/SharkByte.ico `
--hidden-import cv2 `
--hidden-import torch `
--hidden-import torchvision `
--hidden-import ultralytics `
--hidden-import numpy `
--hidden-import pandas `
--hidden-import PyQt5 `
ui/SharkByte.py
```