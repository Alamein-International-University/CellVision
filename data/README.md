# Dataset instructions (2018 Data Science Bowl, stage 1)

1. Accept the competition rules at https://www.kaggle.com/c/data-science-bowl-2018 and
   download `stage1_train.zip` (670 labelled image folders). With the Kaggle CLI:
   ```bash
   kaggle competitions download -c data-science-bowl-2018 -f stage1_train.zip
   unzip stage1_train.zip -d data/stage1_train
   ```
2. Tell the code where the folder is. Nothing in the repository contains a personal path:
   ```bash
   export CSE281_DATA_DIR=data/stage1_train      # Linux / macOS / Colab
   $env:CSE281_DATA_DIR = "data\stage1_train"    # Windows PowerShell
   ```
   or pass `--data-dir data/stage1_train` to any command.
3. Never commit the images. `data/splits.json` stores the fixed 70 / 30 split (seed 42);
   delete it only if the whole team agrees to start over.
