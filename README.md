## Usage

Whisper-Sidecar for CU-MARVEL

```
pip install -r requirements.txt
cd Whisper-Sidecar
torchrun --nproc_per_node=4 finetune.py   # training
python ./evaluation.py                    # evaluation
```

Please also check "https://github.com/cuhealthybrains/Whisper-Sidecar"

The data are available at hccltbr05: `/media/storage-ssd/lmeng.cuhk/workspaces/Whisper-Sidecar-CU`
