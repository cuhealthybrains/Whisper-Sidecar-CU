## Usage

```
pip install -r requirements.txt
cd Whisper-Sidecar
torchrun --nproc_per_node=4 finetune.py   # training
python ./evaluation.py                    # evaluation
```
