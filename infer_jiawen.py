import librosa
import os
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import json
from utils.data_utils import remove_punctuation, to_simple
from metrics.compute_metrics import compute_wer
import re
from peft import PeftModel, PeftConfig
import tqdm

def infer(wavs_jsonl, model_path, output_txxt):
    # wav_dir = "/home/HCCLTBR/lmeng.cuhk/workspaces/Whisper-Sidecar/Whisper-Sidecar/dataset/cumarvel_processed/"

    # peft_config = PeftConfig.from_pretrained(model_path)
    # processor = WhisperProcessor.from_pretrained(
    #     peft_config.base_model_name_or_path,
    #     device_map="auto",
    # )
    # forced_decoder_ids = processor.get_decoder_prompt_ids(
    #     language='zh',
    #     task="transcribe"
    # )

    # # model = model.to_bettertransformer()
    # base_model = WhisperForConditionalGeneration.from_pretrained(
    #     peft_config.base_model_name_or_path,
    #     device_map="auto",
    #     attn_implementation="sdpa",
    #     torch_dtype=torch.float16
    # )
    # model = PeftModel.from_pretrained(base_model, model_path)
    # model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
    #     language='zh',
    #     task="transcribe",
    # )
    # model.eval()
    # model.generation_config.use_cache = True
    
    
    peft_config = PeftConfig.from_pretrained(model_path)
    processor = WhisperProcessor.from_pretrained(
        peft_config.base_model_name_or_path,
        device_map="auto",
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, attn_implementation="sdpa", torch_dtype=torch.float16).to("cuda", torch.float16)

    with open(wavs_jsonl) as f:
        lines = f.readlines()

    for line in tqdm.tqdm(lines):
        meta = json.loads(line)
        # wav_path = os.path.join(wav_dir, meta["audio"]["path"])
        wav_path = meta["audio"]["path"]
        label = meta["sentence"]
        # if meta["duration"] < 1 or label == "<PAU>" or len(label) < 3:
        #     continue
        y, sr = librosa.load(wav_path, sr=16000)
        processed_in = processor(y, sampling_rate=sr, return_tensors="pt").to("cuda", torch.float16)
        gout = model.generate(
            input_features=processed_in.input_features, 
            output_scores=True, return_dict_in_generate=True
        )
        transcription = processor.batch_decode(gout.sequences, skip_special_tokens=True)[0]
        with open(output_txt, "a", encoding="utf-8") as f:
            f.write(
                f"{wav_path}\t{meta['duration']}\t{meta['sentences'][0]['task']}\t{label}\t{transcription}\n")


def compute_wer_from_file(output_txt):
    with open(output_txt, "r", encoding="utf-8") as f:
        lines = f.readlines()

    total = 0
    wer = 0
    total_words = 0
    incorrect_words = 0
    for line in lines:
        try:
            _, duration, task, label, transcription = line.strip().split("\t")
        except:
            _, duration, task, label = line.strip().split("\t")
            transcription = ""
        # if label == "<PAU>" or task != "RABBIT" or float(duration) <3 or len(transcription)/len(label)>2:
        #     continue
        # normalize
        label = remove_punctuation(label).replace(
            "<CFS>", "").replace("<UNK>", "").replace(" ", "").replace("", " ").strip()
        transcription = remove_punctuation(transcription).replace(
            "<CFS>", "").replace("<UNK>", "").replace(" ", "").replace("", " ").strip()
        label = re.sub(r'([a-zA-Z0-9])\s+(?=[a-zA-Z0-9])', r'\1', label)
        transcription = re.sub(r'([a-zA-Z0-9])\s+(?=[a-zA-Z0-9])', r'\1', transcription)
        print(label)
        print(transcription)
        res = compute_wer([transcription], [label])
        total_words += res["n_words"]
        incorrect_words += res["n_incorrections"]
    print(f"WER: {incorrect_words/total_words}")


wavs_jsonl = "/home/HCCLTBR/lmeng.cuhk/workspaces/Whisper-Sidecar/Whisper-Sidecar/dataset/cumarvel_mix/cumarvel1mix_test.jsonl"
model_path = "/media/storage-ssd/jwkang.cuhk/0-workspace/092924-cumv-baseline2/whisper-tools/exp/ftNewSplitEp5-alvanlii-whisper-small-cantonese/final_model"
output_txt = "./test_whisper-small-cantonese_outputttt_debug.txt"

infer(wavs_jsonl, model_path, output_txt)
compute_wer_from_file(output_txt)

