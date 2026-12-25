#!/bin/bash
# K1 on a Colab T4, from an empty machine. Every step looks at what is already there, so after a stop run it again.
# To go on with another machine, first bring back /content/k1.jsonl, k1.tried and k1/reader.state.pt.
#   git clone -b BRANCH https://github.com/PeterThielCommits/Uki /content/uki && bash /content/uki/benchmarks/k1_colab.sh setup|data|train
set -eu
cd /content
HF=https://huggingface.co; ENGINE=/content/llama/llama-b13683
Q4_SHA=030f1b64626669010f6bc0c3f0947c55d7305f94b909ae3e00308cf533855fef

setup() {
    [ -x "$ENGINE/llama-server" ] || {
        mkdir -p llama
        for f in llama-b13683-bin cudart-llama-b13683-bin; do
            curl -sSfL "https://github.com/ggml-org/llama.cpp/releases/download/b13683/$f-ubuntu-cuda-12.8-x64.tar.gz" | tar xz -C llama
        done
        cp -n llama/cudart*/lib* "$ENGINE/" || true
        curl -sSfL https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13683.tar.gz | tar xz
    }
    [ -f q4.gguf ] || { curl -sSfL -o q4.part "$HF/mradermacher/Qwen3.5-4B-Kazakh-GGUF/resolve/03eeadac237ee4820452b391bb5d703c06ec7fb1/Qwen3.5-4B-Kazakh.Q4_K_M.gguf"; mv q4.part q4.gguf; }
    echo "$Q4_SHA  q4.gguf" | sha256sum -c
    pip install -q gguf; pip install -q --no-deps -e /content/uki
    [ -f wiki-ru.db ] || {
        mkdir -p wiki; W=$HF/datasets/wikimedia/wikipedia/resolve/b04c8d1
        curl -sSfL --retry 5 -o wiki/kk.parquet "$W/20231101.kk/train-00000-of-00001.parquet"
        for i in 0 1 2 3 4 5; do curl -sSfL --retry 5 -o "wiki/ru-0$i.parquet" "$W/20231101.ru/train-0000$i-of-00021.parquet"; done
        python uki/benchmarks/build_knowledge.py --kk wiki/kk.parquet --out kk.part &
        python uki/benchmarks/build_knowledge.py --ru wiki/ru-0[0-5].parquet --out ru.part
        wait $!; mv kk.part wiki-kk.db; mv ru.part wiki-ru.db; rm -r wiki
    }
    echo "SETUP DONE"
}

serve() { # more arguments go to the engine
    pkill -9 -x llama-server || true; sleep 2
    (cd "$ENGINE" && LD_LIBRARY_PATH=.:/usr/lib64-nvidia nohup ./llama-server -m /content/q4.gguf -ngl 99 -c 32768 -np 8 --jinja --reasoning-budget 0 \
        --cache-ram 0 --host 127.0.0.1 --port 8099 "$@" > /content/srv.log 2>&1 &)
    until curl -sf 127.0.0.1:8099/health; do sleep 2; pgrep -x llama-server > /dev/null || { tail -5 srv.log; exit 1; }; done
}

data() {
    serve
    python uki/benchmarks/k1_reader_data.py --dbs /content --per-lang 900 --out k1.jsonl
}

train() {
    pkill -9 -x llama-server || true; sleep 3
    UKI_DEVICE=cuda python uki/benchmarks/k1_reader_train.py --data k1.jsonl --out k1
    BASE=$(python -c "from huggingface_hub import snapshot_download as s; print(s('issai/Qwen3.5-4B-Kazakh', revision='5aa79b52c5a76a902bee089d6e01e436b8f22acf'))")
    for n in 80 160; do python llama.cpp-b13683/convert_lora_to_gguf.py --base "$BASE" --outfile "reader_$n.gguf" --outtype f16 "k1/reader_$n"; done
    sha256sum reader_*.gguf; echo "TRAIN DONE"
}

"$@"
