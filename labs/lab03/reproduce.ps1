$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Test-Path .venv/Scripts/python.exe)) {
        uv venv --python 3.12 .venv
        if ($LASTEXITCODE) { throw 'uv venv failed' }
    }
    uv pip install --python .venv/Scripts/python.exe -r requirements.txt
    if ($LASTEXITCODE) { throw 'Dependency installation failed' }
    New-Item -ItemType Directory hf -Force | Out-Null
    foreach ($f in 'config.json','tokenizer.json','pytorch_model.bin') {
        curl.exe -fLsS --retry 2 "https://huggingface.co/roneneldan/TinyStories-1M/resolve/main/$f" -o "hf/$f"
        if ($LASTEXITCODE) { throw "Cannot download $f" }
    }
    curl.exe -fsSL --retry 2 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
    if ($LASTEXITCODE) { throw 'Cannot download corpus' }
    .venv/Scripts/python.exe -u train.py | Tee-Object -FilePath run.txt
    if ($LASTEXITCODE) { throw 'Training failed' }
} finally {
    Pop-Location
}
