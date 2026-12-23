$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot '.runtime'
$python = Join-Path $runtime 'Scripts\python.exe'
if (!(Test-Path $python)) {
    $arch = 'amd64'
    $hash = 'c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9'
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        $arch = 'arm64'
        $hash = '4c4ce0ed080440bbda2377488575d426867f94f5922323af6d4728a1cd4d091d'
    }
    $stage = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
    New-Item -Type Directory $stage -ErrorAction Stop | Out-Null
    try {
        $wheel = "uv-0.9.18-py3-none-win_$arch.whl"
        $meta = Invoke-RestMethod 'https://pypi.org/pypi/uv/0.9.18/json'
        $url = ($meta.urls | Where-Object filename -eq $wheel).url
        $zip = Join-Path $stage 'uv.zip'
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $hash) { throw 'uv SHA-256 mismatch' }
        Expand-Archive -LiteralPath $zip -DestinationPath $stage
        $uv = (Get-ChildItem $stage -Recurse -Filter uv.exe | Select-Object -First 1).FullName
        & $uv venv --no-config --seed --python 3.12 $runtime
        if ($LASTEXITCODE) { throw 'Python setup failed. Check GitHub and PyPI access.' }
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
& $python (Join-Path $PSScriptRoot 'scripts\timelapse.py') @args
exit $LASTEXITCODE
