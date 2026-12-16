param(
    [ValidateSet('setup','prepare','preview','train','play','sample')]
    [string]$Task = 'preview',
    [string]$MotionFile = 'orange_justice.glb',
    [int]$Worlds = 128,
    [int]$Iterations = 25,
    [int]$Robots = 16,
    [int]$Seconds = 6,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $python = '.\.venv\Scripts\python.exe'
    $entry = 'g1\orange_justice.py'
    function Invoke-DancePython {
        & $python @args
        if ($LASTEXITCODE -ne 0) {throw "Python exited with code $LASTEXITCODE"}
    }
    switch ($Task) {
        'setup' {
            if (!(Test-Path $python)) {
                uv venv --python 3.12 .venv
                if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv' }
            }
            uv pip install --python $python -r requirements.txt
            if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
            uv pip install --python $python --no-deps --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
            if ($LASTEXITCODE -ne 0) { throw 'PyTorch CUDA installation failed' }
            uv pip check --python $python
            if ($LASTEXITCODE -ne 0) { throw 'Incompatible packages' }
            Invoke-DancePython -c "import torch,newton,warp; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
        }
        'sample' {
            Invoke-DancePython g1/sample.py
            Invoke-DancePython $entry preview --frames 3 --motion g1/out/sample.npz --out g1/out/sample.png
        }
        'prepare' {
            if (!(Test-Path -LiteralPath $MotionFile)) {throw "Missing animated GLB file $MotionFile"}
            Invoke-DancePython g1/video_to_motion.py $MotionFile --name oj
        }
        'preview' { Invoke-DancePython $entry preview }
        'train' {
            $extra = @()
            if ($Resume) {
                if (!(Test-Path g1/out/oj_policy.pt)) {throw 'No dance checkpoint to resume'}
                $extra += '--resume'
            } elseif (Test-Path g1/out/oj_policy.pt) {throw 'Use -Resume to continue the existing policy'}
            Invoke-DancePython $entry train --envs $Worlds --iters $Iterations @extra
        }
        'play' { Invoke-DancePython $entry play --robots $Robots --seconds $Seconds --draft }
    }
} finally {
    Pop-Location
}
