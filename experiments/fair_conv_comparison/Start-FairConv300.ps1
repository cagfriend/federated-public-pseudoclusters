param(
    [int]$Jobs = 4,
    [string]$Arch = 'conv2_gn4_2448',
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Push-Location $RepoRoot
try {
    $argsList = @(
        '-B', '-m', 'experiments.fair_conv_comparison.run',
        '--arch', $Arch,
        '--rounds', '300',
        '--jobs', "$Jobs",
        '--seeds', '1501,1502,1503,1504',
        '--partitions', 'iid,dirichlet_0.1',
        '--ours-public-lr', '0.001',
        '--w-rep', '0.1',
        '--output', 'outputs/fair_conv_comparison/results_300'
    )
    if ($Resume) {
        $argsList += '--resume'
    }
    Write-Host "Running fair Conv ($Arch) 300-round comparison in $RepoRoot ..."
    & 'D:\anaconda\python.exe' @argsList
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
