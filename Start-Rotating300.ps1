param(
    [switch]$Resume,
    [int]$Jobs = 4,
    [int]$RotationPeriod = 10,
    [string]$Partitions = 'iid,dirichlet_0.1',
    [string]$Output = (Join-Path $PSScriptRoot 'outputs/mnist_rotating_comparison/results_new_300'),
    [string]$DataDir = $env:MNIST_DATA_ROOT,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not $DataDir) {
    throw 'Set -DataDir or $env:MNIST_DATA_ROOT to the parent directory that contains MNIST/raw.'
}
if (-not (Test-Path (Join-Path $DataDir 'MNIST/raw'))) {
    throw "MNIST/raw not found under DataDir: $DataDir"
}

$Arguments = @(
    '-B', '-m', 'experiments.relation_research.rotating_comparison',
    '--allow-full', '--rounds', '300',
    '--jobs', "$Jobs",
    '--rotation-period', "$RotationPeriod",
    '--seeds', '1501,1502',
    '--partitions', $Partitions,
    '--data-dir', $DataDir,
    '--output', $Output
)
if ($Resume) { $Arguments += '--resume' }

& $Python @Arguments
exit $LASTEXITCODE
