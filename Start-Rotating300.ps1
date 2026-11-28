param([switch]$Resume, [int]$Jobs=4, [int]$RotationPeriod=10, [string]$Partitions='iid,dirichlet_0.1', [string]$Output='D:/dsh playground/runs/rotating_comparison300')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$Data='C:/Users/tjp/Documents/Codex/2026-10-14/new-chat/outputs/federated-public-pseudoclusters/outputs/mnist_external_comparison/data'
$Arguments=@('-B','-m','experiments.relation_research.rotating_comparison','--allow-full','--rounds','300','--jobs',"$Jobs",'--rotation-period',"$RotationPeriod",'--seeds','1501,1502','--partitions',$Partitions,'--data-dir',$Data,'--output',$Output)
if ($Resume) {$Arguments += '--resume'}
& 'D:/anaconda/python.exe' @Arguments
exit $LASTEXITCODE