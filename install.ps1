$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
function Exec($cmd, $args) { & $cmd $args }
function PyPath() { return Join-Path $root "venv\Scripts\python.exe" }
if (!(Test-Path (Join-Path $root "venv"))) { Exec "python" "-m venv venv" }
$py = PyPath
& $py -m pip install --upgrade pip setuptools wheel
& $py -m pip install -r (Join-Path $root "requirements.txt")
$tfok = $false
try { & $py -c "import tensorflow as tf; print(getattr(tf,'_version_',''))" | Out-Null; $tfok = $true } catch {}
if (-not $tfok) { try { & $py -m pip install tensorflow-intel==2.13.0 } catch {} }
try { & $py -c "import tensorflow as tf; print(getattr(tf,'_version_',''))" | Out-Null; $tfok = $true } catch {}
if (-not $tfok) { & $py -m pip install "tensorflow<2.13" }
Start-Process -FilePath $py -ArgumentList (Join-Path $root "app.py")
Start-Process "http://localhost:5000"