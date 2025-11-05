# Powershell helper to create a venv and install requirements
# Run with: powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1

$venv = ".venv"
if (Test-Path $venv) {
    Write-Host "Virtual environment already exists: $venv"
} else {
    Write-Host "Creating virtual environment: $venv"
    python -m venv $venv
}

Write-Host "Activating virtual environment"
& "$venv\Scripts\Activate.ps1"

Write-Host "Upgrading pip and installing requirements"
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Done. Activate the environment with: .\$venv\Scripts\Activate.ps1" 
