# Minimal setup script for faster environment creation
# This creates a lightweight environment and installs packages via pip

$ErrorActionPreference = "Stop"

$ENV_PATH = ".\env"

Write-Host "Creating minimal conda environment in: $ENV_PATH" -ForegroundColor Green

# Check if conda is installed
try {
    $condaVersion = conda --version
    Write-Host "Found conda: $condaVersion" -ForegroundColor Cyan
} catch {
    Write-Host "Error: conda is not installed" -ForegroundColor Red
    exit 1
}

# Remove existing environment
if (Test-Path $ENV_PATH) {
    Write-Host "Removing existing environment..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $ENV_PATH
}

Write-Host "Step 1/3: Creating base Python 3.11 environment..." -ForegroundColor Cyan
conda create --prefix $ENV_PATH python=3.11 pip -y

if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create base environment" -ForegroundColor Red
    exit 1
}

Write-Host "Step 2/3: Installing PyTorch (this may take a few minutes)..." -ForegroundColor Cyan
& "$ENV_PATH\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

Write-Host "Step 3/3: Installing IndicSTT and dependencies..." -ForegroundColor Cyan
& "$ENV_PATH\python.exe" -m pip install -e .

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "✅ Environment created successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "To activate the environment, run:" -ForegroundColor Cyan
    Write-Host "  conda activate .\env" -ForegroundColor White
    Write-Host ""
    Write-Host "Then verify with:" -ForegroundColor Cyan
    Write-Host "  indian-stt info" -ForegroundColor White
    Write-Host ""
} else {
    Write-Host "Error: Installation failed" -ForegroundColor Red
    exit 1
}
