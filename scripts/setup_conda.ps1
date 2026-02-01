# PowerShell script to setup conda environment in project root
# Usage: .\setup_conda.ps1

$ErrorActionPreference = "Stop"

# Use local environment path
$ENV_PATH = ".\env"

Write-Host "Setting up conda environment in: $ENV_PATH" -ForegroundColor Green

# Check if conda is installed
try {
    $condaVersion = conda --version
    Write-Host "Found conda: $condaVersion" -ForegroundColor Cyan
} catch {
    Write-Host "Error: conda is not installed" -ForegroundColor Red
    Write-Host "Please install Miniconda or Anaconda first" -ForegroundColor Yellow
    Write-Host "Download from: https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Yellow
    exit 1
}

# Remove existing environment if present
if (Test-Path $ENV_PATH) {
    Write-Host "Removing existing environment..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $ENV_PATH
}

# Create environment from environment.yml in root folder
if (Test-Path "environment.yml") {
    Write-Host "Creating local conda environment..." -ForegroundColor Green
    Write-Host "This may take several minutes..." -ForegroundColor Yellow
    
    conda env create -f environment.yml --prefix $ENV_PATH
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "Environment created successfully in: $ENV_PATH" -ForegroundColor Green
        Write-Host ""
        Write-Host "To activate the environment, run:" -ForegroundColor Cyan
        Write-Host "  conda activate .\env" -ForegroundColor White
        Write-Host ""
        Write-Host "To verify installation, run:" -ForegroundColor Cyan
        Write-Host "  conda activate .\env" -ForegroundColor White
        Write-Host "  indian-stt info" -ForegroundColor White
        Write-Host ""
    } else {
        Write-Host "Error: Failed to create conda environment" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "Error: environment.yml not found" -ForegroundColor Red
    exit 1
}
